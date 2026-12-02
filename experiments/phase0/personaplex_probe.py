"""Phase 0 GPU 端探针脚本（需在安装好 NVIDIA/personaplex 的 GPU 环境中运行）。

严格对应 `NVIDIA/personaplex` 源码（`moshi/moshi/models/lm.py` 与 `modules/transformer.py`）的三个实验：
1. `timing`：CUDA Event 精确测量每帧（80 ms 预算）中 `graphed_main`（32 层时序 Transformer）、
   `graphed_depth`（8 码本 Depformer）与 Mimi 编解码的 p50 / p95 耗时，区分听帧与说帧；
2. `loop`：Training-Free Looped 探针——仅在听帧（或全部帧）将中段层 `[loop_start, loop_end)` 重复执行 k 次，
   每次额外循环前精确回退 `StreamingMultiheadAttention` 与 `PinnedRingKVCache / RingKVCache` 的步进指针，
   使重复循环原位覆写当前帧 KV 槽位而不破坏 RoPE 时间钟与上下文窗口（k=1 逐位等价原模型）；
3. `extract`：关闭 CUDA Graph 捕获，在指定层挂前向钩子抽取每帧残差流隐状态 `[T, L, D]`（fp16），
   保存为 `.npz` 供 `twl.gate` 离线拟合话权向量 f 与失败读出探针 c。

用法示例（在 GPU 机器上）：
  # 1) 实测单帧预算余量
  python phase0/personaplex_probe.py timing --input-wav assets/test/input_assistant.wav --out runs/p0_timing.json

  # 2) 验证 k=1 逐位一致并测 k=1,2,3 帧耗时与输出
  python phase0/personaplex_probe.py loop --input-wav data_stereo/g1.wav --k 2 --loop-start 8 --loop-end 24 \
      --output-wav runs/k2/g1.wav --output-json runs/k2/g1_stats.json

  # 3) 抽取隐状态用于拟合 c / f 两因子门
  python phase0/personaplex_probe.py extract --input-wav data_stereo/g1.wav --layers 8,16,22,28,31 \
      --out-npz runs/states/g1.npz --output-wav runs/states/g1.wav
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path

import numpy as np


def _load_personaplex(
    args,
    disable_cuda_graph: bool = False,
    pre_warmup_fn=None,
    disable_main_graph: bool = False,
):
    import sentencepiece
    import torch
    from huggingface_hub import hf_hub_download
    from moshi.models import LMGen, loaders
    from moshi.offline import _get_voice_prompt_dir, seed_all, warmup, wrap_with_system_tags

    if args.seed is not None and args.seed >= 0:
        seed_all(args.seed)

    hf_repo = args.hf_repo or loaders.DEFAULT_REPO
    mimi_w = args.mimi_weight or hf_hub_download(hf_repo, loaders.MIMI_NAME)
    tok_p = args.tokenizer or hf_hub_download(hf_repo, loaders.TEXT_TOKENIZER_NAME)
    moshi_w = args.moshi_weight or hf_hub_download(hf_repo, loaders.MOSHI_NAME)

    mimi = loaders.get_mimi(mimi_w, args.device)
    other_mimi = loaders.get_mimi(mimi_w, args.device)
    text_tok = sentencepiece.SentencePieceProcessor(tok_p)
    lm = loaders.get_moshi_lm(moshi_w, device=args.device, cpu_offload=args.cpu_offload)
    lm.eval()

    frame_size = int(mimi.sample_rate / mimi.frame_rate)
    lm_gen = LMGen(
        lm,
        audio_silence_frame_cnt=int(0.5 * mimi.frame_rate),
        sample_rate=mimi.sample_rate,
        device=args.device,
        frame_rate=mimi.frame_rate,
        use_sampling=not args.greedy,
        temp=args.temp_audio,
        temp_text=args.temp_text,
        prefill_system_prompt=True,
        pin_system_prompt=True,
    )
    mimi.streaming_forever(1)
    other_mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)

    if disable_cuda_graph:
        from moshi.utils.compile import CUDAGraphed

        st = lm_gen._streaming_state
        st.graphed_main = CUDAGraphed(lm.forward_codes, disable=True)
        st.graphed_embeddings = CUDAGraphed(lm.forward_embeddings, disable=True)
        st.graphed_depth = CUDAGraphed(lm_gen.depformer_step, disable=True)
    elif disable_main_graph:
        from moshi.utils.compile import CUDAGraphed

        st = lm_gen._streaming_state
        st.graphed_main = CUDAGraphed(lm.forward_codes, disable=True)

    if pre_warmup_fn is not None:
        pre_warmup_fn(lm)

    warmup(mimi, other_mimi, lm_gen, args.device, frame_size)

    vp_dir = _get_voice_prompt_dir(args.voice_prompt_dir, hf_repo)
    vp_path = os.path.join(vp_dir, args.voice_prompt)
    if vp_path.endswith(".pt"):
        lm_gen.load_voice_prompt_embeddings(vp_path)
    else:
        lm_gen.load_voice_prompt(vp_path)
    lm_gen.text_prompt_tokens = text_tok.encode(wrap_with_system_tags(args.text_prompt)) if args.text_prompt else None

    mimi.reset_streaming()
    other_mimi.reset_streaming()
    lm_gen.reset_streaming()
    lm_gen.step_system_prompts(mimi)
    mimi.reset_streaming()
    return mimi, other_mimi, text_tok, lm, lm_gen


def _reset_session(mimi, other_mimi, lm_gen) -> None:
    """多条样本批处理时重置流式 KV 与 Mimi 状态（毫秒级，免重复加载 15GB 权重）。"""
    mimi.reset_streaming()
    other_mimi.reset_streaming()
    lm_gen.reset_streaming()
    lm_gen.step_system_prompts(mimi)
    mimi.reset_streaming()


def _iter_inputs(args) -> list[tuple[str, Path]]:
    """支持单条 `--input-wav` 或整批 `--manifest <dir>/manifest.jsonl`。"""
    if getattr(args, "manifest", ""):
        mf = Path(args.manifest)
        root = mf.parent
        out = []
        for i, line in enumerate(mf.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            if getattr(args, "limit", 0) and i >= args.limit:
                break
            rel = json.loads(line)["path"]
            out.append((Path(rel).stem, root / rel))
        return out
    p = Path(args.input_wav)
    return [(p.stem, p)]


def _load_user_mono_pcm(wav_path: str, sample_rate: int, tail_silence_sec: float = 0.0) -> np.ndarray:
    """若是本管线产出的双声道 wav（左=模型，右=用户），自动取右声道喂给模型，并在尾部追加静音帧给足模型作答时间。"""
    import sphn

    pcm, sr = sphn.read(wav_path)  # (C, T)
    if pcm.shape[0] >= 2:
        pcm = pcm[1:2]
    pcm = sphn.resample(pcm, src_sample_rate=sr, dst_sample_rate=sample_rate)
    if tail_silence_sec > 0.0:
        n_tail = int(round(tail_silence_sec * sample_rate))
        pcm = np.concatenate([pcm, np.zeros((pcm.shape[0], n_tail), dtype=pcm.dtype)], axis=1)
    return pcm


def _rewind_layer_one_step(layer, T: int = 1) -> None:
    """把单个 StreamingTransformerLayer 及其自注意力的 KV 步进指针回退 T 帧，供帧内二次循环原位覆写。"""
    if getattr(layer, "_streaming_state", None) is not None:
        layer._streaming_state.offset_cpu -= T
    attn = getattr(layer, "self_attn", None)
    if attn is not None and getattr(attn, "_streaming_state", None) is not None:
        st = attn._streaming_state
        st.offset.sub_(T)
        st.offset_cpu -= T
        kv = st.kv_cache
        if hasattr(kv, "end_offset"):
            kv.end_offset.sub_(T)


def _install_loop(lm, k: int, loop_start: int, loop_end: int, active_flag: list[bool], always_loop: bool = False):
    """把帧内中段循环挂载到 `lm.transformer.forward`，并返回恢复原 forward 的函数。"""
    tr = lm.transformer
    orig_forward = tr.forward
    n_layers = len(tr.layers)
    if not (0 <= loop_start < loop_end <= n_layers):
        raise ValueError(f"非法层区间 [{loop_start}, {loop_end})，总层数 {n_layers}")

    def _forward(x, *args, **kwargs):
        if k <= 1 or (not always_loop and not active_flag[0]) or x.shape[1] != 1:
            return orig_forward(x, *args, **kwargs)
        import torch
        from moshi.modules.transformer import create_sin_embedding

        B, T, C = x.shape
        state = tr._streaming_state
        offset = torch.zeros(1, dtype=torch.long, device=x.device) if state is None else state.offset
        if tr.positional_embedding in {"sin", "sin_rope"}:
            positions = torch.arange(T, device=x.device).view(1, -1, 1) + offset.view(-1, 1, 1)
            x = x + tr.positional_scale * create_sin_embedding(positions, C, max_period=tr.max_period, dtype=x.dtype)

        for idx in range(0, loop_start):
            x = tr.layers[idx](x, *args, **kwargs)

        h_entry = x
        for r in range(k):
            if r > 0:
                for idx in range(loop_start, loop_end):
                    _rewind_layer_one_step(tr.layers[idx], T=T)
                # 输入注入（Halpern / LoopRes 稳定项）：保留入口残差防止深循环漂移
                x = 0.5 * x + 0.5 * h_entry
            for idx in range(loop_start, loop_end):
                x = tr.layers[idx](x, *args, **kwargs)

        for idx in range(loop_end, n_layers):
            x = tr.layers[idx](x, *args, **kwargs)

        if state is not None:
            state.offset.add_(T)
        return x

    tr.forward = _forward
    return lambda: setattr(tr, "forward", orig_forward)


@contextlib.contextmanager
def looped_middle_layers(lm, k: int, loop_start: int, loop_end: int, active_flag: list[bool], always_loop: bool = False):
    """在 `lm.transformer` 上挂载帧内中段循环（k=1 时完全走原逻辑）。

    active_flag[0] 为 True 时（或 always_loop=True 且 k>1 时），对 layers[loop_start:loop_end] 重复执行 k 次。
    """
    restore = _install_loop(lm, k, loop_start, loop_end, active_flag, always_loop=always_loop)
    try:
        yield
    finally:
        restore()


def _pct(xs: list[float], q: float) -> float | None:
    return float(np.percentile(xs, q)) if xs else None


SILENCE_RMS_THR = 0.008


def cmd_timing(args) -> None:
    import torch
    from moshi.models.lm import _iterate_audio, encode_from_sphn
    from moshi.offline import decode_tokens_to_pcm

    cuda_graphed_main = True

    def _pre_warmup(lm):
        if args.k > 1:
            _install_loop(lm, args.k, args.loop_start, args.loop_end, [True], always_loop=True)

    try:
        mimi, other_mimi, _, _, lm_gen = _load_personaplex(
            args, disable_cuda_graph=False, pre_warmup_fn=_pre_warmup
        )
    except Exception as exc:
        if args.k <= 1:
            raise
        print(f"[timing] k={args.k} CUDA Graph 捕获失败 ({type(exc).__name__}: {exc})，退化为仅关闭 graphed_main 保留 graphed_depth")
        cuda_graphed_main = False
        mimi, other_mimi, _, _, lm_gen = _load_personaplex(
            args, disable_cuda_graph=False, disable_main_graph=True, pre_warmup_fn=_pre_warmup
        )
    user_pcm = _load_user_mono_pcm(args.input_wav, mimi.sample_rate, tail_silence_sec=args.tail_silence_sec)
    st = lm_gen._streaming_state
    orig_main, orig_depth = st.graphed_main, st.graphed_depth

    t_main_ms, t_depth_ms = [], []

    def timed_main(*a, **kw):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_main(*a, **kw)
        torch.cuda.synchronize()
        t_main_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    def timed_depth(*a, **kw):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig_depth(*a, **kw)
        torch.cuda.synchronize()
        t_depth_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    st.graphed_main, st.graphed_depth = timed_main, timed_depth
    listen_step_ms, speak_step_ms = [], []

    with torch.no_grad():
        for enc in encode_from_sphn(mimi, _iterate_audio(user_pcm, lm_gen._frame_size, pad=True), max_batch=1):
            for c in range(enc.shape[-1]):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                tokens = lm_gen.step(enc[:, :, c : c + 1])
                if tokens is None:
                    continue
                pcm = decode_tokens_to_pcm(mimi, other_mimi, lm_gen, tokens)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                rms = float(np.sqrt(np.mean(pcm ** 2)))
                is_silent = int(tokens[0, 0, 0].item()) in (0, 3) and rms < SILENCE_RMS_THR
                (listen_step_ms if is_silent else speak_step_ms).append(dt)

    all_ms = listen_step_ms + speak_step_ms
    p95_listen = _pct(listen_step_ms, 95) or _pct(all_ms, 95) or 0.0
    p95_main = _pct(t_main_ms, 95) or 0.0
    report = {
        "frame_budget_ms": 80.0,
        "k": args.k,
        "loop_start": args.loop_start,
        "loop_end": args.loop_end,
        "cuda_graphed_main": cuda_graphed_main,
        "silence_rms_thr": SILENCE_RMS_THR,
        "n_frames": len(all_ms),
        "n_listen_frames": len(listen_step_ms),
        "n_speak_frames": len(speak_step_ms),
        "main_transformer_ms": {"p50": _pct(t_main_ms, 50), "p95": p95_main},
        "depformer_ms": {"p50": _pct(t_depth_ms, 50), "p95": _pct(t_depth_ms, 95)},
        "full_step_listen_ms": {"p50": _pct(listen_step_ms, 50), "p95": _pct(listen_step_ms, 95)},
        "full_step_speak_ms": {"p50": _pct(speak_step_ms, 50), "p95": _pct(speak_step_ms, 95)},
        "listen_slack_p95_ms": round(80.0 - p95_listen, 3),
        "estimated_max_half_block_loops": int(1 + max(0.0, (80.0 - p95_listen)) // max(0.5 * p95_main, 1e-3)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


def cmd_loop(args) -> None:
    import sphn
    import torch
    from moshi.models.lm import _iterate_audio, encode_from_sphn
    from moshi.offline import decode_tokens_to_pcm

    # k == 1 保留全量 CUDA Graph；k > 1 动态切换听帧循环时仅关闭 graphed_main，保留 graphed_depth/embeddings 加速
    mimi, other_mimi, text_tok, lm, lm_gen = _load_personaplex(
        args, disable_cuda_graph=False, disable_main_graph=(args.k > 1)
    )
    items = _iter_inputs(args)

    for idx, (sid, wav_in) in enumerate(items):
        if idx > 0:
            _reset_session(mimi, other_mimi, lm_gen)
        user_pcm = _load_user_mono_pcm(str(wav_in), mimi.sample_rate, tail_silence_sec=args.tail_silence_sec)
        active = [True]
        frames_pcm, text_pieces, step_ms = [], [], []
        listen_frames = 0

        with torch.no_grad(), looped_middle_layers(lm, args.k, args.loop_start, args.loop_end, active):
            for enc in encode_from_sphn(mimi, _iterate_audio(user_pcm, lm_gen._frame_size, pad=True), max_batch=1):
                for c in range(enc.shape[-1]):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    tokens = lm_gen.step(enc[:, :, c : c + 1])
                    if tokens is None:
                        continue
                    pcm = decode_tokens_to_pcm(mimi, other_mimi, lm_gen, tokens)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    step_ms.append((time.perf_counter() - t0) * 1000.0)
                    frames_pcm.append(pcm)
                    tt = int(tokens[0, 0, 0].item())
                    rms = float(np.sqrt(np.mean(pcm ** 2)))
                    text_pieces.append(text_tok.id_to_piece(tt).replace("▁", " ") if tt not in (0, 3) else f"<{tt}>")
                    if args.listen_only:
                        is_sil = tt in (0, 3) and rms < SILENCE_RMS_THR
                        active[0] = is_sil
                    if tt in (0, 3) and rms < SILENCE_RMS_THR:
                        listen_frames += 1

        out_pcm = np.concatenate(frames_pcm, axis=-1)[: user_pcm.shape[-1]]
        wav_out = Path(args.out_dir) / "wav" / f"{sid}.wav" if args.out_dir else Path(args.output_wav)
        js_out = Path(args.out_dir) / "stats" / f"{sid}.json" if args.out_dir else Path(args.output_json)
        wav_out.parent.mkdir(parents=True, exist_ok=True)
        js_out.parent.mkdir(parents=True, exist_ok=True)
        sphn.write_wav(str(wav_out), out_pcm, mimi.sample_rate)
        stats = {
            "id": sid,
            "k": args.k,
            "loop_range": [args.loop_start, args.loop_end],
            "listen_only": args.listen_only,
            "n_frames": len(step_ms),
            "n_listen_frames": listen_frames,
            "step_ms_p50": _pct(step_ms, 50),
            "step_ms_p95": _pct(step_ms, 95),
            "within_80ms_budget": (_pct(step_ms, 95) or 0.0) < 80.0,
            "text_preview": "".join(p for p in text_pieces if not p.startswith("<")).strip(),
        }
        js_out.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        if (idx + 1) % 10 == 0 or idx + 1 == len(items):
            print(f"[loop k={args.k}] {idx + 1}/{len(items)} p95={stats['step_ms_p95']:.2f}ms listen={listen_frames}/{len(step_ms)}")


def cmd_extract(args) -> None:
    import sphn
    import torch
    from moshi.models.lm import _iterate_audio, encode_from_sphn
    from moshi.offline import decode_tokens_to_pcm

    layer_ids = [int(x) for x in args.layers.split(",") if x.strip()]
    hook_state: dict = {"buf": None, "hooks": []}

    def _register_static_hooks(lm_model):
        hook_state["buf"] = torch.zeros((len(layer_ids), lm_model.dim), dtype=torch.float16, device=args.device)
        for pos, layer_idx in enumerate(layer_ids):
            def _make_hook(buf_pos: int):
                def _hook(_mod, _inp, out):
                    if out.shape[1] == 1:
                        hook_state["buf"][buf_pos].copy_(out[0, 0])
                return _hook
            hook_state["hooks"].append(lm_model.transformer.layers[layer_idx].register_forward_hook(_make_hook(pos)))

    mimi, other_mimi, _, _, lm_gen = _load_personaplex(
        args, disable_cuda_graph=args.no_cuda_graph, pre_warmup_fn=_register_static_hooks
    )

    items = _iter_inputs(args)
    try:
        for idx, (sid, wav_in) in enumerate(items):
            npz_out = Path(args.out_dir) / f"{sid}.npz" if args.out_dir else Path(args.out_npz)
            if args.out_dir and npz_out.exists():
                continue
            if idx > 0:
                _reset_session(mimi, other_mimi, lm_gen)
            user_pcm = _load_user_mono_pcm(str(wav_in), mimi.sample_rate, tail_silence_sec=args.tail_silence_sec)

            frames_pcm, frame_rms, text_tokens, audio_cb0, step_states = [], [], [], [], []
            with torch.no_grad():
                for enc in encode_from_sphn(mimi, _iterate_audio(user_pcm, lm_gen._frame_size, pad=True), max_batch=1):
                    for c in range(enc.shape[-1]):
                        tokens = lm_gen.step(enc[:, :, c : c + 1])
                        if tokens is None:
                            continue
                        pcm = decode_tokens_to_pcm(mimi, other_mimi, lm_gen, tokens)
                        frames_pcm.append(pcm)
                        frame_rms.append(float(np.sqrt(np.mean(pcm ** 2))))
                        text_tokens.append(int(tokens[0, 0, 0].item()))
                        audio_cb0.append(int(tokens[0, 1, 0].item()))
                        step_states.append(hook_state["buf"].detach().cpu().numpy().copy())

            states = np.stack(step_states, axis=0)  # [T, L, D] fp16
            npz_out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                npz_out,
                states=states,
                layers=np.array(layer_ids, dtype=np.int32),
                text_tokens=np.array(text_tokens, dtype=np.int32),
                audio_cb0=np.array(audio_cb0, dtype=np.int32),
                frame_rms=np.array(frame_rms, dtype=np.float16),
                frame_rate=np.float32(mimi.frame_rate),
            )
            wav_out = (Path(args.out_dir) / "wav" / f"{sid}.wav") if args.out_dir else (Path(args.output_wav) if args.output_wav else None)
            if wav_out and frames_pcm:
                wav_out.parent.mkdir(parents=True, exist_ok=True)
                sphn.write_wav(str(wav_out), np.concatenate(frames_pcm, axis=-1)[: user_pcm.shape[-1]], mimi.sample_rate)
            if (idx + 1) % 10 == 0 or idx + 1 == len(items):
                print(f"[extract] {idx + 1}/{len(items)} {sid} states={states.shape}")
    finally:
        for h in hook_state["hooks"]:
            h.remove()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PersonaPlex Phase 0 zero-training probes")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--input-wav", default="")
    common.add_argument("--manifest", default="", help="批量运行：传入 manifest.jsonl，仅加载一次模型权重")
    common.add_argument("--limit", type=int, default=0)
    common.add_argument("--voice-prompt", default="NATF2.pt")
    common.add_argument("--voice-prompt-dir", default=None)
    common.add_argument(
        "--text-prompt",
        default="You are a wise and friendly math teacher. Solve the math problem step by step and clearly state the exact final number as: The answer is <number>.",
    )
    common.add_argument("--tail-silence-sec", type=float, default=12.0, help="在用户音频结束后拼接的静音秒数，给足模型回答时间")
    common.add_argument("--hf-repo", default=None)
    common.add_argument("--moshi-weight", default=None)
    common.add_argument("--mimi-weight", default=None)
    common.add_argument("--tokenizer", default=None)
    common.add_argument("--device", default="cuda")
    common.add_argument("--cpu-offload", action="store_true")
    common.add_argument("--greedy", action="store_true")
    common.add_argument("--temp-audio", type=float, default=0.8)
    common.add_argument("--temp-text", type=float, default=0.7)
    common.add_argument("--seed", type=int, default=42424242)

    sub = ap.add_subparsers(dest="cmd", required=True)
    p_t = sub.add_parser("timing", parents=[common])
    p_t.add_argument("--k", type=int, default=1)
    p_t.add_argument("--loop-start", type=int, default=8)
    p_t.add_argument("--loop-end", type=int, default=24)
    p_t.add_argument("--out", required=True)
    p_t.set_defaults(func=cmd_timing)

    p_l = sub.add_parser("loop", parents=[common])
    p_l.add_argument("--k", type=int, default=2)
    p_l.add_argument("--loop-start", type=int, default=8)
    p_l.add_argument("--loop-end", type=int, default=24)
    p_l.add_argument("--listen-only", action=argparse.BooleanOptionalAction, default=True)
    p_l.add_argument("--out-dir", default="", help="批量输出目录（自动写 wav/ 与 stats/）")
    p_l.add_argument("--output-wav", default="")
    p_l.add_argument("--output-json", default="")
    p_l.set_defaults(func=cmd_loop)

    p_e = sub.add_parser("extract", parents=[common])
    p_e.add_argument("--layers", default="8,16,22,28,31")
    p_e.add_argument("--no-cuda-graph", action="store_true", help="关闭 CUDA Graph（兜底模式）")
    p_e.add_argument("--out-dir", default="", help="批量输出目录（自动写 <id>.npz 与 wav/<id>.wav）")
    p_e.add_argument("--out-npz", default="")
    p_e.add_argument("--output-wav", default="")
    p_e.set_defaults(func=cmd_extract)
    return ap


if __name__ == "__main__":
    a = build_parser().parse_args()
    a.func(a)
