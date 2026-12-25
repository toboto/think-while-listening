"""PersonaPlex-7B 单卡 SFT 微调脚本与无碰撞文本流对齐工具。

特性：
- 内置纯 Python 帧级文本对齐函数 `shift_interleave_alignments(..., keep_and_shift=True)`，
  确保多子词数字与低速 CoT 在 12.5 Hz 帧流下绝不被 `deque` 覆盖丢失，并可直接在本机无 torch 环境下单元测试；
- GPU 端直接复用 `NVIDIA/personaplex` 的 `get_mimi` + `get_moshi_lm` + `lora_adapter`，支持
  `--smoke-steps` 短冒烟（测显存峰值与导出回载）及 `--prefix-frames` 前缀损失屏蔽。
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import deque
from pathlib import Path
from typing import Callable

from .lora_adapter import (
    compute_masked_sft_loss,
    export_merged_safetensors,
    inject_personaplex_lora,
    load_lora_state,
    save_lora_only,
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a wise and friendly math teacher. Solve the math problem step by step "
    "and clearly state the exact final number as: The answer is <number>."
)


def shift_interleave_alignments(
    alignments: list,
    duration_sec: float,
    spm_encode_fn: Callable[[str], list[int]],
    *,
    frame_rate: float = 12.5,
    text_pad: int = 3,
    eop: int = 0,
    main_speaker: str = "SPEAKER_MAIN",
    keep_main_only: bool = True,
    keep_and_shift: bool = True,
) -> list[int]:
    """与 `moshi-finetune` `Interleaver` 等价的帧级文本编码器（默认开启 `keep_and_shift=True` 防覆盖丢词）。"""
    rows = sorted(alignments, key=lambda r: (r[1][0], r[1][1]))
    tokenized_rows: list[tuple[list[int], tuple[float, float], str]] = []
    for word, (t0, t1), spk in rows:
        if keep_main_only and spk != main_speaker:
            continue
        if t1 <= t0:
            continue
        toks = list(spm_encode_fn(word.strip()))
        if toks:
            tokenized_rows.append((toks, (float(t0), float(t1)), spk))

    T = max(1, math.ceil(duration_sec * frame_rate))
    out = [int(text_pad)] * T
    i = 0
    queue: deque[int] = deque()
    last_word_end = -1
    for t in range(T):
        while i < len(tokenized_rows) and tokenized_rows[i][1][0] * frame_rate < t + 1:
            toks = tokenized_rows[i][0]
            last_word_end = int(tokenized_rows[i][1][1] * frame_rate)
            if keep_and_shift:
                queue.extend(toks)
            else:
                queue = deque(toks)
            i += 1
        if queue:
            if t > 0 and out[t - 1] == text_pad:
                out[t - 1] = int(eop)
            out[t] = int(queue.popleft())
        elif t <= last_word_end and out[t] == text_pad:
            out[t] = int(text_pad)
    return out


def _load_manifest_entries(manifest_spec: str | Path, limit: int = 0) -> list[tuple[Path, Path, float]]:
    """支持单个路径或逗号分隔的多个 manifest 路径，返回 `(wav_path, meta_json_path, duration)`。"""
    paths = [Path(p.strip()) for p in str(manifest_spec).split(",") if p.strip()]
    out = []
    for manifest_path in paths:
        root = manifest_path.parent
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            wav = root / entry["path"]
            meta = wav.with_suffix(".json")
            out.append((wav, meta, float(entry.get("duration", 0.0))))
            if limit and len(out) >= limit:
                return out
    return out


def _encode_sample(
    wav_path: Path,
    json_path: Path,
    mimi,
    spm,
    duration_sec: float,
    *,
    text_padding_token_id: int = 3,
    end_of_text_padding_id: int = 0,
    zero_token_id: int = -1,
    device: str = "cuda",
):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import sphn

    pcm, sr = sphn.read(str(wav_path))
    if pcm.shape[0] != 2:
        raise ValueError(f"训练音频必须为双声道 (model=ch0, user=ch1): {wav_path}")
    pcm = sphn.resample(pcm, src_sample_rate=sr, dst_sample_rate=mimi.sample_rate)

    target_frames = max(1, math.ceil(duration_sec * float(mimi.frame_rate)))
    frame_size = int(mimi.sample_rate / mimi.frame_rate)
    max_samples = target_frames * frame_size
    if pcm.shape[-1] > max_samples:
        pcm = pcm[:, :max_samples]
    rem = pcm.shape[-1] % frame_size
    if rem != 0:
        pcm = np.pad(pcm, ((0, 0), (0, frame_size - rem)), mode="constant")

    with torch.no_grad():
        # [2, 1, N] 一次性离线编码双声道（SEANet + 因果 Transformer），避免逐帧循环与流式状态冲突
        wav_t = torch.from_numpy(np.ascontiguousarray(pcm)).unsqueeze(1).to(device=device, dtype=torch.float32)
        enc = mimi.encode(wav_t)  # [2, 8, T_enc]
        audio_codes = torch.cat([enc[0:1], enc[1:2]], dim=1)[..., :target_frames]
        min_t = audio_codes.shape[-1]
        if min_t < target_frames:
            audio_codes = F.pad(audio_codes, (0, target_frames - min_t), value=zero_token_id)

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    actual_dur = min_t / float(mimi.frame_rate)
    text_stream = shift_interleave_alignments(
        meta["alignments"],
        actual_dur,
        spm.encode,
        frame_rate=float(mimi.frame_rate),
        text_pad=text_padding_token_id,
        eop=end_of_text_padding_id,
        keep_and_shift=True,
    )
    text_t = torch.tensor(text_stream, dtype=torch.long).view(1, 1, -1)
    if text_t.shape[-1] < target_frames:
        text_t = F.pad(text_t, (0, target_frames - text_t.shape[-1]), value=zero_token_id)
    else:
        text_t = text_t[..., :target_frames]

    twl = meta.get("twl", {})
    prefix_frames = int(round(float(twl.get("loss_mask_start_sec", 0.0)) * float(mimi.frame_rate)))
    user_end_sec = twl.get("user_end")
    user_end_frame = int(round((float(user_end_sec) if user_end_sec is not None else actual_dur) * float(mimi.frame_rate)))
    codes_cpu = torch.cat([text_t, audio_codes.cpu()], dim=1)
    return codes_cpu, prefix_frames, user_end_frame


def collect_system_prompt_prefix_emb(
    lm_model,
    spm,
    *,
    hf_repo: str,
    voice_prompt: str = "NATF2.pt",
    voice_prompt_dir: str | None = None,
    text_prompt: str = DEFAULT_SYSTEM_PROMPT,
    sample_rate: int = 24000,
    frame_rate: float = 12.5,
    device: str = "cuda",
):
    """提取推理同源的 102 帧系统提示（语音提示 NATF2 + 数学老师文本提示）embedding `[1, P, D]`。"""
    import torch
    from moshi.models import LMGen
    from moshi.offline import _get_voice_prompt_dir, wrap_with_system_tags

    lm_gen = LMGen(
        lm_model,
        audio_silence_frame_cnt=int(0.5 * frame_rate),
        sample_rate=sample_rate,
        device=device,
        frame_rate=frame_rate,
        prefill_system_prompt=True,
        pin_system_prompt=True,
    )
    vp_dir = _get_voice_prompt_dir(voice_prompt_dir, hf_repo)
    vp_path = os.path.join(vp_dir, voice_prompt)
    if not vp_path.endswith(".pt"):
        raise ValueError(f"离线前缀提取仅支持预计算 .pt 语音提示，收到: {vp_path}")
    lm_gen.load_voice_prompt_embeddings(vp_path)
    lm_gen.text_prompt_tokens = spm.encode(wrap_with_system_tags(text_prompt)) if text_prompt else None

    with torch.no_grad(), lm_gen.streaming(1):
        lm_gen._prefill_all_forced = torch.ones((), dtype=torch.bool, device=device)
        embs = lm_gen._collect_system_prompt_embeddings(mimi=None)
    assert getattr(lm_model.transformer, "_streaming_state", None) is None, "LMGen.streaming 未正确退出流式状态"
    prefix_emb = torch.cat(embs, dim=1).detach().clone()
    return prefix_emb


def train(args) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import random
    import time
    import sentencepiece
    import torch
    from huggingface_hub import hf_hub_download
    from moshi.models import loaders

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    entries = _load_manifest_entries(args.data_manifest, limit=args.limit)
    if not entries:
        raise ValueError(f"manifest 为空: {args.data_manifest}")

    hf_repo = args.hf_repo or loaders.DEFAULT_REPO
    mimi_w = args.mimi_weight or hf_hub_download(hf_repo, loaders.MIMI_NAME)
    tok_p = args.tokenizer or hf_hub_download(hf_repo, loaders.TEXT_TOKENIZER_NAME)
    moshi_w = args.moshi_weight or hf_hub_download(hf_repo, loaders.MOSHI_NAME)

    # 先用 Mimi 离线预编码全量样本到 CPU 缓存，随即释放 Mimi ~1GB 显存再加载 7B LM
    t_enc = time.perf_counter()
    mimi = loaders.get_mimi(mimi_w, args.device)
    mimi.eval()
    for p in mimi.parameters():
        p.requires_grad = False
    spm = sentencepiece.SentencePieceProcessor(tok_p)

    cached_samples = [
        _encode_sample(
            wav_p,
            js_p,
            mimi,
            spm,
            args.duration_sec,
            text_padding_token_id=3,
            end_of_text_padding_id=0,
            zero_token_id=-1,
            device=args.device,
        )
        for wav_p, js_p, _ in entries
    ]
    print(f"[train_sft] pre-encoded {len(cached_samples)} samples to CPU in {time.perf_counter() - t_enc:.2f}s")
    del mimi
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lm = loaders.get_moshi_lm(moshi_w, device=args.device, dtype=torch.bfloat16)
    assert lm.text_padding_token_id == 3, f"text_padding_token_id={lm.text_padding_token_id}"
    assert lm.end_of_text_padding_id == 0, f"end_of_text_padding_id={lm.end_of_text_padding_id}"
    assert lm.zero_token_id == -1, f"zero_token_id={lm.zero_token_id}"

    stats = inject_personaplex_lora(
        lm,
        rank=args.rank,
        scaling=args.scaling,
        include_depformer_model_streams=not args.freeze_depformer,
        gradient_checkpointing=not args.no_grad_ckpt,
        ft_embed=args.ft_embed,
    )
    if args.init_lora:
        n_loaded = load_lora_state(lm, args.init_lora)
        print(f"[train_sft] loaded init LoRA keys={n_loaded} from {args.init_lora}")

    prefix_emb = None
    if args.use_system_prompt:
        prefix_emb = collect_system_prompt_prefix_emb(
            lm,
            spm,
            hf_repo=hf_repo,
            voice_prompt=args.voice_prompt,
            voice_prompt_dir=args.voice_prompt_dir,
            text_prompt=args.text_prompt,
            device=args.device,
        )
        print(f"[train_sft] extracted system prompt prefix_emb: shape={tuple(prefix_emb.shape)}")

    print(f"[train_sft] LoRA injected: {stats}")
    lm.train()

    trainable_params = [p for p in lm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.1)
    total_steps = args.smoke_steps if args.smoke_steps > 0 else args.max_steps
    warmup_steps = args.warmup_steps if args.warmup_steps >= 0 else min(20, max(1, total_steps // 10))

    def _lr_lambda(step_idx: int) -> float:
        cur = step_idx + 1
        if warmup_steps > 0 and cur <= warmup_steps:
            return float(cur) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, float(cur - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_rows = []
    t_start = time.perf_counter()
    post_pad_w = None if args.post_padding_weight < 0 else float(args.post_padding_weight)
    post_sil_aud_w = None if args.post_silence_audio_weight < 0 else float(args.post_silence_audio_weight)

    for step in range(1, total_steps + 1):
        t_step = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        tot_l = tex_l = aud_l = 0.0
        for _ in range(args.grad_accum):
            batch_codes = []
            batch_prefixes = []
            batch_user_ends = []
            for _ in range(args.batch_size):
                c, pf, uef = rng.choice(cached_samples)
                batch_codes.append(c)
                batch_prefixes.append(pf)
                batch_user_ends.append(uef)
            codes = torch.cat(batch_codes, dim=0).to(device=args.device, non_blocking=True)
            loss, tl, al = compute_masked_sft_loss(
                lm,
                codes,
                prefix_frames=batch_prefixes,
                prefix_emb=prefix_emb,
                first_codebook_weight_multiplier=args.first_codebook_weight,
                text_padding_weight=args.text_padding_weight,
                user_end_frames=batch_user_ends,
                response_token_weight=args.response_token_weight,
                post_padding_weight=post_pad_w,
                post_silence_audio_weight=post_sil_aud_w,
            )
            (loss / args.grad_accum).backward()
            tot_l += float(loss.item()) / args.grad_accum
            tex_l += float(tl.item()) / args.grad_accum
            aud_l += float(al.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        cur_lr = float(opt.param_groups[0]["lr"])
        scheduler.step()

        step_sec = time.perf_counter() - t_step
        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        row = {
            "step": step,
            "loss": round(tot_l, 4),
            "text_loss": round(tex_l, 4),
            "audio_loss": round(aud_l, 4),
            "lr": cur_lr,
            "sec": round(step_sec, 2),
            "peak_gb": round(peak_gb, 2),
        }
        log_rows.append(row)
        if step % max(1, args.log_freq) == 0 or step == total_steps:
            print(
                f"[step {step}/{total_steps}] loss={tot_l:.4f} (text={tex_l:.4f}, audio={aud_l:.4f}) "
                f"lr={cur_lr:.2e} {step_sec:.2f}s/step peak={peak_gb:.2f}GB"
            )

        if args.ckpt_freq > 0 and step % args.ckpt_freq == 0:
            save_lora_only(lm, out_dir / f"ckpt_{step:05d}_lora.safetensors")

    save_lora_only(lm, out_dir / "final_lora.safetensors")
    if args.save_merged:
        export_merged_safetensors(lm, out_dir / "merged_model.safetensors")
    summary = {"steps": total_steps, "elapsed_sec": round(time.perf_counter() - t_start, 2), "lora_stats": stats, "logs": log_rows}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PersonaPlex-7B 单卡 SFT LoRA 训练脚本")
    ap.add_argument("--data-manifest", required=True, help="单个 manifest.jsonl 或逗号分隔多个 manifest 路径")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--moshi-weight", default=None)
    ap.add_argument("--mimi-weight", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--scaling", type=float, default=2.0)
    ap.add_argument("--freeze-depformer", action="store_true")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--ft-embed", action="store_true")
    ap.add_argument("--duration-sec", type=float, default=35.0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--warmup-steps", type=int, default=-1, help="-1 时自动取 min(20, max(1, total_steps // 10))")
    ap.add_argument("--smoke-steps", type=int, default=0, help=">0 时仅跑少数步数测试显存与导出")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--first-codebook-weight", type=float, default=100.0)
    ap.add_argument("--text-padding-weight", type=float, default=0.5)
    ap.add_argument("--response-token-weight", type=float, default=1.0, help="user_end 之后实词文本损失倍率")
    ap.add_argument("--post-padding-weight", type=float, default=-1.0, help=">=0 时覆盖 user_end 后空白帧权重")
    ap.add_argument(
        "--post-silence-audio-weight",
        type=float,
        default=-1.0,
        help=">=0 时在 user_end 后的纯空闲静音帧（文本空白且 cb0=948）按比例缩放声学损失，消除 13:1 静音主导",
    )
    ap.add_argument("--use-system-prompt", action="store_true", help="前置对齐 102 帧 NATF2 + 系统提示")
    ap.add_argument("--voice-prompt", default="NATF2.pt")
    ap.add_argument("--voice-prompt-dir", default=None)
    ap.add_argument("--text-prompt", default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--init-lora", default=None, help="已有 final_lora.safetensors 续训路径")
    ap.add_argument("--log-freq", type=int, default=5)
    ap.add_argument("--ckpt-freq", type=int, default=200)
    ap.add_argument("--save-merged", action="store_true")
    ap.add_argument("--seed", type=int, default=20261202)
    return ap


def main(argv: list[str] | None = None) -> None:
    train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
