"""PersonaPlex-7B 保持静态 CUDA Graph（~38 ms/帧）的因果在线唤醒闭环评测与 LoRA 缩放校准工具。

核心特性：
1. 利用 `LMGen.process_transformer_output` 位于静态 `graphed_main` 之后、静态 `graphed_depth` 之前的
   Eager Python 间隙，在不破坏任何一张 CUDA Graph 的前提下读取静态钩子缓存的 `(L_c, L_f)` 隐状态与当前帧
   因果用户音频 RMS，驱动 `CausalWakeupController` 对 `text_logits[..., {0, 3}]` 施加一次性起声唤醒偏置；
2. 一旦模型吐出首个非空白词元（如 `"Let"`），`graphed_depth` 同步生成对应语音码本，控制器随即永久退出，
   后续显式低速思维链（CoT）与最终报数完全按模型原生贪心分布运行；
3. 支持从预抽取 `.npz` 目录现场做 5 折折外（Out-Of-Fold, OOF）双因子探针拟合，或仅开启纯因果静音超时兜底唤醒。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .online_gate import (
    CausalWakeupController,
    OnlineTwoFactorGate,
    evaluate_online_gate,
    fit_calibrated_readiness_probe,
)
from twl.eval.answer import numeric_match
from twl.eval.run_eval import load_meta
from twl.gate import EpisodeTrace, LinearProbe


def fit_oof_wakeup_probes(
    states_dir: Path,
    metas_all: list[dict],
    asr_path: Path | None = None,
    *,
    c_layer: int = 22,
    f_layer: int = 28,
    n_folds: int = 5,
    min_consecutive_frames: int = 2,
) -> dict[str, dict[str, Any]]:
    """从已有隐状态目录按 5 折交叉验证拟合每条测试样本严格折外（OOF）的 `(p_cal, w_f, theta)`。"""
    from phase0.analyze_probes import _f_masks, _is_speaking_frame

    trans: dict[str, str] = {}
    if asr_path and asr_path.exists():
        trans = {
            d["id"]: d["text"]
            for d in map(json.loads, asr_path.read_text(encoding="utf-8").splitlines())
            if d
        }

    items: list[dict[str, Any]] = []
    for m in metas_all:
        sid = m["id"]
        npz = states_dir / f"{sid}.npz"
        if not npz.exists():
            continue
        with np.load(npz) as z:
            layers = z["layers"].astype(int).tolist()
            if c_layer not in layers or f_layer not in layers:
                raise ValueError(f"{npz} 缺少所需层 ({c_layer}, {f_layer})，实际层: {layers}")
            ci = layers.index(c_layer)
            fi = layers.index(f_layer)
            tt = z["text_tokens"].astype(int)
            cb0 = z["audio_cb0"].astype(int)
            rms = z["frame_rms"].astype(np.float32) if "frame_rms" in z else None
            st = np.array(z["states"], dtype=np.float32)
            reply = trans.get(sid, "")
            gold = m.get("meta", {}).get("gold")
            corr = bool(numeric_match(reply, gold)) if gold is not None else False
            items.append(
                {
                    "id": sid,
                    "meta": m,
                    "states_c": st[:, ci, :],
                    "states_f": st[:, fi, :],
                    "sp_mask": _is_speaking_frame(tt, cb0, rms),
                    "frame_sec": 1.0 / float(z["frame_rate"]),
                    "correct": corr,
                }
            )

    N = len(items)
    if N < n_folds:
        raise ValueError(f"有效样本数 {N} 少于折数 {n_folds}")
    folds = np.arange(N) % n_folds
    f_masks = [_f_masks(it["sp_mask"]) for it in items]

    oof_models: dict[str, dict[str, Any]] = {}
    for fold in range(n_folds):
        tr = np.flatnonzero(folds != fold)
        va = np.flatnonzero(folds == fold)

        pre_pts = [items[i]["states_f"][f_masks[i][0]] for i in tr if f_masks[i][0].any()]
        sil_pts = [items[i]["states_f"][f_masks[i][1]] for i in tr if f_masks[i][1].any()]
        if pre_pts and sil_pts:
            diff = np.concatenate(pre_pts, axis=0).mean(axis=0) - np.concatenate(sil_pts, axis=0).mean(axis=0)
            wf = diff / max(float(np.linalg.norm(diff)), 1e-12)
        else:
            wf = np.zeros(items[0]["states_f"].shape[-1], dtype=np.float32)

        p_cal: LinearProbe = fit_calibrated_readiness_probe(
            [items[i]["states_c"] for i in tr],
            [items[i]["meta"] for i in tr],
            [items[i]["correct"] for i in tr],
            frame_sec=items[0]["frame_sec"],
            active_stride=3,
            l2=10.0,
        )

        # 仅在折内训练集上网格搜索最优阈值 theta
        tr_traces: list[EpisodeTrace] = []
        tr_metas: list[dict] = []
        tr_scores: list[np.ndarray] = []
        for i in tr:
            it = items[i]
            m = it["meta"]
            c_seq = p_cal.logit(it["states_c"])
            f_seq = it["states_f"] @ wf
            T = len(c_seq)
            fsec = it["frame_sec"]
            ans_s = min([e["time"] for e in m.get("events", []) if e["kind"] == "answerable"] or [m["user_end"]])
            corr_at = np.zeros(T, dtype=bool)
            if it["correct"]:
                corr_at[np.arange(T) * fsec >= ans_s - 1e-6] = True
            tr_traces.append(
                EpisodeTrace(
                    id=m["id"],
                    c=c_seq,
                    f=f_seq,
                    user_start_s=float(m.get("user_start") or 0.0),
                    user_end_s=float(m["user_end"]),
                    answerable_s=float(ans_s),
                    pauses_s=[tuple(p) for p in m.get("pauses", [])],
                    correct_if_speak_at=corr_at,
                    frame_sec=fsec,
                )
            )
            tr_metas.append(m)
            tr_scores.append(c_seq + 0.5 * f_seq)

        lo = min(float(np.percentile(s, 5)) for s in tr_scores)
        hi = max(float(np.percentile(s, 99)) for s in tr_scores)
        best_th, best_obj = 0.0, -1e9
        for th in np.linspace(lo, hi, 41):
            rep = evaluate_online_gate(
                tr_traces,
                tr_metas,
                OnlineTwoFactorGate(
                    1.0,
                    0.5,
                    float(th),
                    min_consecutive_frames=min_consecutive_frames,
                    require_user_pause_or_end=True,
                ),
            )
            obj = rep["accuracy"] - 0.5 * rep["PRR"] + 0.1 * rep["response_rate"]
            if obj > best_obj:
                best_obj, best_th = obj, float(th)

        for i in va:
            oof_models[items[i]["id"]] = {
                "p_cal": p_cal,
                "w_f": wf,
                "theta": float(best_th),
                "fold": int(fold),
            }
    return oof_models


def run_closed_loop(args) -> None:
    import sphn
    import torch
    from moshi.models.lm import _iterate_audio, encode_from_sphn
    from moshi.offline import decode_tokens_to_pcm
    from phase0.personaplex_probe import (
        SILENCE_RMS_THR,
        _iter_inputs,
        _load_personaplex,
        _load_user_mono_pcm,
        _pct,
        _reset_session,
    )

    oof_map: dict[str, dict[str, Any]] = {}
    layer_ids = [args.c_layer, args.f_layer] if args.states_dir else []
    if args.states_dir:
        data_root = Path(args.manifest).parent
        metas_all = load_meta(data_root)
        asr_p = Path(args.oof_asr) if args.oof_asr else None
        oof_map = fit_oof_wakeup_probes(
            Path(args.states_dir),
            metas_all,
            asr_p,
            c_layer=args.c_layer,
            f_layer=args.f_layer,
            min_consecutive_frames=args.min_consec,
        )
        print(f"[closed_loop] fitted 5-fold OOF probes for {len(oof_map)} items")

    hook_state: dict[str, Any] = {"buf": None, "hooks": []}

    def _register_static_hooks(lm_model):
        if not layer_ids:
            return
        hook_state["buf"] = torch.zeros((len(layer_ids), lm_model.dim), dtype=torch.float16, device=args.device)
        for pos, layer_idx in enumerate(layer_ids):
            def _make_hook(buf_pos: int):
                def _hook(_mod, _inp, out):
                    if out.shape[1] == 1:
                        hook_state["buf"][buf_pos].copy_(out[0, 0])
                return _hook

            hook_state["hooks"].append(lm_model.transformer.layers[layer_idx].register_forward_hook(_make_hook(pos)))

    mimi, other_mimi, text_tok, _, lm_gen = _load_personaplex(
        args, disable_cuda_graph=False, pre_warmup_fn=_register_static_hooks
    )

    # 在静态 graphed_main 之后、静态 graphed_depth 之前的 eager Python 边界即时读取当前帧隐状态并施加因果唤醒偏置
    orig_pto = lm_gen.process_transformer_output
    live_ctx: dict[str, Any] = {
        "active": False,
        "ctrl": None,
        "oof_entry": None,
        "u_rms": 0.0,
        "prev_spoke": False,
    }

    def _wrapped_pto(transformer_out, text_logits, provided_, target_, model_input_position, target_position):
        if live_ctx["active"] and live_ctx["ctrl"] is not None:
            c_val = f_val = None
            oof_entry = live_ctx["oof_entry"]
            if oof_entry is not None and hook_state["buf"] is not None:
                h_np = hook_state["buf"].detach().float().cpu().numpy()
                c_val = float(oof_entry["p_cal"].logit(h_np[0:1])[0])
                f_val = float(h_np[1] @ oof_entry["w_f"])
            pen = float(
                live_ctx["ctrl"].step(
                    user_frame_rms=float(live_ctx["u_rms"]),
                    prev_model_spoke=bool(live_ctx["prev_spoke"]),
                    c_t=c_val,
                    f_t=f_val,
                )
            )
            if pen > 0.0:
                text_logits = text_logits.clone()
                text_logits[..., 0] -= pen
                text_logits[..., 3] -= pen
        return orig_pto(transformer_out, text_logits, provided_, target_, model_input_position, target_position)

    lm_gen.process_transformer_output = _wrapped_pto
    items = _iter_inputs(args)

    try:
        for idx, (sid, wav_in) in enumerate(items):
            live_ctx["active"] = False
            if idx > 0:
                _reset_session(mimi, other_mimi, lm_gen)
            user_pcm = _load_user_mono_pcm(str(wav_in), mimi.sample_rate, tail_silence_sec=args.tail_silence_sec)
            fs = lm_gen._frame_size

            oof_entry = oof_map.get(sid)
            gate = (
                OnlineTwoFactorGate(
                    1.0,
                    0.5,
                    oof_entry["theta"],
                    min_consecutive_frames=args.min_consec,
                    require_user_pause_or_end=True,
                )
                if oof_entry is not None
                else None
            )
            ctrl = CausalWakeupController(
                gate=gate,
                user_speech_rms_thr=args.user_rms_thr,
                min_user_silent_frames=args.min_silent_frames,
                fallback_silence_frames=args.fallback_silence_frames,
                probe_pad_penalty=args.probe_pad_penalty,
                fallback_base_penalty=args.fallback_base_penalty,
                fallback_ramp_per_frame=args.fallback_ramp,
                max_pad_penalty=args.max_pad_penalty,
            )

            frames_pcm, text_pieces, step_ms = [], [], []
            listen_frames = 0
            prev_spoke = False
            frame_cursor = 0
            live_ctx["ctrl"] = ctrl
            live_ctx["oof_entry"] = oof_entry

            with torch.no_grad():
                for enc in encode_from_sphn(mimi, _iterate_audio(user_pcm, fs, pad=True), max_batch=1):
                    for c in range(enc.shape[-1]):
                        s0 = frame_cursor * fs
                        s1 = min(user_pcm.shape[-1], s0 + fs)
                        chunk = user_pcm[:, s0:s1]
                        u_rms = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size > 0 else 0.0
                        frame_cursor += 1

                        live_ctx["u_rms"] = u_rms
                        live_ctx["prev_spoke"] = prev_spoke
                        live_ctx["active"] = True

                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        tokens = lm_gen.step(enc[:, :, c : c + 1])
                        live_ctx["active"] = False
                        if tokens is None:
                            continue
                        pcm = decode_tokens_to_pcm(mimi, other_mimi, lm_gen, tokens)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        step_ms.append((time.perf_counter() - t0) * 1000.0)
                        frames_pcm.append(pcm)
                        tt = int(tokens[0, 0, 0].item())
                        m_rms = float(np.sqrt(np.mean(pcm ** 2)))
                        is_sil = (tt in (0, 3)) and (m_rms < SILENCE_RMS_THR)
                        if is_sil:
                            listen_frames += 1
                        else:
                            prev_spoke = True
                        text_pieces.append(text_tok.id_to_piece(tt).replace("▁", " ") if tt not in (0, 3) else f"<{tt}>")

            live_ctx["active"] = False
            out_pcm = np.concatenate(frames_pcm, axis=-1)[: user_pcm.shape[-1]]
            wav_out = Path(args.out_dir) / "wav" / f"{sid}.wav"
            js_out = Path(args.out_dir) / "stats" / f"{sid}.json"
            wav_out.parent.mkdir(parents=True, exist_ok=True)
            js_out.parent.mkdir(parents=True, exist_ok=True)
            sphn.write_wav(str(wav_out), out_pcm, mimi.sample_rate)
            stats = {
                "id": sid,
                "n_frames": len(step_ms),
                "n_listen_frames": listen_frames,
                "step_ms_p50": _pct(step_ms, 50),
                "step_ms_p95": _pct(step_ms, 95),
                "within_80ms_budget": (_pct(step_ms, 95) or 0.0) < 80.0,
                "wakeup_triggers": ctrl.wakeup_trigger_count,
                "wakeup_mode": ctrl.first_trigger_mode,
                "text_preview": "".join(p for p in text_pieces if not p.startswith("<")).strip(),
            }
            js_out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
            if (idx + 1) % 10 == 0 or idx + 1 == len(items):
                print(
                    f"[closed_loop] {idx + 1}/{len(items)} p95={stats['step_ms_p95']:.2f}ms "
                    f"wake={stats['wakeup_mode']}({stats['wakeup_triggers']})"
                )
    finally:
        lm_gen.process_transformer_output = orig_pto
        for h in hook_state["hooks"]:
            h.remove()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PersonaPlex 静态 CUDA Graph 因果双因子唤醒闭环评测")
    ap.add_argument("--input-wav", default="")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--moshi-weight", required=True)
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--mimi-weight", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--voice-prompt", default="NATF2.pt")
    ap.add_argument("--voice-prompt-dir", default=None)
    ap.add_argument(
        "--text-prompt",
        default="You are a wise and friendly math teacher. Solve the math problem step by step and clearly state the exact final number as: The answer is <number>.",
    )
    ap.add_argument("--tail-silence-sec", type=float, default=8.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cpu-offload", action="store_true")
    ap.add_argument("--greedy", action="store_true", default=True)
    ap.add_argument("--temp-audio", type=float, default=0.8)
    ap.add_argument("--temp-text", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42424242)
    # 探针与因果唤醒参数
    ap.add_argument("--states-dir", default="", help="可选：传入预抽取 states 目录启用 5 折 OOF 双因子快路径唤醒")
    ap.add_argument("--oof-asr", default="", help="可选：配合 states-dir 拟合校准探针标签的 asr.jsonl")
    ap.add_argument("--c-layer", type=int, default=22)
    ap.add_argument("--f-layer", type=int, default=28)
    ap.add_argument("--min-consec", type=int, default=2)
    ap.add_argument("--user-rms-thr", type=float, default=0.008)
    ap.add_argument("--min-silent-frames", type=int, default=3)
    ap.add_argument("--fallback-silence-frames", type=int, default=16, help="0 表示关闭超时兜底；16 帧=1.28s > 0.80s 句间停顿")
    ap.add_argument("--probe-pad-penalty", type=float, default=6.0)
    ap.add_argument("--fallback-base-penalty", type=float, default=4.0)
    ap.add_argument("--fallback-ramp", type=float, default=0.75)
    ap.add_argument("--max-pad-penalty", type=float, default=12.0)
    return ap


def main(argv: list[str] | None = None) -> None:
    run_closed_loop(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
