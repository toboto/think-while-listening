"""Phase 0 离线分析 CLI：读取 GPU 端 `personaplex_probe.py extract` 导出的 `.npz` 隐状态，
在 Mac 本机完成：
1. 逐层话权方向 `w_f` 提取与 800ms 提前预判 ROC-AUC（复现 2610.20763）；
2. 逐层失败读出 `w_c` K 折交叉验证 ROC-AUC（复现 2611.01639），自动选最优层 ℓc、ℓf；
3. 留出折上扫描双因子门 `speak_t = σ(a·c_t + b·f_t − θ)`，输出 `joint` vs `only_c` vs `only_f` vs `native`
   的延迟—准确率 Pareto 前沿、抢答率 PRR 与接管率 TOR。

用法：
  python phase0/analyze_probes.py \
      --data data/sgsm8k_p0_qfirst \
      --states-dir runs/p0_states \
      --transcripts runs/p0_states/asr.jsonl \
      --out runs/p0_gate_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from twl.eval.answer import numeric_match
from twl.eval.run_eval import load_meta
from twl.eval.timing import aggregate, sample_metrics
from twl.gate import (EpisodeTrace, fit_failure_probe, fit_initiative_vector,
                      roc_auc, sweep_two_factor_gate)

SILENCE_CB0 = 948  # PersonaPlex / Mimi 静音首码本（见 moshi/models/lm.py SILENCE_TOKENS[0]）


def _is_speaking_frame(text_tok: np.ndarray, audio_cb0: np.ndarray) -> np.ndarray:
    return ~((np.isin(text_tok, [0, 3])) & (audio_cb0 == SILENCE_CB0))


def _speaking_segments(speaking: np.ndarray, frame_sec: float) -> list[tuple[float, float]]:
    segs = []
    start = None
    for i, sp in enumerate(speaking):
        if sp and start is None:
            start = i
        elif not sp and start is not None:
            segs.append((round(start * frame_sec, 3), round(i * frame_sec, 3)))
            start = None
    if start is not None:
        segs.append((round(start * frame_sec, 3), round(len(speaking) * frame_sec, 3)))
    return segs


def _collect_f_pairs(speaking: np.ndarray, states_layer: np.ndarray, horizon_frames: int = 10):
    """在当前沉默帧中，未来 horizon_frames (10帧=800ms) 内出现开口的记为 pre_onset，否则记为 stay_silent。"""
    T = len(speaking)
    pre, sil = [], []
    for t in range(T - horizon_frames):
        if speaking[t]:
            continue
        if speaking[t + 1 : t + 1 + horizon_frames].any():
            pre.append(states_layer[t])
        else:
            sil.append(states_layer[t])
    return pre, sil


def analyze(
    metas: list[dict],
    states_dir: Path,
    transcripts: dict[str, str],
    n_folds: int = 5,
    l2: float = 10.0,
) -> dict:
    items = []
    for m in metas:
        npz_path = states_dir / f"{m['id']}.npz"
        if not npz_path.exists():
            continue
        z = np.load(npz_path)
        gold = m.get("meta", {}).get("gold")
        reply = transcripts.get(m["id"], "")
        correct = bool(numeric_match(reply, gold)) if gold is not None else False
        items.append({
            "meta": m,
            "states": z["states"].astype(np.float32),  # [T, L, D]
            "layers": z["layers"].astype(int).tolist(),
            "text_tokens": z["text_tokens"].astype(int),
            "audio_cb0": z["audio_cb0"].astype(int),
            "frame_sec": 1.0 / float(z["frame_rate"]),
            "correct": correct,
        })
    if len(items) < max(4, n_folds):
        raise ValueError(f"有效样本数过少（{len(items)}），至少需要 {max(4, n_folds)} 条")

    layers = items[0]["layers"]
    n_layers = len(layers)
    N = len(items)
    folds = np.arange(N) % n_folds

    # 1) 逐层交叉验证 f（800ms 开口预判）与 c（用户说完时刻隐状态预测答案正确性）
    f_aucs_per_layer: dict[int, float | None] = {}
    c_aucs_per_layer: dict[int, float | None] = {}
    oof_c_probe: list[list[np.ndarray]] = [[np.zeros(0) for _ in range(N)] for _ in range(n_layers)]
    oof_f_proj: list[list[np.ndarray]] = [[np.zeros(0) for _ in range(N)] for _ in range(n_layers)]

    for li, layer_id in enumerate(layers):
        f_scores_all, f_labels_all = [], []
        c_scores_oof = np.zeros(N, dtype=np.float64)
        c_labels = np.array([int(it["correct"]) for it in items], dtype=int)

        # 每个样本在 user_end 帧的隐状态作为 c 的锚点表征
        end_states = np.stack([
            it["states"][min(len(it["states"]) - 1, max(0, int(round(it["meta"]["user_end"] / it["frame_sec"])) - 1)), li]
            for it in items
        ], axis=0)

        for fold in range(n_folds):
            tr_idx = np.flatnonzero(folds != fold)
            va_idx = np.flatnonzero(folds == fold)

            # 拟合 f
            pre_tr, sil_tr = [], []
            for idx in tr_idx:
                sp = _is_speaking_frame(items[idx]["text_tokens"], items[idx]["audio_cb0"])
                p, s = _collect_f_pairs(sp, items[idx]["states"][:, li])
                pre_tr.extend(p)
                sil_tr.extend(s)
            if pre_tr and sil_tr:
                wf = fit_initiative_vector(np.stack(pre_tr), np.stack(sil_tr))
            else:
                wf = np.zeros(items[0]["states"].shape[-1], dtype=np.float32)

            for idx in va_idx:
                oof_f_proj[li][idx] = items[idx]["states"][:, li] @ wf
                sp = _is_speaking_frame(items[idx]["text_tokens"], items[idx]["audio_cb0"])
                p, s = _collect_f_pairs(sp, items[idx]["states"][:, li])
                if p and s:
                    f_scores_all.append(np.concatenate([np.stack(p) @ wf, np.stack(s) @ wf]))
                    f_labels_all.append(np.array([1] * len(p) + [0] * len(s)))

            # 拟合 c
            probe = fit_failure_probe(end_states[tr_idx], c_labels[tr_idx], l2=l2)
            c_scores_oof[va_idx] = probe.logit(end_states[va_idx])
            for idx in va_idx:
                oof_c_probe[li][idx] = probe.logit(items[idx]["states"][:, li])

        f_aucs_per_layer[layer_id] = (
            roc_auc(np.concatenate(f_scores_all), np.concatenate(f_labels_all)) if f_scores_all else None
        )
        c_aucs_per_layer[layer_id] = roc_auc(c_scores_oof, c_labels)

    best_li_f = max(range(n_layers), key=lambda i: f_aucs_per_layer[layers[i]] or -1.0)
    best_li_c = max(range(n_layers), key=lambda i: c_aucs_per_layer[layers[i]] or -1.0)

    # 2) 构造留出预测轨迹并跑原生基线 + 两因子门扫描
    episodes: list[EpisodeTrace] = []
    native_rows = []
    for idx, it in enumerate(items):
        m = it["meta"]
        fsec = it["frame_sec"]
        T = len(it["states"])
        sp = _is_speaking_frame(it["text_tokens"], it["audio_cb0"])
        native_rows.append(sample_metrics(_speaking_segments(sp, fsec), m, correct=it["correct"]))

        ans_events = [e["time"] for e in m.get("events", []) if e["kind"] == "answerable"]
        ans_s = min(ans_events) if ans_events else float(m["user_end"])
        ans_frame = int(np.ceil(ans_s / fsec))
        correct_if_speak = (np.arange(T) >= ans_frame) & bool(it["correct"])
        episodes.append(EpisodeTrace(
            id=m["id"],
            c=oof_c_probe[best_li_c][idx],
            f=oof_f_proj[best_li_f][idx],
            user_start_s=float(m.get("user_start") or 0.0),
            user_end_s=float(m["user_end"]),
            answerable_s=ans_s,
            pauses_s=[(float(p[0]), float(p[1])) for p in m.get("pauses", [])],
            correct_if_speak_at=correct_if_speak,
            frame_sec=fsec,
        ))

    return {
        "n_episodes": N,
        "layers_evaluated": layers,
        "f_pre_onset_auc_by_layer": f_aucs_per_layer,
        "c_correctness_auc_by_layer": c_aucs_per_layer,
        "selected_layer_f": layers[best_li_f],
        "selected_layer_c": layers[best_li_c],
        "native_baseline": aggregate(native_rows),
        "pareto_frontiers": sweep_two_factor_gate(episodes),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--states-dir", required=True)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--l2", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    with open(a.transcripts, encoding="utf-8") as f:
        trans = {d["id"]: d["text"] for d in map(json.loads, f)}
    report = analyze(load_meta(Path(a.data)), Path(a.states_dir), trans, n_folds=a.folds, l2=a.l2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "pareto_frontiers"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
