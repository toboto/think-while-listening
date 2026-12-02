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
import gc
import json
from pathlib import Path

import numpy as np

from twl.eval.answer import numeric_match
from twl.eval.run_eval import load_meta
from twl.eval.timing import aggregate, sample_metrics
from twl.gate import (EpisodeTrace, fit_failure_probe, fit_initiative_vector,
                      roc_auc, sweep_two_factor_gate)

SILENCE_CB0 = 948  # PersonaPlex / Mimi 静音首码本（见 moshi/models/lm.py SILENCE_TOKENS[0]）
SILENCE_RMS_THR = 0.008


def _is_speaking_frame(text_tok: np.ndarray, audio_cb0: np.ndarray, frame_rms: np.ndarray | None = None) -> np.ndarray:
    if frame_rms is not None:
        return ~(np.isin(text_tok, [0, 3]) & (frame_rms < SILENCE_RMS_THR))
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


def _f_masks(speaking: np.ndarray, horizon_frames: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """返回沉默帧中未来 horizon_frames (10帧=800ms) 内开口 (pre_mask) 与保持沉默 (sil_mask) 的布尔掩码。"""
    T = len(speaking)
    pre_mask = np.zeros(T, dtype=bool)
    sil_mask = np.zeros(T, dtype=bool)
    for t in range(T - horizon_frames):
        if speaking[t]:
            continue
        if speaking[t + 1 : t + 1 + horizon_frames].any():
            pre_mask[t] = True
        else:
            sil_mask[t] = True
    return pre_mask, sil_mask


def _collect_f_pairs(speaking: np.ndarray, states_layer: np.ndarray, horizon_frames: int = 10):
    """在当前沉默帧中，未来 horizon_frames (10帧=800ms) 内出现开口的记为 pre_onset，否则记为 stay_silent。"""
    pre_mask, sil_mask = _f_masks(speaking, horizon_frames)
    return list(states_layer[pre_mask]), list(states_layer[sil_mask])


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
        with np.load(npz_path) as z:
            gold = m.get("meta", {}).get("gold")
            reply = transcripts.get(m["id"], "")
            correct = bool(numeric_match(reply, gold)) if gold is not None else False
            items.append({
                "meta": m,
                "npz_path": npz_path,
                "n_frames": int(z["states"].shape[0]),
                "state_dim": int(z["states"].shape[-1]),
                "layers": z["layers"].astype(int).tolist(),
                "text_tokens": z["text_tokens"].astype(int),
                "audio_cb0": z["audio_cb0"].astype(int),
                "frame_rms": z["frame_rms"].astype(np.float32) if "frame_rms" in z else None,
                "frame_sec": 1.0 / float(z["frame_rate"]),
                "correct": correct,
            })
    if len(items) < max(4, n_folds):
        raise ValueError(f"有效样本数过少（{len(items)}），至少需要 {max(4, n_folds)} 条")

    layers = items[0]["layers"]
    n_layers = len(layers)
    N = len(items)
    folds = np.arange(N) % n_folds

    # 1) 逐层交叉验证 f（800ms 开口预判）、c_competence（user_end 正确性）与 c_readiness（可答前停顿=0 vs 终点=correct）
    f_aucs_per_layer: dict[int, float | None] = {}
    c_comp_aucs_per_layer: dict[int, float | None] = {}
    c_read_aucs_per_layer: dict[int, float | None] = {}
    oof_c_probe: list[list[np.ndarray]] = [[np.zeros(0) for _ in range(N)] for _ in range(n_layers)]
    oof_f_proj: list[list[np.ndarray]] = [[np.zeros(0) for _ in range(N)] for _ in range(n_layers)]

    pre_pause_frames: list[list[int]] = []
    for it in items:
        m, fsec, T = it["meta"], it["frame_sec"], it["n_frames"]
        ans_events = [e["time"] for e in m.get("events", []) if e["kind"] == "answerable"]
        ans_s = min(ans_events) if ans_events else float(m["user_end"])
        pfs = []
        for ps, pe in m.get("pauses", []):
            mid = 0.5 * (float(ps) + float(pe))
            if mid < ans_s - 0.05:
                pfs.append(min(T - 1, max(0, int(round(mid / fsec)))))
        pre_pause_frames.append(pfs)

    state_dim = items[0]["state_dim"]
    sp_list = [
        _is_speaking_frame(it["text_tokens"], it["audio_cb0"], it["frame_rms"])
        for it in items
    ]
    f_masks = [_f_masks(sp) for sp in sp_list]
    pre_cnts = np.array([int(pm.sum()) for pm, _ in f_masks], dtype=np.int64)
    sil_cnts = np.array([int(sm.sum()) for _, sm in f_masks], dtype=np.int64)

    for li, layer_id in enumerate(layers):
        # 逐层按需读取 float16 隐状态 + 充分统计量（一阶和/计数），把 2GB 容器峰值内存压降至 <350MB
        layer_states = []
        pre_sums = np.zeros((N, state_dim), dtype=np.float64)
        sil_sums = np.zeros((N, state_dim), dtype=np.float64)
        for i, it in enumerate(items):
            with np.load(it["npz_path"]) as z:
                s16 = np.array(z["states"][:, li], copy=True)
            layer_states.append(s16)
            pm, sm = f_masks[i]
            if pre_cnts[i] > 0:
                pre_sums[i] = s16[pm].astype(np.float64).sum(axis=0)
            if sil_cnts[i] > 0:
                sil_sums[i] = s16[sm].astype(np.float64).sum(axis=0)

        f_scores_all, f_labels_all = [], []
        c_comp_oof = np.zeros(N, dtype=np.float64)
        read_scores_all, read_labels_all = [], []
        c_labels = np.array([int(it["correct"]) for it in items], dtype=int)

        # 每个样本在 user_end 帧的隐状态作为终点锚点表征（仅 [N, D] 转 float32）
        end_states = np.stack([
            layer_states[i][min(it["n_frames"] - 1, max(0, int(round(it["meta"]["user_end"] / it["frame_sec"])) - 1))].astype(np.float32)
            for i, it in enumerate(items)
        ], axis=0)

        for fold in range(n_folds):
            tr_idx = np.flatnonzero(folds != fold)
            va_idx = np.flatnonzero(folds == fold)

            # 拟合 f（利用逐样本充分统计量精确求解全局均值差单位向量，免栈帧矩阵）
            n_p = int(pre_cnts[tr_idx].sum())
            n_s = int(sil_cnts[tr_idx].sum())
            if n_p > 0 and n_s > 0:
                diff = pre_sums[tr_idx].sum(axis=0) / n_p - sil_sums[tr_idx].sum(axis=0) / n_s
                norm = float(np.linalg.norm(diff))
                wf = (diff / norm).astype(np.float32) if norm >= 1e-12 else np.zeros(state_dim, dtype=np.float32)
            else:
                wf = np.zeros(state_dim, dtype=np.float32)

            for idx in va_idx:
                proj = layer_states[idx].astype(np.float32) @ wf
                oof_f_proj[li][idx] = proj
                pm, sm = f_masks[idx]
                if pre_cnts[idx] > 0 and sil_cnts[idx] > 0:
                    f_scores_all.append(np.concatenate([proj[pm], proj[sm]]))
                    f_labels_all.append(np.array([1] * int(pre_cnts[idx]) + [0] * int(sil_cnts[idx])))

            # 拟合 c_competence（仅终点锚点预测 correctness）
            probe_comp = fit_failure_probe(end_states[tr_idx], c_labels[tr_idx], l2=l2)
            c_comp_oof[va_idx] = probe_comp.logit(end_states[va_idx])

            # 拟合 c_readiness（折内纳入可答前停顿中点作负锚点 label=0，user_end 作正/结果锚点 int(correct)）
            x_read, y_read = [], []
            for idx in tr_idx:
                for fi in pre_pause_frames[idx]:
                    x_read.append(layer_states[idx][fi].astype(np.float32))
                    y_read.append(0)
                x_read.append(end_states[idx])
                y_read.append(int(items[idx]["correct"]))
            probe_read = fit_failure_probe(np.stack(x_read), np.array(y_read, dtype=int), l2=l2)
            for idx in va_idx:
                s32 = layer_states[idx].astype(np.float32)
                oof_c_probe[li][idx] = probe_read.logit(s32)
                read_scores_all.append(float(probe_read.logit(end_states[idx : idx + 1])[0]))
                read_labels_all.append(int(items[idx]["correct"]))
                for fi in pre_pause_frames[idx]:
                    read_scores_all.append(float(probe_read.logit(s32[fi : fi + 1])[0]))
                    read_labels_all.append(0)

        del layer_states
        gc.collect()

        f_aucs_per_layer[layer_id] = (
            roc_auc(np.concatenate(f_scores_all), np.concatenate(f_labels_all)) if f_scores_all else None
        )
        c_comp_aucs_per_layer[layer_id] = roc_auc(c_comp_oof, c_labels)
        c_read_aucs_per_layer[layer_id] = (
            roc_auc(np.array(read_scores_all, dtype=np.float64), np.array(read_labels_all, dtype=int))
            if read_scores_all
            else None
        )

    best_li_f = max(range(n_layers), key=lambda i: f_aucs_per_layer[layers[i]] if f_aucs_per_layer[layers[i]] is not None else -1.0)
    use_readiness = any(v is not None for v in c_read_aucs_per_layer.values())
    c_sel_map = c_read_aucs_per_layer if use_readiness else c_comp_aucs_per_layer
    best_li_c = max(range(n_layers), key=lambda i: c_sel_map[layers[i]] if c_sel_map[layers[i]] is not None else -1.0)

    # 2) 构造留出预测轨迹并跑原生基线 + 两因子门扫描
    episodes: list[EpisodeTrace] = []
    native_rows = []
    for idx, it in enumerate(items):
        m = it["meta"]
        fsec = it["frame_sec"]
        T = it["n_frames"]
        sp = _is_speaking_frame(it["text_tokens"], it["audio_cb0"], it["frame_rms"])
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
        "c_correctness_auc_by_layer": c_comp_aucs_per_layer,
        "c_competence_auc_by_layer": c_comp_aucs_per_layer,
        "c_readiness_auc_by_layer": c_read_aucs_per_layer,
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
