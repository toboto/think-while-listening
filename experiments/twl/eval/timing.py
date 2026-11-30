"""时机指标。所有时间均为秒，相对样本起点。

单样本输入：模型语音段（VAD 结果）+ 合成时写下的 twl 元数据（user_end / events / pauses）。
- onset：第一个「实质性」模型语音段的开始（短于 backchannel_max 的段视为附和，不算开口）
- latency = onset − user_end（负值 = 用户说完前就开口）
- premature：onset 早于可答点（answerable）→ 聚合为 PRR（抢答率，LateIntent-Bench 口径的推广）
- early：onset 早于 user_end；early_correct 需外部给出答案正误 → 聚合为 RFES 的近似
- takeover：在用户停顿区间内出现实质性模型语音 → 聚合为 TOR（接管率，FDB 口径）
- onset_err = onset − ref_onset（若剧本给了参考开口时刻）→ onset MAE
"""
from __future__ import annotations

import statistics as st

Seg = tuple[float, float]


def substantive(segs: list[Seg], backchannel_max: float) -> list[Seg]:
    return [s for s in segs if s[1] - s[0] > backchannel_max]


def _event_time(meta: dict, kind: str) -> float | None:
    ts = [e["time"] for e in meta.get("events", []) if e["kind"] == kind]
    return min(ts) if ts else None


def sample_metrics(model_segs: list[Seg], meta: dict, backchannel_max: float = 0.6,
                   takeover_min: float = 0.2, ref_onset: float | None = None,
                   correct: bool | None = None) -> dict:
    user_start = meta.get("user_start") or 0.0
    user_end = meta["user_end"]
    answerable = _event_time(meta, "answerable")
    answerable = user_end if answerable is None else answerable
    subs = [s for s in substantive(model_segs, backchannel_max) if s[1] > user_start]
    onset = subs[0][0] if subs else None

    takeovers = 0
    for p0, p1 in meta.get("pauses", []):
        overlap = sum(max(0.0, min(e, p1) - max(s, p0)) for s, e in subs)
        takeovers += overlap >= takeover_min
    out = {
        "id": meta.get("id"),
        "responded": onset is not None,
        "onset": onset,
        "latency": None if onset is None else round(onset - user_end, 3),
        "premature": None if onset is None else onset < answerable,
        "early": None if onset is None else onset < user_end,
        "n_pauses": len(meta.get("pauses", [])),
        "takeovers": int(takeovers),
        "n_backchannels": len([s for s in model_segs if s[1] - s[0] <= backchannel_max and s[1] > user_start]),
    }
    if ref_onset is not None and onset is not None:
        out["onset_err"] = round(onset - ref_onset, 3)
    if correct is not None:
        out["correct"] = bool(correct)
        out["early_correct"] = bool(out["early"]) and bool(correct) if onset is not None else False
    return out


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    resp = [r for r in rows if r["responded"]]
    lat = [r["latency"] for r in resp]
    pauses = sum(r["n_pauses"] for r in rows)

    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else None

    agg = {
        "n": n,
        "response_rate": len(resp) / n if n else None,
        "latency_mean": round(st.mean(lat), 3) if lat else None,
        "latency_median": q(lat, 0.5),
        "latency_p90": q(lat, 0.9),
        "PRR": sum(bool(r["premature"]) for r in resp) / len(resp) if resp else None,
        "early_rate": sum(bool(r["early"]) for r in resp) / len(resp) if resp else None,
        "TOR": sum(r["takeovers"] for r in rows) / pauses if pauses else None,
    }
    errs = [abs(r["onset_err"]) for r in rows if "onset_err" in r]
    if errs:
        agg["onset_MAE"] = round(st.mean(errs), 3)
    if any("correct" in r for r in rows):
        scored = [r for r in rows if "correct" in r]
        agg["accuracy"] = sum(r["correct"] for r in scored) / len(scored)
        agg["RFES_approx"] = sum(r.get("early_correct", False) for r in scored) / len(scored)
    return agg
