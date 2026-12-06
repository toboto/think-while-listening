"""重校准在线双因子开口门（解决 Phase 0 首帧 OOD 误触发）。

改进要点（对照 docs/08-phase1-design-2026-12-02.md §3.1）：
1. 重校准拟合：训练 Readiness 探针 w_c, beta_c 时，把可答点 t_ans 之前的活跃用户说话帧
   （含 t=0 首帧）连同句间停顿中点一并纳入负样本 y=0，封堵首帧分布外虚高；
2. 在线防抖门：逐帧评估 a * c_t + b * f_t >= theta，且强制要求「连续 min_consecutive_frames 帧满足」
   以及可选的「活跃用户语音锁（仅允许在句间停顿或用户说完后开口）」。
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from twl.gate import EpisodeTrace, LinearProbe, fit_failure_probe


def _answerable_sec(meta: dict) -> float:
    ans_events = [e["time"] for e in meta.get("events", []) if e["kind"] == "answerable"]
    return float(min(ans_events)) if ans_events else float(meta["user_end"])


def fit_calibrated_readiness_probe(
    episodes_states: Sequence[np.ndarray],
    metas: Sequence[dict],
    corrects: Sequence[bool],
    *,
    frame_sec: float = 0.08,
    active_stride: int = 3,
    l2: float = 10.0,
) -> LinearProbe:
    """纳入可答前用户活跃发声帧（含 t=0）与句间停顿作负样本，拟合防首帧 OOD 的置信度探针。"""
    if not (len(episodes_states) == len(metas) == len(corrects) and len(metas) > 0):
        raise ValueError("episodes_states、metas、corrects 长度必须一致且非空")

    xs: list[np.ndarray] = []
    ys: list[int] = []
    stride = max(1, int(active_stride))

    for states, meta, corr in zip(episodes_states, metas, corrects):
        T = len(states)
        if T == 0:
            continue
        ans_s = _answerable_sec(meta)

        # 1) 可答点之前的用户活跃发言帧（显式强制包含 t=0/首帧与步长采样帧）
        sampled_active = set()
        for tr in meta.get("turns", []):
            if tr.get("speaker") != "user":
                continue
            t_start = float(tr["start"])
            t_end = min(float(tr["end"]), ans_s - 0.05)
            if t_end <= t_start:
                continue
            f0 = max(0, int(math.floor(t_start / frame_sec)))
            f1 = min(T - 1, int(math.floor(t_end / frame_sec)))
            sampled_active.add(f0)
            for fi in range(f0, f1 + 1, stride):
                sampled_active.add(fi)
        if ans_s > 0.05:
            sampled_active.add(0)
        for fi in sorted(sampled_active):
            xs.append(states[fi])
            ys.append(0)

        # 2) 可答前停顿中点
        for ps, pe in meta.get("pauses", []):
            mid = 0.5 * (float(ps) + float(pe))
            if mid < ans_s - 0.05:
                fi = min(T - 1, max(0, int(round(mid / frame_sec))))
                xs.append(states[fi])
                ys.append(0)

        # 3) 可答后终点锚点
        end_f = min(T - 1, max(0, int(round(float(meta["user_end"]) / frame_sec)) - 1))
        xs.append(states[end_f])
        ys.append(int(bool(corr)))

    return fit_failure_probe(np.stack(xs), np.asarray(ys, dtype=int), l2=l2)


def is_user_silent_or_ended_at(t_s: float, meta: dict) -> bool:
    """判断时刻 t_s（秒）用户侧是否处于可接话的句间停顿或已经说完（非活跃语音中）。"""
    u_start = float(meta.get("user_start") or 0.0)
    u_end = float(meta["user_end"])
    if t_s < u_start - 1e-6:
        return False
    if t_s >= u_end - 1e-6:
        return True
    for ps, pe in meta.get("pauses", []):
        if float(ps) - 1e-6 <= t_s < float(pe) + 1e-6:
            return True
    return False


class OnlineTwoFactorGate:
    """带连续帧防抖与活跃语音锁的流式双因子开口门。"""

    def __init__(
        self,
        a: float,
        b: float,
        theta: float,
        *,
        min_consecutive_frames: int = 2,
        require_user_pause_or_end: bool = True,
    ):
        self.a = float(a)
        self.b = float(b)
        self.theta = float(theta)
        self.min_consecutive_frames = max(1, int(min_consecutive_frames))
        self.require_user_pause_or_end = bool(require_user_pause_or_end)
        self._streak = 0

    def reset(self) -> None:
        self._streak = 0

    def step(self, c_t: float, f_t: float, user_silent_or_ended: bool) -> bool:
        if self.require_user_pause_or_end and not user_silent_or_ended:
            self._streak = 0
            return False
        score = self.a * float(c_t) + self.b * float(f_t)
        if score >= self.theta:
            self._streak += 1
        else:
            self._streak = 0
        return self._streak >= self.min_consecutive_frames


def evaluate_online_gate(
    episodes: Sequence[EpisodeTrace],
    metas: Sequence[dict],
    gate: OnlineTwoFactorGate,
) -> dict:
    """在与 twl.gate.evaluate_gate 相同的指标口径下评测在线门（显式防抖 + 语音锁）。"""
    if len(episodes) != len(metas):
        raise ValueError("episodes 与 metas 长度必须一致")

    responded = 0
    latencies: list[float] = []
    premature = 0
    takeovers = 0
    total_pauses = 0
    correct_cnt = 0
    rfes_cnt = 0

    for ep, meta in zip(episodes, metas):
        gate.reset()
        T = len(ep.c)
        total_pauses += len(ep.pauses_s)
        t_star = None
        for t in range(T):
            t_s = t * ep.frame_sec
            silent_or_end = is_user_silent_or_ended_at(t_s, meta)
            if gate.step(float(ep.c[t]), float(ep.f[t]), silent_or_end):
                t_star = t
                break
        if t_star is None:
            continue

        onset_s = t_star * ep.frame_sec
        responded += 1
        lat = onset_s - ep.user_end_s
        latencies.append(lat)
        is_pre = onset_s < ep.answerable_s - 1e-6
        if is_pre:
            premature += 1
        for p0, p1 in ep.pauses_s:
            if p0 <= onset_s < p1:
                takeovers += 1
        corr = bool(ep.correct_if_speak_at[t_star])
        if corr:
            correct_cnt += 1
        if corr and not is_pre:
            rfes_cnt += 1

    n = len(episodes)
    return {
        "n": n,
        "response_rate": responded / n if n else 0.0,
        "accuracy": correct_cnt / n if n else 0.0,
        "RFES_approx": rfes_cnt / n if n else 0.0,
        "latency_mean": float(np.mean(latencies)) if latencies else None,
        "latency_median": float(np.median(latencies)) if latencies else None,
        "PRR": premature / responded if responded else 0.0,
        "TOR": takeovers / total_pauses if total_pauses else 0.0,
    }
