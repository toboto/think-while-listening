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


class CausalWakeupController:
    """严格因果的流式防静默唤醒控制器（零 oracle 元数据依赖，兼容静态 CUDA Graph 推理）。

    工作原理：
    1. 仅使用当前帧因果用户声道能量 `user_frame_rms`、历史是否已开口 `prev_model_spoke`
       以及可选的残差流双因子探针读数 `(c_t, f_t)`；
    2. 在检测到用户曾经开口（`has_heard_user=True`）且模型尚未开口（`has_model_spoken=False`）前，
       绝不在导引静音或用户活跃发声帧施加任何干预；
    3. 一旦满足「双因子在线门连续确认就绪」（快路径，典型 `+0.24~0.32 s`）或「用户连续静音超过句间停顿上限
       `fallback_silence_frames`」（兜底路径，默认 `16` 帧 = `1.28 s > 0.80 s` 句内停顿），对空白占位词元
       `{0, 3}` 施加正惩罚 `pad_penalty`（从 `text_logits` 减去），并在模型吐出首个实词后立即永久退出干预，
       确保后续思维链（CoT）计算与句末自然收尾完全不受影响。
    """

    def __init__(
        self,
        *,
        gate: OnlineTwoFactorGate | None = None,
        user_speech_rms_thr: float = 0.008,
        min_user_silent_frames: int = 3,
        fallback_silence_frames: int = 16,
        probe_pad_penalty: float = 6.0,
        fallback_base_penalty: float = 4.0,
        fallback_ramp_per_frame: float = 0.75,
        max_pad_penalty: float = 12.0,
    ):
        self.gate = gate
        self.user_speech_rms_thr = float(user_speech_rms_thr)
        self.min_user_silent_frames = max(1, int(min_user_silent_frames))
        self.fallback_silence_frames = int(fallback_silence_frames)
        self.probe_pad_penalty = float(probe_pad_penalty)
        self.fallback_base_penalty = float(fallback_base_penalty)
        self.fallback_ramp_per_frame = float(fallback_ramp_per_frame)
        self.max_pad_penalty = float(max_pad_penalty)
        self.reset()

    def reset(self) -> None:
        self.has_heard_user = False
        self.has_model_spoken = False
        self.user_silent_streak = 0
        self.wakeup_trigger_count = 0
        self.first_trigger_mode: str | None = None
        if self.gate is not None:
            self.gate.reset()

    def step(
        self,
        *,
        user_frame_rms: float,
        prev_model_spoke: bool = False,
        c_t: float | None = None,
        f_t: float | None = None,
    ) -> float:
        """推进一帧（80 ms），返回当前步应从空白词元 `{0, 3}` logits 上扣减的非负惩罚值。"""
        if prev_model_spoke:
            self.has_model_spoken = True
        if self.has_model_spoken:
            return 0.0

        is_user_active = float(user_frame_rms) >= self.user_speech_rms_thr
        if is_user_active:
            self.has_heard_user = True
            self.user_silent_streak = 0
            if self.gate is not None:
                self.gate.reset()
            return 0.0

        if not self.has_heard_user:
            return 0.0

        self.user_silent_streak += 1
        penalty = 0.0
        mode = None

        # 快路径：双因子在线门（在句内停顿期靠 c_t + f_t 抑制误触发，在可答结束后快速唤醒）
        if self.gate is not None and c_t is not None and f_t is not None:
            allow_check = self.user_silent_streak >= self.min_user_silent_frames
            if self.gate.step(float(c_t), float(f_t), user_silent_or_ended=allow_check):
                penalty = max(penalty, self.probe_pad_penalty)
                mode = "probe"

        # 兜底路径：超过句间停顿安全上限（例如 16 帧 = 1.28s > 0.80s 句内停顿）后渐进唤醒
        if self.fallback_silence_frames > 0 and self.user_silent_streak >= self.fallback_silence_frames:
            extra = self.user_silent_streak - self.fallback_silence_frames
            fb_pen = min(
                self.max_pad_penalty,
                self.fallback_base_penalty + self.fallback_ramp_per_frame * float(extra),
            )
            if fb_pen > penalty:
                penalty = fb_pen
                if mode is None:
                    mode = "fallback"

        if penalty > 0.0:
            self.wakeup_trigger_count += 1
            if self.first_trigger_mode is None:
                self.first_trigger_mode = mode
        return min(self.max_pad_penalty, float(penalty))


def apply_pad_penalty_np(
    logits: np.ndarray,
    penalty: float,
    pad_token_ids: Sequence[int] = (0, 3),
) -> np.ndarray:
    """在 NumPy logits 副本上对空白占位词元施加扣减惩罚（纯函数，供离线验证与测试）。"""
    out = np.asarray(logits, dtype=np.float32).copy()
    if penalty <= 0.0:
        return out
    for pid in pad_token_ids:
        out[..., int(pid)] -= float(penalty)
    return out
