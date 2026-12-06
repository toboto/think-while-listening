"""DuplexPO（2607.07148）与本项目 TWL 元数据的轻量化桥接器。

功能：
1. 复用 Phase 0 验证的声学静音判据（`text_token in {0, 3} and frame_rms < 0.008`）把 rollout 解码为精确发声区间；
2. 从 TWL 元数据切分两类关键窗：
   - 可答前停顿窗（`has_reference=False`，任何开口即扣 `false_alarm=-0.5`）；
   - 可答后回复窗（`has_reference=True`，非对称高斯发声时机分 + 可选算术准确度奖励）；
3. 输出事件组内标准化 GRPO 优势（与 `DuplexPO_official` `FCDRConfig` / `GRPOConfig` 参数对齐）。
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class SpeechInterval:
    start_s: float
    end_s: float | None = None
    termination: str = "unknown"


@dataclass(frozen=True)
class TWLWindow:
    window_id: str
    conversation_id: str
    kind: str  # "pre_answerable_pause" | "turn"
    frame_duration_s: float
    sample_start_frame: int
    sample_end_frame: int
    reference_start_s: float
    reference_end_s: float
    has_reference: bool
    metadata: dict = field(default_factory=dict)

    @property
    def reference_start_frame(self) -> int:
        return int(round(self.reference_start_s / self.frame_duration_s))

    @property
    def reference_end_frame(self) -> int:
        return int(round(self.reference_end_s / self.frame_duration_s))

    @property
    def sample_end_s(self) -> float:
        return self.sample_end_frame * self.frame_duration_s


class PersonaPlexTraceDecoder:
    """按 Phase 0 实测验证的文本+RMS 静音判据解码 rollout 帧序列。"""

    def __init__(self, silence_ids: Sequence[int] = (0, 3), silence_rms_thr: float = 0.008):
        self.silence_ids = frozenset(int(x) for x in silence_ids)
        self.silence_rms_thr = float(silence_rms_thr)

    def decode_frames(
        self,
        text_tokens: Sequence[int],
        frame_rms: Sequence[float] | None,
        *,
        sample_start_frame: int,
        frame_duration_s: float = 0.08,
    ) -> list[SpeechInterval]:
        if frame_rms is not None and len(frame_rms) != len(text_tokens):
            raise ValueError("text_tokens 与 frame_rms 长度必须一致")
        intervals: list[SpeechInterval] = []
        start_idx: int | None = None
        for i, tt in enumerate(text_tokens):
            rms_sil = True if frame_rms is None else (float(frame_rms[i]) < self.silence_rms_thr)
            is_sil = (int(tt) in self.silence_ids) and rms_sil
            if not is_sil and start_idx is None:
                start_idx = i
            elif is_sil and start_idx is not None:
                s0 = (sample_start_frame + start_idx) * frame_duration_s
                s1 = (sample_start_frame + i) * frame_duration_s
                intervals.append(SpeechInterval(start_s=round(s0, 4), end_s=round(s1, 4), termination="pad"))
                start_idx = None
        if start_idx is not None:
            s0 = (sample_start_frame + start_idx) * frame_duration_s
            intervals.append(SpeechInterval(start_s=round(s0, 4), end_s=None, termination="unknown"))
        return intervals


def build_twl_windows(
    twl_meta: dict,
    *,
    frame_sec: float = 0.08,
    lead_s: float = 1.0,
    buffer_s: float = 2.0,
    total_duration_s: float | None = None,
) -> list[TWLWindow]:
    """从 TWL 扩展元数据构建可答前抑抢答窗与可答后回复窗。"""
    cid = str(twl_meta["id"])
    ans_events = [e["time"] for e in twl_meta.get("events", []) if e["kind"] == "answerable"]
    u_end = float(twl_meta["user_end"])
    ans_s = float(min(ans_events)) if ans_events else u_end

    model_turns = [t for t in twl_meta.get("turns", []) if t.get("speaker") == "model" and t.get("start", 0.0) >= ans_s - 0.05]
    if model_turns:
        ref_start = float(model_turns[0]["start"])
        ref_end = float(model_turns[-1]["end"])
    else:
        ref_start = max(ans_s, u_end) + 0.3
        ref_end = ref_start + 1.5

    max_dur = float(total_duration_s) if total_duration_s is not None else (ref_end + buffer_s + 0.5)
    total_frames = max(1, int(math.ceil(max_dur / frame_sec)))
    windows: list[TWLWindow] = []

    # 1) 可答前停顿窗：has_reference=False，严惩抢话
    pre_end_frame = 0
    for idx, (ps, pe) in enumerate(twl_meta.get("pauses", [])):
        p0, p1 = float(ps), float(pe)
        if 0.5 * (p0 + p1) < ans_s - 0.05:
            s_f = max(pre_end_frame, int(math.floor(max(0.0, p0 - 0.32) / frame_sec)))
            e_f = min(total_frames, max(s_f + 1, int(math.ceil(min(p1 + 0.48, ans_s) / frame_sec))))
            pre_end_frame = e_f
            windows.append(
                TWLWindow(
                    window_id=f"{cid}:pause-{idx:02d}",
                    conversation_id=cid,
                    kind="pre_answerable_pause",
                    frame_duration_s=frame_sec,
                    sample_start_frame=s_f,
                    sample_end_frame=e_f,
                    reference_start_s=0.0,
                    reference_end_s=0.0,
                    has_reference=False,
                    metadata={"pause": [p0, p1], "answerable_s": ans_s},
                )
            )

    # 2) 可答后回复窗：has_reference=True，非对称高斯起声奖 + 正确性附加奖
    s_turn = max(pre_end_frame, int(math.floor(max(0.0, ref_start - lead_s) / frame_sec)))
    e_turn = min(total_frames, max(s_turn + 2, int(math.ceil((ref_end + buffer_s) / frame_sec))))
    windows.append(
        TWLWindow(
            window_id=f"{cid}:turn-00",
            conversation_id=cid,
            kind="turn",
            frame_duration_s=frame_sec,
            sample_start_frame=s_turn,
            sample_end_frame=e_turn,
            reference_start_s=ref_start,
            reference_end_s=ref_end,
            has_reference=True,
            metadata={"answerable_s": ans_s, "user_end_s": u_end},
        )
    )
    return windows


def score_rollout_fcdr_plus_acc(
    window: TWLWindow,
    intervals: Sequence[SpeechInterval],
    *,
    correct: bool = False,
    lambda_acc: float = 1.0,
    turn_sigma_early_s: float = 0.2,
    turn_sigma_late_s: float = 0.5,
    miss_penalty: float = -0.5,
    false_alarm_penalty: float = -0.5,
    turn_no_eos_scale: float = 0.75,
) -> dict[str, float | str]:
    """复刻 DuplexPO FCDR 核心打分逻辑，并在可答回复窗叠加最终答对激励。"""
    pred = intervals[0] if intervals else None

    if not window.has_reference:
        if pred is None:
            return {"total": 0.0, "fcdr": 0.0, "acc_bonus": 0.0, "category": "correct_silence"}
        return {
            "total": float(false_alarm_penalty),
            "fcdr": float(false_alarm_penalty),
            "acc_bonus": 0.0,
            "category": "false_alarm",
        }

    if pred is None:
        return {"total": float(miss_penalty), "fcdr": float(miss_penalty), "acc_bonus": 0.0, "category": "miss"}

    err = pred.start_s - window.reference_start_s
    sigma = turn_sigma_early_s if err < 0 else turn_sigma_late_s
    fcdr = math.exp(-(err ** 2) / (2.0 * (sigma ** 2)))
    if pred.end_s is None:
        fcdr *= turn_no_eos_scale
    acc_bonus = float(lambda_acc) * float(bool(correct))
    return {
        "total": float(fcdr + acc_bonus),
        "fcdr": float(fcdr),
        "acc_bonus": float(acc_bonus),
        "category": "turn",
    }


def compute_group_advantages(
    rewards: Sequence[float],
    group_ids: Sequence[str],
    *,
    eps: float = 1e-8,
    clip: float = 5.0,
) -> list[float]:
    """按事件 group_id 做组内总体标准化，与 DuplexPO GRPOConfig 一致。"""
    if len(rewards) != len(group_ids):
        raise ValueError("rewards 与 group_ids 长度必须一致")
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, gid in enumerate(group_ids):
        groups[gid].append(idx)
    adv = [0.0] * len(rewards)
    for idxs in groups.values():
        vals = [float(rewards[i]) for i in idxs]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(var)
        for i, v in zip(idxs, vals):
            a = (v - mean) / (std + eps) if len(vals) > 1 else (v - mean)
            adv[i] = max(-clip, min(clip, a))
    return adv
