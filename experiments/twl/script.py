"""对话剧本的数据结构。

剧本只描述「谁说什么、相对谁的什么时刻开始」，绝对时间在合成（compose）时
由 TTS 实际时长决定。事件（可答点、注入点、停顿等）锚定在某一轮的某个词上，
合成后换算成绝对秒数。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

Speaker = Literal["user", "model"]
TurnKind = Literal["speech", "filler", "backchannel"]
EventKind = Literal[
    "answerable",      # 信息首次足以确定答案（可答点 / 最早可行动点）
    "intent",          # 意图揭示点（LateIntent 式）
    "inject_new",      # 中途注入新信息
    "inject_contra",   # 中途注入反向 / 更正信息
    "custom",
]


@dataclass
class Word:
    text: str
    start: float  # 相对本轮起点的秒数（合成前）或绝对秒数（合成后）
    end: float


@dataclass
class Turn:
    speaker: Speaker
    text: str
    kind: TurnKind = "speech"
    # 开始时刻 = 锚点轮的 (start|end) + gap；gap < 0 表示重叠。anchor=None 表示接在上一轮之后。
    anchor: int | None = None
    anchor_point: Literal["start", "end"] = "end"
    gap: float = 0.4
    # 该轮内部的停顿（词序号之后插入的静音秒数），用于构造 pause 子集
    pauses_after_word: dict[int, float] = field(default_factory=dict)


@dataclass
class EventSpec:
    kind: EventKind
    turn: int            # 锚定在哪一轮
    word: int = -1       # 该轮第几个词的结束时刻；-1 = 该轮结束
    payload: dict = field(default_factory=dict)


@dataclass
class ThinkSpan:
    """只写进模型文本流、不发声的思考文本（Phase 1 显式基线用）。

    起点 = 锚点轮的 (start|end) + offset；词在 [start, start+duration] 内均匀铺开。
    """
    text: str
    anchor: int
    anchor_point: Literal["start", "end"] = "start"
    offset: float = 0.0
    duration: float = 2.0


@dataclass
class DialogueScript:
    id: str
    turns: list[Turn]
    events: list[EventSpec] = field(default_factory=list)
    think: list[ThinkSpan] = field(default_factory=list)
    meta: dict = field(default_factory=dict)  # 如 gold 答案、来源、布局

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "DialogueScript":
        return DialogueScript(
            id=d["id"],
            turns=[Turn(**{**t, "pauses_after_word": {int(k): v for k, v in t.get("pauses_after_word", {}).items()}})
                   for t in d["turns"]],
            events=[EventSpec(**e) for e in d.get("events", [])],
            think=[ThinkSpan(**s) for s in d.get("think", [])],
            meta=d.get("meta", {}),
        )
