"""剧本 → 双声道音频 + moshi-finetune 兼容的对齐 json + 扩展元数据。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import DEFAULT_SR, MAIN_SPEAKER, MODEL_CH, USER_CH
from ..audio import resample, write_wav
from ..script import DialogueScript, Word
from .tts import TTS, estimate_word_times, split_words


@dataclass
class PlacedTurn:
    idx: int
    speaker: str
    kind: str
    text: str
    start: float
    end: float
    words: list[Word]          # 绝对时间
    pauses: list[tuple[float, float]] = field(default_factory=list)  # 绝对时间的轮内停顿


@dataclass
class Composed:
    audio: np.ndarray          # [samples, 2]
    sr: int
    alignments: list           # moshi-finetune 格式，只含模型（SPEAKER_MAIN）的发声词与思考词
    twl: dict                  # 扩展元数据

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sr


def _insert_pauses(audio: np.ndarray, sr: int, words: list[Word], pauses: dict[int, float]):
    """在第 k 个词之后插入静音，返回新音频、平移后的词、轮内停顿区间（相对时间）。"""
    if not pauses:
        return audio, words, []
    out, new_words, spans = [], [], []
    shift, cursor = 0.0, 0
    for i, w in enumerate(words):
        new_words.append(Word(w.text, w.start + shift, w.end + shift))
        if i in pauses:
            cut = int(round(w.end * sr))
            out.append(audio[cursor:cut])
            cursor = cut
            n = int(round(pauses[i] * sr))
            out.append(np.zeros(n, dtype=np.float32))
            spans.append((w.end + shift, w.end + shift + n / sr))
            shift += n / sr
    out.append(audio[cursor:])
    return np.concatenate(out), new_words, spans


def has_alignment_overlap(alignments: list, eps: float = 1e-6) -> bool:
    """检测同一说话人（或模型流）对齐区间是否存在时间重叠；用于训练前质检防 Interleaver 覆盖丢词。"""
    ordered = sorted(alignments, key=lambda r: (r[1][0], r[1][1]))
    for a, b in zip(ordered, ordered[1:]):
        if a[1][1] > b[1][0] + eps:
            return True
    return False


def compose(script: DialogueScript, tts: TTS, sr: int = DEFAULT_SR,
            lead: float = 0.5, tail: float = 1.0,
            prefix_audio: np.ndarray | None = None,
            prefix_alignments: list | None = None) -> Composed:
    placed: list[PlacedTurn] = []
    clips: list[np.ndarray] = []
    approx = False
    for i, turn in enumerate(script.turns):
        r = tts.synthesize(turn.text, turn.speaker)
        audio = resample(r.audio, r.sr, sr)
        dur = len(audio) / sr
        words = r.words
        if words is None:  # 时间戳以秒计，与采样率无关
            words, approx = estimate_word_times(turn.text, dur), True
        audio, words, pause_spans = _insert_pauses(audio, sr, words, turn.pauses_after_word)
        dur = len(audio) / sr

        if i == 0 and turn.anchor is None:
            start = lead
        else:
            a = placed[turn.anchor if turn.anchor is not None else i - 1]
            base = a.start if turn.anchor_point == "start" else a.end
            start = max(0.0, base + turn.gap)
        placed.append(PlacedTurn(
            i, turn.speaker, turn.kind, turn.text, start, start + dur,
            [Word(w.text, start + w.start, start + w.end) for w in words],
            [(start + s, start + e) for s, e in pause_spans],
        ))
        clips.append(audio)

    total = max((p.end for p in placed), default=0.0) + tail
    for s in script.think:
        a = placed[s.anchor]
        total = max(total, (a.start if s.anchor_point == "start" else a.end) + s.offset + s.duration + tail)
    n_total = int(np.ceil(total * sr))
    stereo = np.zeros((n_total, 2), dtype=np.float32)
    for p, clip in zip(placed, clips):
        ch = MODEL_CH if p.speaker == "model" else USER_CH
        i0 = int(round(p.start * sr))
        stereo[i0:i0 + len(clip), ch] += clip[: max(0, n_total - i0)]
    np.clip(stereo, -1.0, 1.0, out=stereo)

    prefix_sec = 0.0
    if prefix_audio is not None and len(prefix_audio) > 0:
        pa = np.asarray(prefix_audio, dtype=np.float32)
        if pa.ndim != 2 or pa.shape[1] != 2:
            raise ValueError(f"prefix_audio 应为 [N, 2] 双声道数组，实际 {pa.shape}")
        prefix_sec = len(pa) / sr
        stereo = np.concatenate([np.clip(pa, -1.0, 1.0), stereo], axis=0)

    def _shift_rows(rows: list) -> list:
        if prefix_sec <= 0.0:
            return rows
        return [[w, [round(t0 + prefix_sec, 3), round(t1 + prefix_sec, 3)], spk] for w, (t0, t1), spk in rows]

    alignments, user_alignments, think_alignments = [], [], []
    for p in placed:
        rows = [[w.text, [round(w.start, 3), round(w.end, 3)], MAIN_SPEAKER] for w in p.words]
        (alignments if p.speaker == "model" else user_alignments).extend(rows)
    for s in script.think:
        a = placed[s.anchor]
        t0 = (a.start if s.anchor_point == "start" else a.end) + s.offset
        ws = split_words(s.text)
        step = s.duration / max(len(ws), 1)
        think_alignments.extend(
            [w, [round(t0 + k * step, 3), round(t0 + (k + 1) * step, 3)], MAIN_SPEAKER] for k, w in enumerate(ws))
    user_alignments = _shift_rows(user_alignments)
    think_alignments = _shift_rows(think_alignments)
    pre_al = list(prefix_alignments) if prefix_alignments else []
    alignments = sorted(pre_al + _shift_rows(alignments) + think_alignments, key=lambda r: r[1][0])

    events = []
    for e in script.events:
        p = placed[e.turn]
        t = p.end if e.word < 0 or e.word >= len(p.words) else p.words[e.word].end
        events.append({"kind": e.kind, "time": round(t + prefix_sec, 3), "turn": e.turn, "word": e.word, "payload": e.payload})

    user_speech = [p for p in placed if p.speaker == "user" and p.kind == "speech"]
    # 用户轮之间的间隙（下一句开始前）也算停顿，模型此时开口即为抢话
    pauses = [[round(s0 + prefix_sec, 3), round(s1 + prefix_sec, 3)] for p in placed for s0, s1 in p.pauses]
    for a, b in zip(user_speech, user_speech[1:]):
        if b.start - a.end > 0.05:
            pauses.append([round(a.end + prefix_sec, 3), round(b.start + prefix_sec, 3)])
    twl = {
        "id": script.id,
        "sr": sr,
        "channels": {"model": MODEL_CH, "user": USER_CH},
        "loss_mask_start_sec": round(prefix_sec, 4),
        "turns": [{"idx": p.idx, "speaker": p.speaker, "kind": p.kind, "text": p.text,
                   "start": round(p.start + prefix_sec, 3), "end": round(p.end + prefix_sec, 3)} for p in placed],
        "user_start": round(user_speech[0].start + prefix_sec, 3) if user_speech else None,
        "user_end": round(user_speech[-1].end + prefix_sec, 3) if user_speech else None,
        "events": events,
        "pauses": sorted(pauses),
        "user_alignments": user_alignments,
        "think_alignments": think_alignments,
        "words_approx": approx,
        "meta": script.meta,
        "script": script.to_dict(),
    }
    return Composed(stereo, sr, alignments, twl)


def write_sample(c: Composed, out_dir: str | Path, rel_dir: str = "data_stereo") -> dict:
    """写 <out_dir>/<rel_dir>/<id>.wav 与 .json，返回 manifest 行。"""
    out_dir = Path(out_dir)
    wav = out_dir / rel_dir / f"{c.twl['id']}.wav"
    write_wav(wav, c.audio, c.sr)
    with open(wav.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump({"alignments": c.alignments, "twl": c.twl}, f, ensure_ascii=False)
    return {"path": f"{rel_dir}/{wav.name}", "duration": round(c.duration, 4)}


def write_manifest(entries: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
