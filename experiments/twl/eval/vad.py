"""语音活动检测。默认用无依赖的能量 VAD（对 TTS / 模型生成的干净音频足够）；
真实录音建议换 Silero（`pip install silero-vad`），接口相同：返回 [(start, end), ...] 秒。"""
from __future__ import annotations

import numpy as np


def energy_vad(x: np.ndarray, sr: int, frame: float = 0.02, abs_floor_db: float = -50.0,
               margin_db: float = 15.0, min_speech: float = 0.08, min_silence: float = 0.25
               ) -> list[tuple[float, float]]:
    n = int(round(frame * sr))
    if len(x) < n:
        return []
    m = len(x) // n
    frames = x[: m * n].reshape(m, n)
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    noise = np.percentile(db, 10)
    thr = max(abs_floor_db, noise + margin_db) if noise > abs_floor_db - margin_db else abs_floor_db
    active = db > thr

    segs, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append([start * frame, i * frame])
            start = None
    if start is not None:
        segs.append([start * frame, m * frame])

    merged: list[list[float]] = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < min_silence:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(round(s, 3), round(e, 3)) for s, e in merged if e - s >= min_speech]


def silero_vad(x: np.ndarray, sr: int, **kw) -> list[tuple[float, float]]:
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("需要 `pip install silero-vad torch`") from e
    model = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(x.astype(np.float32)), model, sampling_rate=sr,
                               return_seconds=True, **kw)
    return [(float(t["start"]), float(t["end"])) for t in ts]
