"""ASR 包装（懒加载）。FDB 用 nvidia/parakeet-tdt-0.6b-v2 取时间对齐转写；本地无 GPU 时用 faster-whisper。"""
from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=2)
def _whisper(model_size: str, device: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("需要 `pip install faster-whisper`（或 uv sync --extra asr）") from e
    return WhisperModel(model_size, device=device, compute_type="int8" if device == "cpu" else "float16")


def transcribe(path: str, model_size: str = "small", device: str = "cpu", language: str | None = None,
               word_timestamps: bool = True) -> dict:
    segs, info = _whisper(model_size, device).transcribe(path, language=language, word_timestamps=word_timestamps)
    words, texts = [], []
    for s in segs:
        texts.append(s.text)
        for w in (s.words or []):
            words.append([w.word.strip(), [round(w.start, 3), round(w.end, 3)]])
    return {"text": " ".join(t.strip() for t in texts), "words": words, "language": info.language}
