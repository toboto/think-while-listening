"""无第三方依赖的 wav 读写与简单信号工具（16-bit PCM）。"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """返回 (audio[frames, channels] float32 ∈ [-1,1], sr)。"""
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"只支持 16-bit PCM，{path} 的 sampwidth={sw}")
    a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return a.reshape(-1, ch), sr


def write_wav(path: str | Path, audio: np.ndarray, sr: int) -> None:
    """audio: [frames] 或 [frames, channels]，float ∈ [-1,1]。"""
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        a = a[:, None]
    pcm = (np.clip(a, -1.0, 1.0) * 32767.0).round().astype("<i2")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(a.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def to_mono(audio: np.ndarray, channel: int | None = None) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    if channel is not None:
        return audio[:, channel]
    return audio.mean(axis=1)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """线性插值重采样；只用于把 TTS 输出对齐到统一采样率，不追求音质。"""
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    t_in = np.arange(len(x)) / sr_in
    t_out = np.arange(n_out) / sr_out
    return np.interp(t_out, t_in, x).astype(np.float32)
