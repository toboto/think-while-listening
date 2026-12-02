"""TTS 后端接口。

支持三种后端：
1. `ToneTTS`：无依赖正弦波假后端，用于本地单测与时间轴冒烟；
2. `CosyVoice3DashScopeTTS`：阿里云百炼 DashScope `cosyvoice-v3`（支持原生字/词级时间戳，Mac 本机无 GPU 即可合成）；
3. `CosyVoice3LocalTTS`：开源 `FunAudioLLM/CosyVoice`（如 `Fun-CosyVoice3-0.5B`），适合在 GPU 机器上零 API 费用批量合成。
"""
from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..audio import read_wav
from ..script import Word

_TOKEN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]|[^\s\u3400-\u9fff\uf900-\ufaff]+")
_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")


def split_words(text: str) -> list[str]:
    """英文按空白切词（标点粘在词上），中日韩字符逐字切。"""
    return _TOKEN.findall(text)


@dataclass
class TTSResult:
    audio: np.ndarray          # [samples] float32
    sr: int
    words: list[Word] | None   # 相对本段起点的词级时间戳；None 表示后端不提供


class TTS(Protocol):
    def synthesize(self, text: str, speaker: str) -> TTSResult: ...


class CachedTTS:
    """按 (speaker, text) 磁盘/内存缓存单句合成音频与词时间戳：
    双布局（question_last vs question_first）共享同一组原句，缓存后第二布局耗时为 0 且声学严格同分布。"""

    def __init__(self, backend: TTS, cache_dir: str | Path | None = None):
        self.backend = backend
        self.mem: dict[tuple[str, str], TTSResult] = {}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def synthesize(self, text: str, speaker: str) -> TTSResult:
        import hashlib
        import json

        key = (speaker, text)
        if key in self.mem:
            return self.mem[key]
        if self.cache_dir:
            h = hashlib.sha1(f"{speaker}\0{text}".encode("utf-8")).hexdigest()[:20]
            npz = self.cache_dir / f"{h}.npz"
            if npz.exists():
                z = np.load(npz)
                ws_raw = json.loads(str(z["words_json"]))
                words = [Word(**w) for w in ws_raw] if ws_raw is not None else None
                res = TTSResult(z["audio"].astype(np.float32), int(z["sr"]), words)
                self.mem[key] = res
                return res
        res = self.backend.synthesize(text, speaker)
        self.mem[key] = res
        if self.cache_dir:
            h = hashlib.sha1(f"{speaker}\0{text}".encode("utf-8")).hexdigest()[:20]
            ws_raw = [{"text": w.text, "start": w.start, "end": w.end} for w in res.words] if res.words is not None else None
            np.savez_compressed(
                self.cache_dir / f"{h}.npz",
                audio=res.audio.astype(np.float32),
                sr=np.int32(res.sr),
                words_json=json.dumps(ws_raw, ensure_ascii=False),
            )
        return res


class ToneTTS:
    """确定性的假 TTS：时长只取决于文本，便于测试时间轴与指标。"""

    def __init__(self, sr: int = 24000, amp: float = 0.3, word_gap: float = 0.03):
        self.sr, self.amp, self.word_gap = sr, amp, word_gap
        self.freq = {"user": 220.0, "model": 330.0}

    def word_duration(self, w: str) -> float:
        return 0.22 if _CJK.fullmatch(w) else 0.06 + 0.055 * len(w)

    def synthesize(self, text: str, speaker: str) -> TTSResult:
        words, chunks, t = [], [], 0.0
        f = self.freq.get(speaker, 275.0)
        for w in split_words(text):
            d = self.word_duration(w)
            n = int(round(d * self.sr))
            chunks.append(self.amp * np.sin(2 * np.pi * f * np.arange(n) / self.sr).astype(np.float32))
            words.append(Word(w, t, t + n / self.sr))
            t += n / self.sr
            g = int(round(self.word_gap * self.sr))
            chunks.append(np.zeros(g, dtype=np.float32))
            t += g / self.sr
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return TTSResult(audio, self.sr, words)


class CosyVoice3DashScopeTTS:
    """阿里云百炼 DashScope CosyVoice v3 适配器（本机无 GPU 即可直接跑）。

    需要安装 `pip install dashscope` 并设置环境变量 `DASHSCOPE_API_KEY`。
    开启 `word_timestamp_enabled=True` 时直接返回毫秒级字/词时间戳。
    """

    def __init__(
        self,
        model: str = "cosyvoice-v3",
        user_voice: str = "longxiaochun_v3",
        model_voice: str = "longanyang_v3",
        sr: int = 24000,
        api_key: str | None = None,
    ):
        self.model = model
        self.voices = {"user": user_voice, "model": model_voice}
        self.sr = sr
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("使用 CosyVoice3 DashScope 后端请设置环境变量 DASHSCOPE_API_KEY")

    def synthesize(self, text: str, speaker: str) -> TTSResult:
        try:
            import dashscope
            from dashscope.audio.tts_v2 import AudioFormat, ResultCallback, SpeechSynthesizer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("需要 `pip install dashscope`") from e

        dashscope.api_key = self.api_key
        fmt_map = {
            16000: AudioFormat.PCM_16000HZ_MONO_16BIT,
            22050: AudioFormat.PCM_22050HZ_MONO_16BIT,
            24000: AudioFormat.PCM_24000HZ_MONO_16BIT,
        }
        audio_fmt = fmt_map.get(self.sr, AudioFormat.PCM_24000HZ_MONO_16BIT)
        pcm_chunks: list[bytes] = []
        words: list[Word] = []

        class _CB(ResultCallback):
            def on_data(self, data: bytes) -> None:
                if data:
                    pcm_chunks.append(data)

            def on_event(self, message: str) -> None:
                import json
                try:
                    msg = json.loads(message) if isinstance(message, str) else message
                except Exception:
                    return
                ts_list = (
                    msg.get("payload", {})
                    .get("output", {})
                    .get("sentence", {})
                    .get("words", [])
                )
                for w in ts_list:
                    txt = str(w.get("text", "")).strip()
                    if txt and "begin_time" in w and "end_time" in w:
                        words.append(Word(txt, float(w["begin_time"]) / 1000.0, float(w["end_time"]) / 1000.0))

        voice = self.voices.get(speaker, self.voices["user"])
        syn = SpeechSynthesizer(
            model=self.model,
            voice=voice,
            format=audio_fmt,
            callback=_CB(),
            additional_params={"word_timestamp_enabled": True},
        )
        syn.call(text)
        raw = b"".join(pcm_chunks)
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        # 回调会逐增量推送 sentence.words，保留最后一次非空去重序列
        dedup: list[Word] = []
        for w in words:
            if dedup and abs(w.start - dedup[-1].start) < 1e-3 and w.text == dedup[-1].text:
                dedup[-1] = w
            elif not dedup or w.start >= dedup[-1].start:
                dedup.append(w)
        return TTSResult(audio, self.sr, dedup or None)


class CosyVoice3LocalTTS:
    """本地/云端 GPU 开源 Fun-CosyVoice3-0.5B 适配器（零 API 费用批量合成）。

    需要克隆 `FunAudioLLM/CosyVoice` 并下载 `Fun-CosyVoice3-0.5B` 权重；
    由于本地推理不直接吐词级时间戳，可选配 `align_with_whisper=True` 用 faster-whisper 回填时间戳。
    """

    def __init__(
        self,
        model_dir: str,
        user_prompt_wav: str,
        user_prompt_text: str,
        model_prompt_wav: str | None = None,
        model_prompt_text: str | None = None,
        align_with_whisper: bool = False,
        whisper_device: str = "cpu",
    ):
        self.model_dir = model_dir
        self.prompts = {
            "user": (user_prompt_wav, user_prompt_text),
            "model": (model_prompt_wav or user_prompt_wav, model_prompt_text or user_prompt_text),
        }
        self.align_with_whisper = align_with_whisper
        self.whisper_device = whisper_device
        self._engine = None

    def _load(self):
        if self._engine is None:
            try:
                from cosyvoice.cli.cosyvoice import AutoModel  # type: ignore
            except ImportError:
                from cosyvoice.cli.frontend import AutoModel  # type: ignore
            self._engine = AutoModel(model_dir=self.model_dir)
        return self._engine

    def synthesize(self, text: str, speaker: str) -> TTSResult:
        eng = self._load()
        prompt_wav, prompt_text = self.prompts.get(speaker, self.prompts["user"])
        pieces = []
        for out in eng.inference_zero_shot(text, prompt_text, prompt_wav, stream=False):
            t = out["tts_speech"].detach().cpu().numpy().reshape(-1).astype(np.float32)
            pieces.append(t)
        audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        sr = int(getattr(eng, "sample_rate", 24000))
        words = None
        if self.align_with_whisper and len(audio) > 0:
            from ..audio import write_wav
            from ..eval.asr import transcribe

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                write_wav(tmp_path, audio, sr)
                tr = transcribe(str(tmp_path), device=self.whisper_device, word_timestamps=True)
                if tr["words"]:
                    words = [Word(w, float(s), float(e)) for w, (s, e) in tr["words"]]
            finally:
                tmp_path.unlink(missing_ok=True)
                _ = read_wav  # keep import symmetry
        return TTSResult(audio, sr, words)


def estimate_word_times(text: str, duration: float) -> list[Word]:
    """后端不给时间戳时，按字符数比例把词铺满整段（精度有限，结果会标 words_approx）。"""
    ws = split_words(text)
    if not ws:
        return []
    lens = np.array([max(len(w), 1) for w in ws], dtype=float)
    edges = np.concatenate([[0.0], np.cumsum(lens) / lens.sum() * duration])
    return [Word(w, float(edges[i]), float(edges[i + 1])) for i, w in enumerate(ws)]
