"""命令行：GSM8K 式 jsonl → 剧本 → 双声道样本 + manifest。

  # 本地冒烟测试（无依赖）
  python -m twl.data.build --input items.jsonl --out data/sgsm8k_eval --role eval --layout question_first --tts tone

  # CosyVoice 3（阿里云百炼 DashScope API，本机可直接跑）
  DASHSCOPE_API_KEY=... python -m twl.data.build --input items.jsonl --out data/sgsm8k_eval --tts cosyvoice3 --tts-mode dashscope

  # CosyVoice 3（本地/云端 GPU 开源 Fun-CosyVoice3-0.5B）
  python -m twl.data.build --input items.jsonl --out data/sgsm8k_eval --tts cosyvoice3 --tts-mode local \
      --cosyvoice-dir pretrained_models/Fun-CosyVoice3-0.5B --user-prompt-wav prompt_u.wav --user-prompt-text "..."
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .compose import compose, write_manifest, write_sample
from .spoken_reasoning import build_eval_script, build_train_script
from .tts import CachedTTS, CosyVoice3DashScopeTTS, CosyVoice3LocalTTS, ToneTTS


def get_tts(a: argparse.Namespace):
    if a.tts == "tone":
        return ToneTTS()
    if a.tts == "cosyvoice3":
        if a.tts_mode == "dashscope":
            return CosyVoice3DashScopeTTS(
                model=a.cosyvoice_model,
                user_voice=a.user_voice,
                model_voice=a.model_voice,
            )
        if not a.cosyvoice_dir or not a.user_prompt_wav:
            raise SystemExit("cosyvoice3 local 模式需要提供 --cosyvoice-dir 与 --user-prompt-wav")
        return CosyVoice3LocalTTS(
            model_dir=a.cosyvoice_dir,
            user_prompt_wav=a.user_prompt_wav,
            user_prompt_text=a.user_prompt_text,
            model_prompt_wav=a.model_prompt_wav,
            model_prompt_text=a.model_prompt_text,
            align_with_whisper=a.align_whisper,
        )
    raise SystemExit(f"未知 TTS 后端 {a.tts!r}；可选 tone / cosyvoice3")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--role", choices=["eval", "train"], default="eval")
    ap.add_argument("--layout", choices=["question_last", "question_first"], default="question_last")
    ap.add_argument(
        "--style",
        choices=["answer_only", "filler_think", "filler_think_seq", "ct_zero_latency"],
        default="answer_only",
    )
    ap.add_argument("--tts", choices=["tone", "cosyvoice3"], default="tone")
    ap.add_argument("--tts-mode", choices=["dashscope", "local"], default="dashscope")
    ap.add_argument("--cosyvoice-model", default="cosyvoice-v3")
    ap.add_argument("--user-voice", default="longxiaochun_v3")
    ap.add_argument("--model-voice", default="longanyang_v3")
    ap.add_argument("--cosyvoice-dir", default="")
    ap.add_argument("--user-prompt-wav", default="")
    ap.add_argument("--user-prompt-text", default="")
    ap.add_argument("--model-prompt-wav", default="")
    ap.add_argument("--model-prompt-text", default="")
    ap.add_argument("--align-whisper", action="store_true")
    ap.add_argument("--tts-cache", default="", help="跨布局共享单句 TTS 与词时间戳缓存目录")
    ap.add_argument("--sentence-gap", type=float, default=0.25, help="同一讲话内相邻句间停顿时长 (秒)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    tts = get_tts(a)
    if a.tts_cache:
        tts = CachedTTS(tts, a.tts_cache)
    out = Path(a.out)
    entries, scripts = [], []
    with open(a.input, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if a.limit and i >= a.limit:
                break
            item = json.loads(line)
            sid = item.get("id", f"{a.layout}_{i:06d}")
            s = (build_eval_script(item, a.layout, sid, sentence_gap=a.sentence_gap) if a.role == "eval"
                 else build_train_script(item, a.layout, sid, style=a.style, sentence_gap=a.sentence_gap))
            scripts.append(s.to_dict())
            entries.append(write_sample(compose(s, tts), out))
    write_manifest(entries, out / "manifest.jsonl")
    with open(out / "scripts.jsonl", "w", encoding="utf-8") as f:
        for s in scripts:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"wrote {len(entries)} samples to {out}")


if __name__ == "__main__":
    main()
