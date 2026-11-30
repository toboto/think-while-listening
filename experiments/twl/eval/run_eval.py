"""命令行：对模型输出音频跑时机指标（+ 可选答案判定）。

输入 manifest 为合成时的 manifest.jsonl；模型输出放在 --outputs 目录下同名 wav：
- 若是双声道（如重放出来的完整对话），取左声道（模型）；
- 若是单声道（如 moshi.offline / FDB 推理产出的模型输出），直接用。

  python -m twl.eval.run_eval --data data/sgsm8k_eval --outputs runs/personaplex_base/wav \
      [--transcripts runs/.../asr.jsonl] --out runs/personaplex_base/metrics.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .. import MODEL_CH
from ..audio import read_wav, to_mono
from .answer import numeric_match
from .timing import aggregate, sample_metrics
from .vad import energy_vad


def load_meta(data_dir: Path) -> list[dict]:
    metas = []
    with open(data_dir / "manifest.jsonl", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            with open((data_dir / e["path"]).with_suffix(".json"), encoding="utf-8") as g:
                metas.append(json.load(g)["twl"])
    return metas


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="合成数据目录（含 manifest.jsonl）")
    ap.add_argument("--outputs", required=True, help="模型输出 wav 目录（文件名 = 样本 id.wav）")
    ap.add_argument("--transcripts", help="jsonl: {id, text}，用于数值答案判定")
    ap.add_argument("--backchannel-max", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    trans = {}
    if a.transcripts:
        with open(a.transcripts, encoding="utf-8") as f:
            trans = {d["id"]: d["text"] for d in map(json.loads, f)}
    rows = []
    for meta in load_meta(Path(a.data)):
        wav = Path(a.outputs) / f"{meta['id']}.wav"
        if not wav.exists():
            continue
        audio, sr = read_wav(wav)
        x = to_mono(audio, MODEL_CH if audio.shape[1] == 2 else None)
        correct = None
        if meta["id"] in trans and "gold" in meta.get("meta", {}):
            correct = numeric_match(trans[meta["id"]], meta["meta"]["gold"])
        rows.append(sample_metrics(energy_vad(x, sr), meta, a.backchannel_max, correct=correct))
    result = {"aggregate": aggregate(rows), "samples": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result["aggregate"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
