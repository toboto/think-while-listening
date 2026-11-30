"""用 OpenAI 兼容 LLM（读取 experiments/.env 中的 TWL_LLM_*）批量标注 GSM8K 最小充分句集合 `required_sentences`。

支持断点续跑与并发请求：
  python -m twl.data.annotate_gsm8k \
      --input data/raw/gsm8k_p0_200.jsonl \
      --out data/raw/gsm8k_p0_200_annotated.jsonl \
      --workers 8
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from twl.data.spoken_reasoning import annotate_required_sentences, split_sentences
from twl.eval.answer import openai_compatible_chat


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    _load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    model = a.model or os.environ.get("TWL_LLM_MODEL", "qwen3.8-flash")
    chat = openai_compatible_chat(model=model)

    items = [json.loads(line) for line in Path(a.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    if a.limit:
        items = items[: a.limit]

    out_path = Path(a.out)
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done[d["id"]] = d

    todo = [it for it in items if it["id"] not in done]
    print(f"model={model} total={len(items)} cached={len(done)} todo={len(todo)}")

    def _work(it: dict) -> dict:
        sents = split_sentences(it["question"])
        req = annotate_required_sentences(it, chat)
        return {**it, "n_sentences": len(sents), "required_sentences": req}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fw:
        with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(_work, it): it["id"] for it in todo}
            for n_done, fut in enumerate(cf.as_completed(futs), 1):
                sid = futs[fut]
                try:
                    row = fut.result()
                except Exception as e:
                    print(f"[WARN] {sid} failed: {e}")
                    continue
                done[sid] = row
                fw.write(json.dumps(row, ensure_ascii=False) + "\n")
                fw.flush()
                if n_done % 25 == 0 or n_done == len(todo):
                    print(f"  progress {n_done}/{len(todo)}")

    # 按输入顺序重写一遍，保证行序确定
    ordered = [done[it["id"]] for it in items if it["id"] in done]
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered), encoding="utf-8")
    n_non_trivial = sum(len(r["required_sentences"]) < r["n_sentences"] for r in ordered)
    print(f"saved {len(ordered)} annotated items -> {out_path} (distractor/redundant sentences found in {n_non_trivial} items)")


if __name__ == "__main__":
    main()
