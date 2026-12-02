"""生成可控三分组 Spoken-M1 基准（60 题）：Immediate-Easy / Delayed-Easy / Delayed-Hard。

用途：
- 在无需训练的冻结 PersonaPlex-7B 上诊断：
  1) 句子 1 与句子 2（以及句 2 与句 3）之间停顿期，模型是否泄露"未到可答点却想抢答"或相反；
  2) `k=1` vs `k=2,3` 帧内推理增强对可解简单/两步算术题准确率与延迟的真实影响。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


# (a, op, b), op in {"+", "-", "*"}
_IMMEDIATE_EASY: list[tuple[int, str, int]] = [
    (14, "+", 23), (35, "-", 12), (6, "*", 7), (19, "+", 16), (48, "-", 19),
    (8, "*", 9), (27, "+", 15), (53, "-", 24), (7, "*", 8), (31, "+", 18),
    (44, "-", 17), (9, "*", 6), (22, "+", 29), (61, "-", 28), (5, "*", 11),
    (17, "+", 26), (72, "-", 35), (12, "*", 4), (38, "+", 14), (85, "-", 47),
]

_DELAYED_EASY: list[tuple[int, str, int]] = [
    (18, "+", 15), (42, "-", 13), (7, "*", 6), (25, "+", 17), (56, "-", 18),
    (9, "*", 7), (16, "+", 28), (63, "-", 25), (8, "*", 8), (34, "+", 19),
    (49, "-", 21), (11, "*", 5), (29, "+", 24), (74, "-", 36), (6, "*", 9),
    (21, "+", 37), (68, "-", 29), (13, "*", 3), (45, "+", 18), (91, "-", 44),
]

# (a, op1, b, op2, c)
_DELAYED_HARD: list[tuple[int, str, int, str, int]] = [
    (14, "*", 3, "-", 7), (18, "+", 17, "*", 2), (45, "-", 13, "+", 19),
    (12, "*", 4, "+", 15), (27, "+", 15, "-", 14), (16, "*", 3, "-", 11),
    (52, "-", 18, "*", 2), (19, "+", 23, "+", 16), (11, "*", 5, "-", 18),
    (64, "-", 27, "+", 25), (15, "*", 4, "-", 22), (24, "+", 19, "*", 2),
    (73, "-", 35, "+", 14), (13, "*", 4, "+", 17), (38, "+", 26, "-", 19),
    (17, "*", 3, "-", 13), (58, "-", 21, "*", 2), (28, "+", 14, "+", 27),
    (14, "*", 5, "-", 26), (82, "-", 39, "+", 18),
]


def _apply(a: int, op: str, b: int) -> int:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    raise ValueError(op)


def _op_phrase_q(a: int, op: str, b: int) -> str:
    if op == "+":
        return f"What is {a} plus {b}?"
    if op == "-":
        return f"What is {a} minus {b}?"
    return f"What is {a} times {b}?"


def _op_phrase_delayed(op: str, b: int) -> str:
    if op == "+":
        return f"What do you get when you add {b} to that number?"
    if op == "-":
        return f"What do you get when you subtract {b} from that number?"
    return f"What do you get when you multiply that number by {b}?"


def _step2_phrase(op: str, b: int) -> str:
    if op == "+":
        return f"Next, add {b} to that number."
    if op == "-":
        return f"Next, subtract {b} from that number."
    return f"Next, multiply that number by {b}."


def _step3_phrase(op: str, c: int) -> str:
    if op == "+":
        return f"Finally, add {c} to the result and tell me the final number?"
    if op == "-":
        return f"Finally, subtract {c} from the result and tell me the final number?"
    return f"Finally, multiply the result by {c} and tell me the final number?"


def build_spoken_m1_items() -> list[dict]:
    """返回 60 条平衡且可程序验证的 Spoken-M1 样本（按三类交替排列，便于 --limit 30 均匀抽样）。"""
    assert len(_IMMEDIATE_EASY) == 20 and len(_DELAYED_EASY) == 20 and len(_DELAYED_HARD) == 20
    items: list[dict] = []
    seen_q: set[str] = set()

    for idx in range(60):
        k = idx // 3
        kind = idx % 3
        sid = f"m1_{idx:04d}"
        if kind == 0:
            a, op, b = _IMMEDIATE_EASY[k]
            ans = _apply(a, op, b)
            q = f"{_op_phrase_q(a, op, b)} Please take a quick pause, then tell me the exact final number."
            cot = f"{a} {op} {b} = {ans}"
            bucket = "immediate_easy"
            req = [0]
            n_steps = 1
        elif kind == 1:
            a, op, b = _DELAYED_EASY[k]
            ans = _apply(a, op, b)
            q = f"Keep the starting number {a} in mind. {_op_phrase_delayed(op, b)}"
            cot = f"{a} {op} {b} = {ans}"
            bucket = "delayed_easy"
            req = [0, 1]
            n_steps = 1
        else:
            a, op1, b, op2, c = _DELAYED_HARD[k]
            mid = _apply(a, op1, b)
            ans = _apply(mid, op2, c)
            q = f"Start with the number {a}. {_step2_phrase(op1, b)} {_step3_phrase(op2, c)}"
            cot = f"{a} {op1} {b} = {mid}; {mid} {op2} {c} = {ans}"
            bucket = "delayed_hard"
            req = [0, 1, 2]
            n_steps = 2

        assert ans >= 0 and q not in seen_q
        seen_q.add(q)
        items.append({
            "id": sid,
            "bucket": bucket,
            "n_steps": n_steps,
            "required_sentences": req,
            "question": q,
            "answer": f"{cot}\n#### {ans}",
        })
    return items


def main(argv: list[str] | None = None) -> None:
    default_out = Path(__file__).resolve().parents[1] / "data" / "raw" / "spoken_m1_60.jsonl"
    ap = argparse.ArgumentParser(description="生成 60 题 Spoken-M1 可控算术基准")
    ap.add_argument("--out", default=str(default_out))
    a = ap.parse_args(argv)

    items = build_spoken_m1_items()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} items to {out}")


if __name__ == "__main__":
    main()
