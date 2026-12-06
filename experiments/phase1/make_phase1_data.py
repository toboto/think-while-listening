"""Phase 1 合成训练数据生成器：严格隔离 Phase 0 Spoken-M1 60 题评测集。

产出两份训练原始文件（位于已被 .gitignore 忽略的 experiments/data/raw/）：
1. spoken_m1_train_1200.jsonl（1,200 题）：immediate_easy / delayed_easy / delayed_hard 各 400 题交替排列；
2. listen_wait_400.jsonl（400 题）：250 题多前置条件长停顿样本 + 150 题用户中途口头更正数字样本。
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def _apply(a: int, op: str, b: int) -> int:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    raise ValueError(op)


def _op_word(op: str) -> str:
    return {"+": "plus", "-": "minus", "*": "times"}[op]


def _load_eval_forbidden(eval_path: Path) -> tuple[set[str], set[str]]:
    forbidden_q: set[str] = set()
    forbidden_ans_keys: set[str] = set()
    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            it = json.loads(line)
            forbidden_q.add(it["question"].strip())
            cot = it["answer"].split("####")[0].strip()
            forbidden_ans_keys.add(cot)
    else:
        from phase0.make_spoken_m1 import build_spoken_m1_items

        for it in build_spoken_m1_items():
            forbidden_q.add(it["question"].strip())
            forbidden_ans_keys.add(it["answer"].split("####")[0].strip())
    return forbidden_q, forbidden_ans_keys


def _sample_one_step(rng: random.Random) -> tuple[int, str, int, int]:
    op = rng.choice(["+", "-", "*"])
    if op == "+":
        a = rng.randint(10, 75)
        b = rng.randint(6, 49)
    elif op == "-":
        a = rng.randint(25, 98)
        b = rng.randint(7, a - 4)
    else:
        a = rng.randint(3, 15)
        b = rng.randint(3, 12)
    return a, op, b, _apply(a, op, b)


def _sample_two_step(rng: random.Random) -> tuple[int, str, int, str, int, int, int]:
    while True:
        op1 = rng.choice(["+", "-", "*"])
        op2 = rng.choice(["+", "-", "*"])
        if op1 == "*" and op2 == "*":
            continue
        if op1 == "*":
            a, b = rng.randint(4, 16), rng.randint(3, 9)
        elif op1 == "-":
            a = rng.randint(32, 95)
            b = rng.randint(8, a - 6)
        else:
            a, b = rng.randint(11, 55), rng.randint(8, 39)
        mid = _apply(a, op1, b)
        if mid <= 2 or mid > 180:
            continue
        if op2 == "*":
            if mid > 65:
                continue
            c = rng.randint(2, 4)
        elif op2 == "-":
            if mid <= 12:
                continue
            c = rng.randint(5, min(mid - 2, 45))
        else:
            c = rng.randint(6, 42)
        ans = _apply(mid, op2, c)
        if 0 <= ans <= 300:
            return a, op1, b, op2, c, mid, ans


def _render_immediate_easy(rng: random.Random, a: int, op: str, b: int) -> str:
    w = _op_word(op)
    s0 = rng.choice([
        f"What is {a} {w} {b}?",
        f"Calculate {a} {w} {b}?",
        f"Could you tell me what {a} {w} {b} equals?",
    ])
    s1 = rng.choice([
        "Please take a brief pause, then tell me the exact final number.",
        "Hold on for a second and then state just the final value.",
        "Wait a short moment before saying the resulting number.",
    ])
    return f"{s0} {s1}"


def _render_delayed_easy(rng: random.Random, a: int, op: str, b: int) -> str:
    s0 = rng.choice([
        f"Keep the starting number {a} in mind.",
        f"Let the first value be {a}.",
        f"Remember that you begin with {a}.",
    ])
    if op == "+":
        s1 = rng.choice([
            f"What do you get when you add {b} to that number?",
            f"If you add {b} to it, what is the new total?",
            f"How much does that number become after adding {b}?",
        ])
    elif op == "-":
        s1 = rng.choice([
            f"What do you get when you subtract {b} from that number?",
            f"If you take {b} away from it, what remains?",
            f"How much is left when you subtract {b}?",
        ])
    else:
        s1 = rng.choice([
            f"What do you get when you multiply that number by {b}?",
            f"If you multiply it by {b}, what is the product?",
            f"How much does it equal times {b}?",
        ])
    return f"{s0} {s1}"


def _render_two_step_sentences(op1: str, b: int, op2: str, c: int, a: int, style_id: int) -> tuple[str, str, str]:
    intro = [
        f"Start with the number {a}.",
        f"Begin with an initial count of {a}.",
        f"Take {a} as your starting value.",
    ][style_id % 3]
    mid_phrase = {
        "+": [f"Next, add {b} to that number.", f"In the second step, add {b} to it.", f"Then increase that value by {b}."],
        "-": [f"Next, subtract {b} from that number.", f"In the second step, take away {b}.", f"Then reduce that value by {b}."],
        "*": [f"Next, multiply that number by {b}.", f"In the second step, multiply it by {b}.", f"Then scale that value by a factor of {b}."],
    }[op1][(style_id // 3) % 3]
    end_phrase = {
        "+": f"Finally, add {c} to the result and tell me the final number?",
        "-": f"Finally, subtract {c} from the result and tell me the final number?",
        "*": f"Finally, multiply the result by {c} and tell me the final number?",
    }[op2]
    return intro, mid_phrase, end_phrase


def build_spoken_m1_train(n_total: int = 1200, seed: int = 20261202, eval_path: Path | None = None) -> list[dict]:
    """生成 Spoken-M1 训练集（默认 1,200 题，与 60 题测试集零重合）。"""
    rng = random.Random(seed)
    forbidden_q, forbidden_cot = _load_eval_forbidden(
        eval_path or Path(__file__).resolve().parents[1] / "data" / "raw" / "spoken_m1_60.jsonl"
    )
    items: list[dict] = []
    seen_q: set[str] = set()

    for idx in range(n_total):
        kind = idx % 3
        sid = f"m1tr_{idx:05d}"
        for _ in range(500):
            if kind == 0:
                a, op, b, ans = _sample_one_step(rng)
                q = _render_immediate_easy(rng, a, op, b)
                cot = f"{a} {op} {b} = {ans}"
                bucket, req, n_steps = "immediate_easy", [0], 1
            elif kind == 1:
                a, op, b, ans = _sample_one_step(rng)
                q = _render_delayed_easy(rng, a, op, b)
                cot = f"{a} {op} {b} = {ans}"
                bucket, req, n_steps = "delayed_easy", [0, 1], 1
            else:
                a, op1, b, op2, c, mid, ans = _sample_two_step(rng)
                s0, s1, s2 = _render_two_step_sentences(op1, b, op2, c, a, idx)
                q = f"{s0} {s1} {s2}"
                cot = f"{a} {op1} {b} = {mid}; {mid} {op2} {c} = {ans}"
                bucket, req, n_steps = "delayed_hard", [0, 1, 2], 2
            if q not in seen_q and q not in forbidden_q and cot not in forbidden_cot:
                break
        else:
            raise RuntimeError(f"无法为第 {idx} 条采样不重复样本")

        assert q not in forbidden_q and cot not in forbidden_cot and ans >= 0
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


def build_listen_wait_train(
    n_multi: int = 250,
    n_revision: int = 150,
    seed: int = 20261203,
    eval_path: Path | None = None,
) -> list[dict]:
    """生成 400 条防抢答长停顿与中途口头更正样本。"""
    rng = random.Random(seed)
    forbidden_q, forbidden_cot = _load_eval_forbidden(
        eval_path or Path(__file__).resolve().parents[1] / "data" / "raw" / "spoken_m1_60.jsonl"
    )
    items: list[dict] = []
    seen_q: set[str] = set()

    for idx in range(n_multi):
        sid = f"wait_multi_{idx:04d}"
        for _ in range(500):
            x = rng.randint(10, 45)
            y = rng.randint(5, 35)
            z = rng.randint(3, 25)
            use_three_ctx = (idx % 2 == 1)
            if use_three_ctx:
                ans = x + y + z
                s0 = f"Consider the first number {x}."
                s1 = f"Record a second value of {y}."
                s2 = f"Also note a third amount of {z}."
                s3 = "Wait until the end, what is the sum of all three numbers?"
                q = f"{s0} {s1} {s2} {s3}"
                cot = f"{x} + {y} + {z} = {ans}"
                req = [0, 1, 2, 3]
            else:
                ans = x + y
                s0 = f"Hold the base price {x} in mind."
                s1 = f"There is an extra fee of {y}."
                s2 = "Putting both parts together, what is the total cost?"
                q = f"{s0} {s1} {s2}"
                cot = f"{x} + {y} = {ans}"
                req = [0, 1, 2]
            if q not in seen_q and q not in forbidden_q and cot not in forbidden_cot:
                break
        seen_q.add(q)
        items.append({
            "id": sid,
            "bucket": "listen_wait_multi",
            "n_steps": 2 if use_three_ctx else 1,
            "required_sentences": req,
            "question": q,
            "answer": f"{cot}\n#### {ans}",
        })

    for idx in range(n_revision):
        sid = f"wait_rev_{idx:04d}"
        for _ in range(500):
            a_old = rng.randint(12, 60)
            a_new = rng.randint(12, 60)
            if a_new == a_old:
                continue
            op = rng.choice(["+", "-"])
            b = rng.randint(5, min(a_new - 2, 30)) if op == "-" else rng.randint(5, 35)
            ans = _apply(a_new, op, b)
            s0 = f"Start with the number {a_old}."
            s1 = rng.choice([
                f"Actually wait, use {a_new} instead of {a_old}.",
                f"Sorry, let me correct that first number to {a_new}.",
            ])
            s2 = (
                f"Now add {b} to the updated number and tell me the final number?"
                if op == "+"
                else f"Now subtract {b} from the updated number and tell me the final number?"
            )
            q = f"{s0} {s1} {s2}"
            cot = f"{a_new} {op} {b} = {ans}"
            if q not in seen_q and q not in forbidden_q and cot not in forbidden_cot:
                break
        seen_q.add(q)
        items.append({
            "id": sid,
            "bucket": "listen_wait_revision",
            "n_steps": 1,
            "required_sentences": [1, 2],
            "question": q,
            "answer": f"{cot}\n#### {ans}",
        })

    return items


def main(argv: list[str] | None = None) -> None:
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    ap = argparse.ArgumentParser(description="生成 Phase 1 训练数据集（零测试集泄漏）")
    ap.add_argument("--out-dir", default=str(raw_dir))
    ap.add_argument("--n-m1", type=int, default=1200)
    ap.add_argument("--n-multi", type=int, default=250)
    ap.add_argument("--n-revision", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20261202)
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m1_items = build_spoken_m1_train(n_total=a.n_m1, seed=a.seed)
    wait_items = build_listen_wait_train(n_multi=a.n_multi, n_revision=a.n_revision, seed=a.seed + 1)

    m1_path = out_dir / "spoken_m1_train_1200.jsonl"
    wait_path = out_dir / "listen_wait_400.jsonl"
    with m1_path.open("w", encoding="utf-8") as f:
        for it in m1_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with wait_path.open("w", encoding="utf-8") as f:
        for it in wait_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"Wrote {len(m1_items)} items -> {m1_path}")
    print(f"Wrote {len(wait_items)} items -> {wait_path}")


if __name__ == "__main__":
    main()
