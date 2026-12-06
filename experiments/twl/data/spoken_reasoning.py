"""Spoken GSM8K 式剧本生成（RUBATO / RetroThinker 同口径的推理评测与训练数据）。

两种布局：
- question_last（原题顺序）：条件在前、问句在后，模型直到最后才知道问什么；
- question_first：问句提前，条件陆续到达——给「边听边想」留出可利用的听窗。

可答点（answerable）默认取「最后一句含数字的条件句或问句」的结束时刻，可由数据中的
`answerable_sentence`（原题句序号）覆盖；正式数据应由 LLM 标注 + 人工抽检（待接 API）。
"""
from __future__ import annotations

import json
import re
from typing import Callable, Literal

from ..script import DialogueScript, EventSpec, ThinkSpan, Turn
from .tts import split_words

Layout = Literal["question_last", "question_first"]
_SENT = re.compile(r"[^.?!。？！]+[.?!。？！]?")
_NUM = re.compile(r"\d")


def split_sentences(text: str) -> list[str]:
    out = []
    for m in _SENT.finditer(text):
        s = m.group(0).strip()
        # 合并被小数点切开的数字，如 "1.5"
        if out and re.search(r"\d\.$", out[-1]) and re.match(r"\d", s):
            out[-1] = out[-1] + s
        elif s:
            out.append(s)
    return out


def question_index(sents: list[str]) -> int:
    for i in range(len(sents) - 1, -1, -1):
        if sents[i].rstrip().endswith(("?", "？")):
            return i
    return len(sents) - 1


def parse_gsm8k(item: dict) -> tuple[str, str, str]:
    """返回 (题面, 推理过程, 最终答案)。兼容 {'question','answer'} 的 GSM8K 原始格式。"""
    ans = item["answer"]
    cot, _, final = ans.partition("####")
    cot = re.sub(r"<<[^>]*>>", "", cot).strip()
    final = final.strip().replace(",", "")
    return item["question"].strip(), cot, final


def _user_turns(sents: list[str], sentence_gap: float) -> list[Turn]:
    return [Turn("user", s, gap=(0.0 if i == 0 else sentence_gap)) for i, s in enumerate(sents)]


def _answerable_turn(
    order: list[int],
    sents: list[str],
    q_idx: int,
    override: int | None,
    required_sentences: list[int] | None = None,
) -> int:
    if override is not None and override in order:
        return order.index(override)
    if required_sentences:
        req = {int(i) for i in required_sentences if 0 <= int(i) < len(sents)} | {q_idx}
        hit = [k for k, i in enumerate(order) if i in req]
        if hit:
            return max(hit)
    candidates = [k for k, i in enumerate(order) if _NUM.search(sents[i]) or i == q_idx]
    return max(candidates) if candidates else len(order) - 1


def build_eval_script(item: dict, layout: Layout = "question_last", sid: str | None = None,
                      sentence_gap: float = 0.25) -> DialogueScript:
    question, cot, final = parse_gsm8k(item)
    sents = split_sentences(question)
    q = question_index(sents)
    order = list(range(len(sents)))
    if layout == "question_first" and q != 0:
        order = [q] + [i for i in order if i != q]
    turns = _user_turns([sents[i] for i in order], sentence_gap)
    ans_turn = _answerable_turn(
        order, sents, q, item.get("answerable_sentence"), item.get("required_sentences")
    )
    return DialogueScript(
        id=sid or item.get("id", "sample"),
        turns=turns,
        events=[EventSpec("answerable", turn=ans_turn)],
        meta={"task": "spoken_gsm8k", "layout": layout, "gold": final, "question": question,
              "cot": cot, "order": order, "n_steps": item.get("n_steps"), "role": "eval"},
    )


def build_train_script(
    item: dict,
    layout: Layout = "question_last",
    sid: str | None = None,
    style: Literal["answer_only", "filler_think", "filler_think_seq", "ct_zero_latency"] = "answer_only",
    filler: str = "Let me work that out.",
    think_rate: float = 12.5,
    response_gap: float = 0.3,
    sentence_gap: float = 0.25,
) -> DialogueScript:
    """构造多风格训练剧本（均保持模型文本流与音频对齐口径一致）：
    - answer_only：用户说完直接报答案；
    - filler_think：原 RUBATO 并行版（CoT 从 user_end 起与占位话并行，保留兼容老测试）；
    - filler_think_seq：无碰撞顺序 RUBATO 版（占位话 → 静音低速文本 CoT → 答案，杜绝 Interleaver 覆盖丢词）；
    - ct_zero_latency：听时起手 / 零延迟截断变体（若可答后仍有用户尾句则先放听窗思考，否则短收口并在 <1s 内直接开口）。
    """
    s = build_eval_script(item, layout, sid, sentence_gap=sentence_gap)
    s.meta["role"] = "train"
    s.meta["style"] = style
    last_user = len(s.turns) - 1
    answer = f"The answer is {s.meta['gold']}."
    if style == "answer_only":
        s.turns.append(Turn("model", answer, anchor=last_user, gap=response_gap))
        return s

    if style == "filler_think":
        n_think = len(split_words(s.meta["cot"]))
        think_dur = max(n_think / think_rate, 0.5)
        s.turns.append(Turn("model", filler, kind="filler", anchor=last_user, gap=response_gap))
        s.think.append(ThinkSpan(s.meta["cot"], anchor=last_user, anchor_point="end", offset=0.0, duration=think_dur))
        s.turns.append(Turn("model", answer, anchor=last_user, gap=think_dur + 0.2))
        return s

    if style == "filler_think_seq":
        cot_words = split_words(s.meta["cot"])
        eff_rate = min(float(think_rate), 5.5)
        think_dur = max(len(cot_words) / max(eff_rate, 0.5), 0.4)
        s.turns.append(Turn("model", filler, kind="filler", anchor=last_user, gap=response_gap))
        filler_idx = len(s.turns) - 1
        s.think.append(ThinkSpan(s.meta["cot"], anchor=filler_idx, anchor_point="end", offset=0.08, duration=think_dur))
        s.turns.append(Turn("model", answer, anchor=filler_idx, anchor_point="end", gap=0.08 + think_dur + 0.2))
        return s

    if style == "ct_zero_latency":
        ans_turn = next((e.turn for e in s.events if e.kind == "answerable"), last_user)
        cot_words = split_words(s.meta["cot"])
        short_cot = " ".join(cot_words[-6:]) if cot_words else f"= {s.meta['gold']}"
        short_words = split_words(short_cot)
        short_dur = max(len(short_words) / 5.5, 0.32)
        if ans_turn < last_user:
            win_dur = min(short_dur, 1.0)
            s.think.append(ThinkSpan(short_cot, anchor=ans_turn, anchor_point="end", offset=0.08, duration=win_dur))
            s.turns.append(Turn("model", answer, anchor=last_user, gap=response_gap))
        else:
            tail_dur = min(short_dur, 0.56)
            s.think.append(ThinkSpan(short_cot, anchor=last_user, anchor_point="end", offset=0.04, duration=tail_dur))
            s.turns.append(Turn("model", answer, anchor=last_user, gap=0.04 + tail_dur + 0.12))
        return s

    raise ValueError(f"未知训练布局风格: {style}")


REQUIRED_SENTS_PROMPT = """Given a spoken math word problem split into indexed sentences and its reference solution,
identify the minimal subset of sentence indices strictly required to know what is asked AND compute the exact answer
(include premises with word numbers like 'half'/'twice', exclude irrelevant background/distractor sentences).

Sentences:
{numbered_sentences}

Reference solution:
{cot} (Final answer: {gold})

Reply with JSON only: {{"required_sentences": [int, ...]}}"""


def annotate_required_sentences(item: dict, chat: Callable[[list[dict]], str]) -> list[int]:
    """调用文本 LLM 标注最小充分句集合 `required_sentences`，使任意语序下均可精确推算最早可答轮。"""
    question, cot, final = parse_gsm8k(item)
    sents = split_sentences(question)
    q_idx = question_index(sents)
    numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(sents))
    raw = chat([{"role": "user", "content": REQUIRED_SENTS_PROMPT.format(
        numbered_sentences=numbered, cot=cot, gold=final,
    )}])
    data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    req = sorted({int(i) for i in data["required_sentences"] if 0 <= int(i) < len(sents)} | {q_idx})
    return req


INJECTION_PROMPT = """You are building a test set for spoken dialogue models that must revise their reasoning
when the user adds or corrects information mid-utterance.

Original problem: {question}
Original answer: {gold}

Write ONE short spoken sentence the user could append that {instruction}
Then solve the modified problem. Reply with JSON only:
{{"inject_sentence": "...", "new_answer": "<number>", "changed": true}}
"""

INJECTION_KINDS = {
    "inject_contra": "corrects one numeric fact stated earlier (e.g. 'Oh wait, it was 7 apples, not 5.') so the answer changes.",
    "inject_new": "adds one new numeric condition that changes the answer (e.g. 'Also, she gave away 3 of them.').",
}


def make_injection_variant(item: dict, kind: str, chat: Callable[[list[dict]], str],
                           layout: Layout = "question_last", sid: str | None = None) -> DialogueScript:
    """用 LLM 生成中途注入变体（Phase 3 配对集）。chat 为 OpenAI 兼容的对话函数，见 eval/judge.py。"""
    s = build_eval_script(item, layout, sid)
    prompt = INJECTION_PROMPT.format(question=s.meta["question"], gold=s.meta["gold"],
                                     instruction=INJECTION_KINDS[kind])
    raw = chat([{"role": "user", "content": prompt}])
    data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    s.turns.append(Turn("user", data["inject_sentence"], gap=0.6))
    k = len(s.turns) - 1
    s.events.append(EventSpec(kind, turn=k, payload={"new_answer": str(data["new_answer"])}))
    s.events = [e for e in s.events if e.kind != "answerable"] + [EventSpec("answerable", turn=k)]
    s.meta.update({"gold_before_injection": s.meta["gold"], "gold": str(data["new_answer"]), "injection": kind})
    s.id = (sid or s.id) + f"__{kind}"
    return s
