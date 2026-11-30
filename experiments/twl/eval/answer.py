"""答案判定：数值题直接抽取比对；开放题走 LLM judge（OpenAI 兼容接口，选型待确认）。"""
from __future__ import annotations

import json
import os
import re
import ssl
import urllib.request
from typing import Callable

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}


def extract_number(text: str, prefer_after: str = "answer is") -> float | None:
    """优先取「answer is」之后的第一个数，否则取最后一个数；ASR 常把小数字写成英文单词，兜底处理。"""
    t = text.lower()
    k = t.rfind(prefer_after)
    seg = t[k + len(prefer_after):] if k >= 0 else t
    nums = _NUM.findall(seg)
    if nums:
        return float((nums[0] if k >= 0 else nums[-1]).replace(",", ""))
    ws = [w for w in re.findall(r"[a-z]+", seg) if w in _WORDS]
    return float(_WORDS[ws[0] if k >= 0 else ws[-1]]) if ws else None


def numeric_match(pred_text: str, gold: str | float, tol: float = 1e-6) -> bool:
    p = extract_number(pred_text)
    return p is not None and abs(p - float(str(gold).replace(",", ""))) <= tol


ChatFn = Callable[[list[dict]], str]


def openai_compatible_chat(model: str, base_url: str | None = None, api_key: str | None = None,
                           temperature: float = 0.0, timeout: int = 120) -> ChatFn:
    base_url = (base_url or os.environ.get("TWL_LLM_BASE_URL", "")).rstrip("/")
    api_key = api_key or os.environ.get("TWL_LLM_API_KEY", "")
    if not base_url:
        raise RuntimeError("未配置 LLM 端点：设置 TWL_LLM_BASE_URL / TWL_LLM_API_KEY")

    try:
        import certifi
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ssl_ctx = ssl.create_default_context()

    def chat(messages: list[dict]) -> str:
        body = json.dumps({"model": model, "messages": messages, "temperature": temperature}).encode()
        req = urllib.request.Request(f"{base_url}/chat/completions", data=body, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "twl-experiments/0.1",
        })
        with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as r:
            return json.load(r)["choices"][0]["message"]["content"]

    return chat


JUDGE_PROMPT = """Question (spoken by the user): {question}
Reference answer: {gold}
Model's spoken reply (ASR transcript): {reply}

Is the model's final answer correct? Ignore filler words and self-corrections that end with the right answer.
Reply with JSON only: {{"correct": true|false, "reason": "<short>"}}"""


def llm_judge(chat: ChatFn, question: str, gold: str, reply: str) -> bool:
    raw = chat([{"role": "user", "content": JUDGE_PROMPT.format(question=question, gold=gold, reply=reply)}])
    return bool(json.loads(raw[raw.find("{"): raw.rfind("}") + 1])["correct"])
