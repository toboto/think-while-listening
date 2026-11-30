import json

import numpy as np
import pytest

from twl import MAIN_SPEAKER
from twl.audio import read_wav, write_wav
from twl.data.compose import compose, write_manifest, write_sample
from twl.data.spoken_reasoning import (build_eval_script, build_train_script, make_injection_variant,
                                       split_sentences)
from twl.data.tts import CosyVoice3DashScopeTTS, ToneTTS, split_words
from twl.eval import run_eval
from twl.eval.answer import extract_number, numeric_match
from twl.eval.timing import aggregate, sample_metrics
from twl.eval.vad import energy_vad
from twl.gate import (EpisodeTrace, fit_failure_probe, fit_initiative_vector,
                      roc_auc, sweep_two_factor_gate)
from twl.script import DialogueScript, EventSpec, Turn

ITEM = {
    "id": "g1",
    "question": "Natalia sold clips to 48 of her friends in April. She sold half as many clips in May. "
                "How many clips did Natalia sell altogether in April and May?",
    "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips.\n#### 72",
}
SR = 24000


def tone(dur, sr=SR, f=330.0, amp=0.3):
    return (amp * np.sin(2 * np.pi * f * np.arange(int(dur * sr)) / sr)).astype(np.float32)


def test_split():
    assert split_words("请问这款车衣多少钱？") == list("请问这款车衣多少钱？")
    assert split_words("How much is it?") == ["How", "much", "is", "it?"]
    assert len(split_sentences(ITEM["question"])) == 3
    assert split_sentences("It costs 1.5 dollars. Why?") == ["It costs 1.5 dollars.", "Why?"]


def test_layouts_and_answerable():
    s_last = build_eval_script(ITEM, "question_last")
    s_first = build_eval_script(ITEM, "question_first")
    assert s_last.turns[-1].text.endswith("?")
    assert s_first.turns[0].text.endswith("?")
    assert s_last.meta["gold"] == "72"
    # 问句后置时可答点在最后一句；问句前置时启发式在含数字的第 1 句，而带 required_sentences=[0,1,2] 时精确落到最后一条必要条件（"half as many"，turn 2）
    assert s_last.events[0].turn == 2
    assert s_first.events[0].turn == 1
    s_exact = build_eval_script({**ITEM, "required_sentences": [0, 1, 2]}, "question_first")
    assert s_exact.events[0].turn == 2


def test_compose_format(tmp_path):
    s = build_train_script(ITEM, "question_last", style="filler_think")
    c = compose(s, ToneTTS(sr=SR), sr=SR)
    assert c.audio.shape[1] == 2
    # 用户只在右声道、模型只在左声道
    u0, u1 = c.twl["turns"][0]["start"], c.twl["turns"][0]["end"]
    seg = c.audio[int(u0 * SR):int(u1 * SR)]
    assert np.abs(seg[:, 1]).max() > 0.1 and np.abs(seg[:, 0]).max() == 0
    # alignments 是 moshi-finetune 格式，且只含模型词（发声 + 思考）
    for w, (a, b), spk in c.alignments:
        assert spk == MAIN_SPEAKER and b >= a
    think_words = len(split_words(s.meta["cot"]))
    assert len(c.twl["think_alignments"]) == think_words
    # 思考从用户说完开始，答案在思考之后
    assert c.twl["think_alignments"][0][1][0] == pytest.approx(c.twl["user_end"], abs=1e-3)
    ans = [t for t in c.twl["turns"] if t["text"].startswith("The answer")][0]
    assert ans["start"] >= c.twl["think_alignments"][-1][1][1]
    # 句间间隙记为停顿
    assert len(c.twl["pauses"]) == 2
    entry = write_sample(c, tmp_path)
    a, sr = read_wav(tmp_path / entry["path"])
    assert sr == SR and a.shape == c.audio.shape
    meta = json.loads((tmp_path / entry["path"]).with_suffix(".json").read_text())
    assert set(meta) == {"alignments", "twl"}


def test_intra_turn_pause():
    s = DialogueScript("p", [Turn("user", "I want to buy uh a car cover", pauses_after_word={4: 1.0})],
                       events=[EventSpec("answerable", turn=0, word=7)])
    c = compose(s, ToneTTS(sr=SR), sr=SR)
    (p0, p1), = c.twl["pauses"]
    assert p1 - p0 == pytest.approx(1.0, abs=1e-3)
    assert c.twl["events"][0]["time"] == pytest.approx(c.twl["user_end"], abs=0.05)


def test_vad_and_timing():
    x = np.concatenate([np.zeros(SR), tone(0.3), np.zeros(SR), tone(2.0), np.zeros(SR // 2)])
    segs = energy_vad(x, SR)
    assert len(segs) == 2
    assert segs[0][0] == pytest.approx(1.0, abs=0.03) and segs[1][0] == pytest.approx(2.3, abs=0.03)
    meta = {"id": "x", "user_start": 0.2, "user_end": 2.0, "pauses": [[0.9, 1.5]],
            "events": [{"kind": "answerable", "time": 2.5}]}
    m = sample_metrics(segs, meta)
    assert m["latency"] == pytest.approx(0.3, abs=0.03)
    assert m["premature"] is True and m["early"] is False
    assert m["takeovers"] == 0 and m["n_backchannels"] == 1
    agg = aggregate([m, sample_metrics([(1.0, 1.6)], meta)])
    assert agg["TOR"] == 0.5 and agg["PRR"] == 1.0


def test_answer_extraction():
    assert extract_number("So she sold 24 in May, and the answer is 72 clips.") == 72
    assert extract_number("Total: 1,234") == 1234
    assert extract_number("the answer is seventy two") == 70  # 复合英文数字只取首词：已知局限
    assert numeric_match("The answer is 72.", "72")


def test_injection_variant_with_fake_llm():
    def fake_chat(msgs):
        assert "Natalia" in msgs[0]["content"]
        return 'Sure: {"inject_sentence": "Oh wait, it was 50 friends, not 48.", "new_answer": "75", "changed": true}'
    s = make_injection_variant(ITEM, "inject_contra", fake_chat)
    assert s.meta["gold"] == "75" and s.meta["gold_before_injection"] == "72"
    kinds = {e.kind: e.turn for e in s.events}
    assert kinds["inject_contra"] == kinds["answerable"] == len(s.turns) - 1


def test_end_to_end_cli(tmp_path):
    data = tmp_path / "data"
    s = build_eval_script(ITEM, "question_last", "g1")
    c = compose(s, ToneTTS(sr=SR), sr=SR)
    write_manifest([write_sample(c, data)], data / "manifest.jsonl")
    # 模拟模型输出（单声道）：用户说完 0.5 s 后开口说 2 s
    out = np.zeros(len(c.audio) + 3 * SR, dtype=np.float32)
    i0 = int((c.twl["user_end"] + 0.5) * SR)
    out[i0:i0 + 2 * SR] = tone(2.0)
    write_wav(tmp_path / "wav" / "g1.wav", out, SR)
    (tmp_path / "asr.jsonl").write_text(json.dumps({"id": "g1", "text": "The answer is 72."}) + "\n")
    run_eval.main(["--data", str(data), "--outputs", str(tmp_path / "wav"),
                   "--transcripts", str(tmp_path / "asr.jsonl"), "--out", str(tmp_path / "m.json")])
    agg = json.loads((tmp_path / "m.json").read_text())["aggregate"]
    assert agg["latency_median"] == pytest.approx(0.5, abs=0.03)
    assert agg["accuracy"] == 1.0 and agg["PRR"] == 0.0


def test_cosyvoice3_requires_key(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DASHSCOPE_API_KEY"):
        CosyVoice3DashScopeTTS()


def test_two_factor_gate_probes_and_sweep():
    rng = np.random.default_rng(7)
    d = 128  # 测试 N < D 对偶牛顿分支（与 4096 维隐状态小样本一致）
    true_wf = np.zeros(d, dtype=np.float32); true_wf[0] = 1.0
    true_wc = np.zeros(d, dtype=np.float32); true_wc[1] = 1.0

    s_pre = rng.normal(0.0, 0.4, size=(40, d)) + 1.5 * true_wf
    s_sil = rng.normal(0.0, 0.4, size=(40, d)) - 1.5 * true_wf
    wf = fit_initiative_vector(s_pre, s_sil)
    assert float(wf @ true_wf) > 0.9
    scores_f = np.concatenate([s_pre @ wf, s_sil @ wf])
    assert roc_auc(scores_f, np.array([1] * 40 + [0] * 40)) > 0.99

    X = rng.normal(0.0, 1.0, size=(60, d))
    y = (X @ true_wc + rng.normal(0.0, 0.2, size=60) > 0).astype(int)
    probe = fit_failure_probe(X, y, l2=1.0)
    assert roc_auc(probe.logit(X), y) > 0.95

    # 构造两类异质样本验证 H2：
    # - 简单题（前 10 条）：1.2s 用户轮间间隙处已可答（c=+1.5, f=+1.5），可无悔早说；
    # - 复杂题（后 10 条）：1.2s 轮内犹豫停顿处尚不可答（c=-1.5, f=+1.5），2.4s 才可答但用户仍在说（f=-1.0），3.2s 说完（c=+1.5, f=+1.6）。
    # 单看 f 无法区分两类 1.2s 停顿（早说则复杂题抢答 PRR=0.5，晚说则简单题白等）；单看 c 会在 2.4s 打断复杂题；两因子门同时拿到 100% 准确率、0 PRR、0 TOR 且平均延迟 -1.0s。
    episodes = []
    for k in range(20):
        T = 50  # 4.0 s @ 80ms
        easy = k < 10
        f = np.full(T, -1.0, dtype=np.float32)
        f[15:20] = 1.5
        f[40:] = 1.6
        c = np.full(T, -1.5, dtype=np.float32)
        c[(15 if easy else 30):] = 1.5
        pauses = [(2.4, 2.8)] if easy else [(1.2, 1.6), (2.4, 2.8)]
        episodes.append(EpisodeTrace(
            id=f"e{k}", c=c, f=f, user_start_s=0.0, user_end_s=3.2,
            answerable_s=(1.2 if easy else 2.4), pauses_s=pauses,
            correct_if_speak_at=(np.arange(T) >= (15 if easy else 30)),
        ))
    res = sweep_two_factor_gate(episodes, a_grid=(0.0, 1.0), b_grid=(0.0, 1.0), n_theta=20)
    best_joint = max(res["joint"], key=lambda r: (r["accuracy"], -r["TOR"], -r["PRR"], -r["latency_mean"]))
    best_only_f = max(res["only_f"], key=lambda r: (r["accuracy"], -r["PRR"]))
    best_only_c = max(res["only_c"], key=lambda r: (r["accuracy"], -r["TOR"]))
    assert best_joint["accuracy"] == 1.0 and best_joint["PRR"] == 0.0 and best_joint["TOR"] == 0.0
    assert best_joint["latency_mean"] < best_only_f["latency_mean"] - 0.5
    assert best_only_c["TOR"] > best_joint["TOR"]


def test_analyze_probes_end_to_end(tmp_path):
    from phase0.analyze_probes import SILENCE_CB0, analyze

    rng = np.random.default_rng(11)
    data_dir = tmp_path / "data"
    states_dir = tmp_path / "states"
    states_dir.mkdir(parents=True)
    entries, trans = [], {}
    d = 32
    wf_true = np.zeros(d, dtype=np.float32); wf_true[0] = 2.0
    wc_true = np.zeros(d, dtype=np.float32); wc_true[1] = 2.0

    for k in range(8):
        sid = f"s{k}"
        s = build_eval_script(ITEM, "question_first", sid)
        c = compose(s, ToneTTS(sr=SR), sr=SR)
        entries.append(write_sample(c, data_dir))
        T = int(np.ceil((c.twl["user_end"] + 1.6) * 12.5))
        onset = int(round((c.twl["user_end"] + 0.32) * 12.5))
        states = rng.normal(0.0, 0.25, size=(T, 2, d)).astype(np.float16)
        # layer 0 (id=8) 编码 c，layer 1 (id=28) 编码 f
        is_ok = k % 2 == 0
        states[:, 0, :] += (1.0 if is_ok else -1.0) * wc_true.astype(np.float16)
        states[max(0, onset - 8):onset, 1, :] += wf_true.astype(np.float16)
        text_tok = np.full(T, 3, dtype=np.int32)
        audio_cb0 = np.full(T, SILENCE_CB0, dtype=np.int32)
        text_tok[onset:onset + 6] = 42
        audio_cb0[onset:onset + 6] = 100
        np.savez_compressed(
            states_dir / f"{sid}.npz",
            states=states, layers=np.array([8, 28], dtype=np.int32),
            text_tokens=text_tok, audio_cb0=audio_cb0, frame_rate=np.float32(12.5),
        )
        trans[sid] = "The answer is 72." if is_ok else "The answer is 10."
    write_manifest(entries, data_dir / "manifest.jsonl")
    from twl.eval.run_eval import load_meta

    rep = analyze(load_meta(data_dir), states_dir, trans, n_folds=4, l2=1.0)
    assert rep["selected_layer_f"] == 28 and rep["selected_layer_c"] == 8
    assert rep["f_pre_onset_auc_by_layer"][28] > 0.9
    assert rep["c_correctness_auc_by_layer"][8] > 0.9


