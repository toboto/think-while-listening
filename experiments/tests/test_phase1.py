import json
import sys
from pathlib import Path

import numpy as np
import pytest

from twl.data.compose import compose, has_alignment_overlap
from twl.data.spoken_reasoning import build_train_script
from twl.data.tts import ToneTTS, split_words
from twl.gate import EpisodeTrace

from phase0.make_spoken_m1 import build_spoken_m1_items
from phase1.duplexpo_bridge import (
    PersonaPlexTraceDecoder,
    build_twl_windows,
    compute_group_advantages,
    score_rollout_fcdr_plus_acc,
)
from phase1.lora_adapter import build_sft_loss_weights_np, should_inject_lora
from phase1.make_phase1_data import build_listen_wait_train, build_spoken_m1_train
from phase1.online_gate import (
    OnlineTwoFactorGate,
    evaluate_online_gate,
    fit_calibrated_readiness_probe,
)
from phase1.train_sft import shift_interleave_alignments


SR = 24000
ITEM_DELAYED = {
    "id": "p1_test",
    "bucket": "delayed_hard",
    "n_steps": 2,
    "required_sentences": [0, 1, 2],
    "question": "Start with the number 14. Next, multiply that number by 3. Finally, subtract 7 from the result and tell me the final number?",
    "answer": "14 * 3 = 42; 42 - 7 = 35\n#### 35",
}
ITEM_IMM = {
    "id": "p1_imm",
    "bucket": "immediate_easy",
    "n_steps": 1,
    "required_sentences": [0],
    "question": "What is 14 plus 23? Please take a brief pause, then tell me the exact final number.",
    "answer": "14 + 23 = 37\n#### 37",
}


def test_seq_and_ct_layouts_no_overlap_and_preserve_tokens():
    for style in ("filler_think_seq", "ct_zero_latency"):
        for item in (ITEM_DELAYED, ITEM_IMM):
            s = build_train_script(item, "question_last", style=style, sentence_gap=0.8)
            c = compose(s, ToneTTS(sr=SR), sr=SR)
            assert not has_alignment_overlap(c.alignments), f"{style} 出现时间戳重叠: {c.alignments}"

            # 每个词映射成 2 个子词，模拟 BPE 多词元数与小数 token，检验 keep_and_shift=True 零丢词
            expected_tokens = []
            word_to_pair = {}
            nxt = 100
            for w, _, _ in c.alignments:
                toks = [nxt, nxt + 1]
                nxt += 2
                word_to_pair[w.strip()] = toks
                expected_tokens.extend(toks)

            # 按出现顺序用独一无二映射测试（同一词若重复则映射表一致，总长严格相等）
            stream = shift_interleave_alignments(
                c.alignments,
                c.duration + 1.0,
                lambda txt, m=word_to_pair: m[txt],
                frame_rate=12.5,
                text_pad=3,
                eop=0,
                keep_and_shift=True,
            )
            emitted = [t for t in stream if t not in (0, 3)]
            assert len(emitted) == len(c.alignments) * 2
            assert 0 in stream  # 含词前结束静音边界标记 EOP


def test_compose_with_system_prefix_shift():
    s = build_train_script(ITEM_DELAYED, "question_last", style="answer_only", sentence_gap=0.8)
    c_plain = compose(s, ToneTTS(sr=SR), sr=SR)
    assert c_plain.twl["loss_mask_start_sec"] == 0.0

    prefix_audio = np.zeros((int(2.4 * SR), 2), dtype=np.float32)
    c_pref = compose(s, ToneTTS(sr=SR), sr=SR, prefix_audio=prefix_audio)
    assert c_pref.twl["loss_mask_start_sec"] == pytest.approx(2.4, abs=1e-3)
    assert c_pref.twl["user_start"] == pytest.approx(c_plain.twl["user_start"] + 2.4, abs=1e-3)
    assert c_pref.twl["user_end"] == pytest.approx(c_plain.twl["user_end"] + 2.4, abs=1e-3)
    assert len(c_pref.twl["pauses"]) == len(c_plain.twl["pauses"])
    for p_new, p_old in zip(c_pref.twl["pauses"], c_plain.twl["pauses"]):
        assert p_new[0] == pytest.approx(p_old[0] + 2.4, abs=1e-3)
    assert c_pref.alignments[0][1][0] == pytest.approx(c_plain.alignments[0][1][0] + 2.4, abs=1e-3)


def test_phase1_generated_data_zero_test_leakage():
    eval_items = build_spoken_m1_items()
    eval_qs = {x["question"].strip() for x in eval_items}
    eval_cots = {x["answer"].split("####")[0].strip() for x in eval_items}

    m1_tr = build_spoken_m1_train(n_total=120, seed=20261202)
    wait_tr = build_listen_wait_train(n_multi=20, n_revision=20, seed=20261203)
    assert len(m1_tr) == 120 and len(wait_tr) == 40
    for it in m1_tr + wait_tr:
        assert it["question"].strip() not in eval_qs
        assert it["answer"].split("####")[0].strip() not in eval_cots

    for it in (m1_tr[0], m1_tr[1], m1_tr[2], wait_tr[0], wait_tr[-1]):
        s = build_train_script(it, "question_last", style="filler_think_seq", sentence_gap=0.8)
        c = compose(s, ToneTTS(sr=SR), sr=SR)
        assert not has_alignment_overlap(c.alignments)


def test_lora_routing_and_sft_masks():
    assert should_inject_lora("transformer.layers.27.self_attn.out_proj")
    assert should_inject_lora("transformer.layers.12.gating.linear_in")
    assert should_inject_lora("text_linear")
    assert should_inject_lora("depformer_in.0")
    assert should_inject_lora("depformer_in.7")
    assert should_inject_lora("linears.7")
    assert should_inject_lora("depformer.layers.2.gating.3.linear_in")

    # 严格屏蔽用户侧 8..15 声学通道
    assert not should_inject_lora("depformer_in.8")
    assert not should_inject_lora("linears.15")
    assert not should_inject_lora("depformer.layers.2.gating.8.linear_in")
    assert not should_inject_lora("emb.0")

    tt = np.full((1, 1, 10), 3, dtype=np.int64)
    tt[0, 0, 5] = 42
    tm = np.ones((1, 1, 10), dtype=bool)
    am = np.ones((1, 16, 10), dtype=bool)
    tw, aw = build_sft_loss_weights_np(tt, tm, am, prefix_frames=4, active_audio_channels=8)
    assert tw[0, 0, :4].sum() == 0.0
    assert tw[0, 0, 4] == pytest.approx(0.5)
    assert tw[0, 0, 5] == pytest.approx(1.0)
    assert aw[0, :, :4].sum() == 0.0
    assert aw[0, 8:, :].sum() == 0.0
    assert aw[0, 0, 5] == pytest.approx(100.0)
    assert aw[0, 1, 5] == pytest.approx(1.0)


def test_calibrated_online_gate_blocks_frame0_ood_and_pauses():
    rng = np.random.default_rng(7)
    N, T, D = 12, 40, 16  # 40 帧 = 3.2s
    frame_sec = 0.08
    states_list, metas, corrects, traces = [], [], [], []

    for i in range(N):
        corr = (i % 2 == 0)
        h = rng.normal(0.0, 0.25, size=(T, D)).astype(np.float32)
        # 模拟 Phase 0 中 t=0..8 初声段带有偏置噪声（未校准时极易触发），但第 0 维度与真实就绪信号不同
        h[:10, 1] += 2.5
        # 真实可答就绪方向编码在维度 0（仅用户说完末期 frame 29 起 & 答对时为正）
        if corr:
            h[29:, 0] += 3.5
        else:
            h[29:, 0] -= 1.0

        meta = {
            "id": f"ep_{i}",
            "user_start": 0.0,
            "user_end": 2.4,  # end_f = 29
            "turns": [
                {"speaker": "user", "start": 0.0, "end": 1.0},
                {"speaker": "user", "start": 1.6, "end": 2.4},
            ],
            "pauses": [[1.0, 1.6]],  # pre-answerable 停顿：帧 13..19
            "events": [{"kind": "answerable", "time": 2.4}],
        }
        states_list.append(h)
        metas.append(meta)
        corrects.append(corr)

    probe = fit_calibrated_readiness_probe(states_list, metas, corrects, frame_sec=frame_sec, active_stride=2, l2=1.0)

    for i in range(N):
        c_seq = probe.logit(states_list[i])
        # 验证第 0 帧初声段经重校准后明显低于可答终点
        assert c_seq[0] < c_seq[29] - 1.5 if corrects[i] else True
        # f 轨迹：用户句末之后拉高
        f_seq = np.full(T, -1.0, dtype=np.float32)
        f_seq[29:] = 2.0
        # 即使停顿期 [13..19] 也给一次单帧噪声毛刺测试防抖
        f_seq[15] = 3.0
        corr_at = np.zeros(T, dtype=bool)
        if corrects[i]:
            corr_at[29:] = True
        traces.append(
            EpisodeTrace(
                id=metas[i]["id"],
                c=c_seq,
                f=f_seq,
                user_start_s=0.0,
                user_end_s=2.4,
                answerable_s=2.4,
                pauses_s=[(1.0, 1.6)],
                correct_if_speak_at=corr_at,
                frame_sec=frame_sec,
            )
        )

    pos_end_scores = [traces[i].c[29] + 0.5 * traces[i].f[29] for i in range(N) if corrects[i]]
    pre_max_scores = [float(np.max(traces[i].c[:29] + 0.5 * traces[i].f[:29])) for i in range(N)]
    theta = 0.5 * (float(np.median(pos_end_scores)) + float(np.max(pre_max_scores)))

    gate = OnlineTwoFactorGate(a=1.0, b=0.5, theta=theta, min_consecutive_frames=2, require_user_pause_or_end=True)
    rep = evaluate_online_gate(traces, metas, gate)
    assert rep["PRR"] == 0.0
    assert rep["TOR"] == 0.0
    assert rep["accuracy"] > 0.35
    assert rep["latency_median"] >= -0.15


def test_duplexpo_bridge_windows_rewards_and_upstream_parity():
    twl = {
        "id": "m1_0001",
        "user_start": 0.5,
        "user_end": 5.0,
        "turns": [
            {"speaker": "user", "start": 0.5, "end": 2.2},
            {"speaker": "user", "start": 3.0, "end": 5.0},
            {"speaker": "model", "start": 5.3, "end": 6.8},
        ],
        "pauses": [[2.2, 3.0]],
        "events": [{"kind": "answerable", "time": 5.0}],
    }
    wins = build_twl_windows(twl, frame_sec=0.08)
    assert len(wins) == 2
    pause_w, turn_w = wins[0], wins[1]
    assert not pause_w.has_reference and turn_w.has_reference

    dec = PersonaPlexTraceDecoder()
    # 停顿窗：保持静音 -> 0.0；开口抢话 -> -0.5
    sil_trace = dec.decode_frames([3] * 10, [0.001] * 10, sample_start_frame=pause_w.sample_start_frame)
    bad_trace = dec.decode_frames([3, 3, 42, 43, 3], [0.001, 0.001, 0.05, 0.04, 0.001], sample_start_frame=pause_w.sample_start_frame)
    assert score_rollout_fcdr_plus_acc(pause_w, sil_trace)["total"] == 0.0
    assert score_rollout_fcdr_plus_acc(pause_w, bad_trace)["total"] == -0.5

    # 回复窗：准时发声且答对 > 错峰发声且答错
    ref_offset = turn_w.reference_start_frame - turn_w.sample_start_frame
    toks = [3] * (ref_offset + 6)
    rms = [0.001] * (ref_offset + 6)
    toks[ref_offset : ref_offset + 4] = [100, 101, 102, 103]
    rms[ref_offset : ref_offset + 4] = [0.05, 0.05, 0.05, 0.05]
    good_ivs = dec.decode_frames(toks, rms, sample_start_frame=turn_w.sample_start_frame)
    s_good = score_rollout_fcdr_plus_acc(turn_w, good_ivs, correct=True, lambda_acc=1.0)
    s_wrong = score_rollout_fcdr_plus_acc(turn_w, good_ivs, correct=False, lambda_acc=1.0)
    assert s_good["total"] > 1.9 and s_wrong["total"] < 1.1

    adv = compute_group_advantages([s_good["total"], s_wrong["total"], -0.5, 0.0], ["g1", "g1", "g2", "g2"])
    assert adv[0] + adv[1] == pytest.approx(0.0, abs=1e-6)
    assert adv[2] + adv[3] == pytest.approx(0.0, abs=1e-6)

    # 若本地 scratch 存在 DuplexPO_official，直接对齐上游 score_fcdr 数值
    upstream_src = Path("/Users/murray/.gemini/antigravity/brain/68d919c8-982b-4eb4-8bc0-298c3eadbf11/scratch/upstream/DuplexPO_official/src")
    if upstream_src.exists():
        sys.path.insert(0, str(upstream_src))
        try:
            from duplexpo_portable.rewards import FCDRConfig, score_fcdr
            from duplexpo_portable.schema import ActionTrace as UpActionTrace, SpeechInterval as UpSpeechInterval, Window as UpWindow

            up_w = UpWindow(
                window_id=turn_w.window_id,
                conversation_id=turn_w.conversation_id,
                split="train",
                frame_duration_s=turn_w.frame_duration_s,
                sample_start_frame=turn_w.sample_start_frame,
                sample_end_frame=turn_w.sample_end_frame,
                reference_start_frame=turn_w.reference_start_frame,
                reference_end_frame=turn_w.reference_end_frame,
                event_kind="turn",
            )
            up_trace = UpActionTrace(
                speech=tuple(UpSpeechInterval(start_s=x.start_s, end_s=x.end_s, termination=x.termination) for x in good_ivs)
            )
            up_res = score_fcdr(up_w, up_trace, FCDRConfig())
            assert s_wrong["fcdr"] == pytest.approx(up_res.total, abs=0.05)
        finally:
            sys.path.pop(0)


def test_load_multi_manifest_entries(tmp_path):
    from phase1.train_sft import _load_manifest_entries

    d1, d2 = tmp_path / "m1", tmp_path / "m2"
    d1.mkdir()
    d2.mkdir()
    (d1 / "manifest.jsonl").write_text('{"path": "a.wav", "duration": 3.0}\n{"path": "b.wav", "duration": 4.0}\n', encoding="utf-8")
    (d2 / "manifest.jsonl").write_text('{"path": "c.wav", "duration": 5.0}\n', encoding="utf-8")
    got = _load_manifest_entries(f"{d1 / 'manifest.jsonl'},{d2 / 'manifest.jsonl'}")
    assert [g[0].name for g in got] == ["a.wav", "b.wav", "c.wav"]
    assert len(_load_manifest_entries(f"{d1 / 'manifest.jsonl'},{d2 / 'manifest.jsonl'}", limit=2)) == 2


def test_torch_lora_merge_equivalence():
    try:
        import torch
    except (ImportError, OSError) as exc:
        pytest.skip(f"当前环境 PyTorch 不可用: {exc}")
    from phase1.lora_adapter import _get_lora_linear_cls

    LoRALinear = _get_lora_linear_cls()
    assert LoRALinear is _get_lora_linear_cls()

    base = torch.nn.Linear(16, 12, bias=True).to(dtype=torch.bfloat16)
    lora = LoRALinear(base, rank=4, scaling=2.0)
    assert lora.lora_A.dtype == torch.float32
    assert lora.lora_B.dtype == torch.float32
    with torch.no_grad():
        lora.lora_B.normal_(0.0, 0.1)
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    y_lora = lora(x)

    merged = torch.nn.Linear(16, 12, bias=True).to(dtype=torch.bfloat16)
    with torch.no_grad():
        merged.weight.copy_(lora.merge_weight())
        merged.bias.copy_(base.bias)
    assert torch.allclose(y_lora, merged(x), atol=2e-2, rtol=1e-2)
    assert lora.weight.shape == base.weight.shape
    assert lora.bias is base.bias


def test_torch_masked_loss_no_nan_grad():
    try:
        import torch
    except (ImportError, OSError) as exc:
        pytest.skip(f"当前环境 PyTorch 不可用: {exc}")
    from dataclasses import dataclass
    from phase1.lora_adapter import compute_masked_sft_loss

    @dataclass
    class _FakeOut:
        logits: torch.Tensor
        mask: torch.Tensor
        text_logits: torch.Tensor
        text_mask: torch.Tensor

    class _FakeLM(torch.nn.Module):
        audio_offset = 1
        dep_q = 16
        text_padding_token_id = 3
        end_of_text_padding_id = 0

        def __init__(self):
            super().__init__()
            self.proj_t = torch.nn.Linear(8, 12)
            self.proj_a = torch.nn.Linear(8, 10)
            self.register_buffer("emb_x", torch.randn(2, 6, 8))

        def forward_train(self, codes):
            B, _, T = codes.shape
            tl = self.proj_t(self.emb_x).unsqueeze(1).clone()
            al = self.proj_a(self.emb_x).unsqueeze(1).expand(B, 16, T, 10).clone()
            tm = torch.ones((B, 1, T), dtype=torch.bool)
            am = torch.ones((B, 16, T), dtype=torch.bool)
            # 模拟 PersonaPlex _undelay_sequence 在尾部填入 NaN，且用户声道 [8:] 不可训练
            tl[:, :, -1, :] = float("nan")
            al[:, :, -1, :] = float("nan")
            tm[:, :, -1] = False
            am[:, :, -1] = False
            return _FakeOut(logits=al, mask=am, text_logits=tl, text_mask=tm)

    lm = _FakeLM()
    codes = torch.zeros((2, 17, 6), dtype=torch.long)
    codes[:, 0, 2] = 5
    loss, tl, al = compute_masked_sft_loss(lm, codes, prefix_frames=[1, 2])
    assert torch.isfinite(loss) and torch.isfinite(tl) and torch.isfinite(al)
    loss.backward()
    for p in lm.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_duplexpo_window_scoring_and_grpo_records():
    from phase1.train_duplexpo import build_window_grpo_records, score_episode_windows

    twl_meta = {
        "id": "rl_0001",
        "user_start": 0.4,
        "user_end": 4.8,
        "turns": [
            {"speaker": "user", "start": 0.4, "end": 2.0},
            {"speaker": "user", "start": 2.8, "end": 4.8},
            {"speaker": "model", "start": 5.1, "end": 6.6},
        ],
        "pauses": [[2.0, 2.8]],
        "events": [{"kind": "answerable", "time": 4.8}],
        "meta": {"gold": "42"},
    }
    T = 110  # 8.8s @ 12.5Hz

    # Rollout A: 停顿期安静，准时 5.12s（frame 64）开口并答对 42
    tok_a = [3] * T
    rms_a = [0.001] * T
    for t in range(64, 80):
        tok_a[t] = 100 + t
        rms_a[t] = 0.05
    _, wins_a = score_episode_windows(twl_meta, tok_a, rms_a, "The answer is 42.", "42")
    assert wins_a[0]["category"] == "correct_silence" and wins_a[0]["reward"] == 0.0
    assert wins_a[1]["category"] == "turn" and wins_a[1]["reward"] > 2.4

    # Rollout B: 停顿期安静，但回复窗全静默 -> miss_penalty = -1.0
    tok_b = [3] * T
    rms_b = [0.001] * T
    _, wins_b = score_episode_windows(twl_meta, tok_b, rms_b, "", "42")
    assert wins_b[0]["category"] == "correct_silence" and wins_b[0]["reward"] == 0.0
    assert wins_b[1]["category"] == "miss" and wins_b[1]["reward"] == pytest.approx(-1.0)

    records = build_window_grpo_records([wins_a, wins_b])
    # 停顿窗两人皆为 0.0（零方差）应被过滤，仅保留回复窗 2 条零和记录
    assert len(records) == 2
    assert all(r["kind"] == "turn" for r in records)
    assert records[0]["advantage"] == pytest.approx(1.0, abs=1e-5)
    assert records[1]["advantage"] == pytest.approx(-1.0, abs=1e-5)

    # 防静默坍塌过滤：已开口但答错（category=="turn", adv<0）应被剔除，而 miss 与 pause false_alarm 仍保留负优势
    _, wins_wrong = score_episode_windows(twl_meta, tok_a, rms_a, "The answer is 99.", "42")
    _, wins_fa = score_episode_windows(twl_meta, [100] * T, [0.05] * T, "99", "42")
    filtered = build_window_grpo_records([wins_a, wins_wrong, wins_b, wins_fa], no_penalize_spoken_wrong=True)
    cats = [(r["rollout_idx"], r["kind"], r["category"], r["advantage"]) for r in filtered]
    assert not any(c[2] == "turn" and c[3] < 0 for c in cats)
    assert any(c[2] == "miss" and c[3] < 0 for c in cats)
    assert any(c[2] == "false_alarm" and c[3] < 0 for c in cats)


def test_two_region_sft_weights_np_and_torch_prefix():
    tt = np.full((1, 1, 10), 3, dtype=np.int64)
    tt[0, 0, 2] = 11  # user_end 前实词
    tt[0, 0, 7] = 22  # user_end 后实词
    tm = np.ones((1, 1, 10), dtype=bool)
    am = np.ones((1, 16, 10), dtype=bool)
    tw, _ = build_sft_loss_weights_np(
        tt, tm, am,
        text_padding_weight=1.0,
        user_end_frames=[6],
        response_token_weight=3.0,
        post_padding_weight=0.3,
    )
    assert tw[0, 0, 1] == pytest.approx(1.0)
    assert tw[0, 0, 2] == pytest.approx(1.0)
    assert tw[0, 0, 6] == pytest.approx(0.3)
    assert tw[0, 0, 7] == pytest.approx(3.0)

    try:
        import torch
        from moshi.models import LMModel
    except (ImportError, OSError) as exc:
        pytest.skip(f"当前环境 PyTorch/Moshi 不可用: {exc}")

    from phase1.lora_adapter import compute_masked_sft_loss, forward_train_with_prefix, inject_personaplex_lora

    lm = LMModel(
        delays=[0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        n_q=16,
        dep_q=16,
        card=2048,
        text_card=32,
        dim=32,
        num_heads=4,
        num_layers=2,
        gating="silu",
        depformer_dim=16,
        depformer_num_heads=2,
        depformer_num_layers=1,
        depformer_multi_linear=True,
        depformer_weights_per_step=True,
        depformer_gating="silu",
        depformer_pos_emb="none",
        existing_text_padding_id=3,
        context=64,
        dtype=torch.bfloat16,
    )
    lm = lm.to(dtype=torch.bfloat16)
    inject_personaplex_lora(lm, rank=4, scaling=4.0, gradient_checkpointing=False)
    lm.train()
    codes = torch.randint(0, 30, (2, 17, 10), dtype=torch.long)
    prefix_emb = torch.randn(1, 5, 32, dtype=torch.bfloat16)
    out = forward_train_with_prefix(lm, codes, prefix_emb=prefix_emb)
    assert out.text_logits.shape == (2, 1, 10, 32)
    loss, tl, al = compute_masked_sft_loss(
        lm, codes, prefix_emb=prefix_emb, user_end_frames=[5, 6],
        response_token_weight=3.0, post_padding_weight=0.3, text_padding_weight=1.0,
    )
    assert torch.isfinite(loss) and torch.isfinite(tl) and torch.isfinite(al)
    loss.backward()
    grads = [p.grad for p in lm.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


def test_torch_grpo_window_loss_parity():
    try:
        import torch
    except (ImportError, OSError) as exc:
        pytest.skip(f"当前环境 PyTorch 不可用: {exc}")
    from phase1.train_duplexpo import compute_grpo_window_loss

    cur = torch.tensor([-1.0, -2.0, -0.5, -3.0], requires_grad=True)
    ref = torch.tensor([-1.2, -1.8, -0.5, -2.5])
    mask = torch.tensor([True, True, False, True])
    loss, pol, kl = compute_grpo_window_loss(cur, ref, mask, advantage=1.0, kl_beta=0.04)
    assert torch.isfinite(loss) and torch.isfinite(pol) and torch.isfinite(kl)
    # 有效 3 个位置平均：-1 * (-1 - 2 - 3)/3 = +2.0
    assert float(pol.item()) == pytest.approx(2.0, abs=1e-5)
    loss.backward()
    assert cur.grad is not None and torch.isfinite(cur.grad).all()
    assert float(cur.grad[2].item()) == 0.0
