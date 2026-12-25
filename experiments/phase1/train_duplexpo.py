"""PersonaPlex-7B 单卡 DuplexPO（GRPO）回合窗口强化学习脚本。

核心设计（衔接 Phase 1A `p1a_filler_think_seq_v2` / Phase 1B `p1b_prefix_sft`）：
1. 纯 Python 窗口奖励与 GRPO 优势构造（`score_episode_windows`、`build_window_grpo_records`）无 torch 依赖，
   直接复用 `duplexpo_bridge.py` 与 `twl.eval.answer.numeric_match`，可在无 GPU 本机单元测试；
2. GPU 端采用子进程 CUDA Graph 快速 rollout（保持 ~38 ms/帧），主进程零额外显存切换 `ref_lora_sd`
   与 `cur_lora_sd`，基于 102 帧系统提示对齐的 `forward_train_with_prefix` 计算逐帧文本+语义码本 `cb0`
   对数概率并执行带 KL 约束的窗口 GRPO 更新。
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from .duplexpo_bridge import (
    PersonaPlexTraceDecoder,
    TWLWindow,
    build_twl_windows,
    compute_group_advantages,
    score_rollout_fcdr_plus_acc,
)
from .lora_adapter import (
    export_merged_safetensors,
    extract_lora_state_cpu,
    forward_train_with_prefix,
    inject_personaplex_lora,
    load_lora_state,
    save_lora_only,
)
from .train_sft import DEFAULT_SYSTEM_PROMPT, collect_system_prompt_prefix_emb

from twl.eval.answer import numeric_match


def parse_group_temperatures(
    group_temps: str,
    group_size: int,
    default_temp_text: float,
    default_temp_audio: float,
) -> list[tuple[float, float]]:
    """解析组内混合采样温度表（如 `'0.0,0.35,0.6,0.85'` 或 `'0.0:0.0,0.5:0.6,...'`）。

    当 `group_temps` 为空字符串时退化为全组统一 `(default_temp_text, default_temp_audio)`；
    当某条设为 `0.0` 时，该条作为同题贪心锚点（直接暴露贪心静默 `miss`，与同组高温开口样本形成高信噪比正负对比）。
    """
    if group_size <= 0:
        raise ValueError(f"group_size 必须 > 0，收到 {group_size}")
    spec = (group_temps or "").strip()
    if not spec:
        return [(float(default_temp_text), float(default_temp_audio)) for _ in range(group_size)]

    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) != group_size:
        raise ValueError(f"--group-temps 元素个数 ({len(parts)}) 必须等于 --group-size ({group_size}): {group_temps!r}")

    out: list[tuple[float, float]] = []
    for item in parts:
        if ":" in item:
            tt_s, ta_s = item.split(":", 1)
            tt, ta = float(tt_s), float(ta_s)
        else:
            tt = ta = float(item)
        if tt < 0.0 or ta < 0.0:
            raise ValueError(f"采样温度不能为负数: {item!r}")
        out.append((tt, ta))
    return out


def score_episode_windows(
    twl_meta: dict,
    text_tokens: Sequence[int],
    frame_rms: Sequence[float] | None,
    decoded_text: str,
    gold: str | None,
    *,
    frame_sec: float = 0.08,
    silence_rms_thr: float = 0.008,
    miss_penalty: float = -1.0,
    false_alarm_penalty: float = -0.5,
    lambda_acc: float = 1.5,
    turn_max_frames: int = 0,
) -> tuple[list[TWLWindow], list[dict[str, Any]]]:
    """切分一条对话的关键窗口，并按 DuplexPO FCDR + 算术正误计算逐窗奖励。

    当 `turn_max_frames > 0` 时，打分仍基于完整回复窗解码（确保完整 CoT 与句末数字被准确识别），
    但返回用于策略梯度的 `end_frame` 截断至 `reference_start_frame + turn_max_frames`，
    将 GRPO 梯度聚焦于起声与前段思考启动区，避免被句末长拖尾空白帧稀释。
    """
    n_frames = len(text_tokens)
    total_dur = n_frames * frame_sec
    windows = build_twl_windows(twl_meta, frame_sec=frame_sec, total_duration_s=total_dur)
    decoder = PersonaPlexTraceDecoder(silence_rms_thr=silence_rms_thr)
    correct = bool(numeric_match(decoded_text, gold)) if gold is not None else False

    results: list[dict[str, Any]] = []
    for w in windows:
        sf = max(0, min(n_frames, int(w.sample_start_frame)))
        ef = max(sf + 1, min(n_frames, int(w.sample_end_frame)))
        sub_tok = text_tokens[sf:ef]
        sub_rms = frame_rms[sf:ef] if frame_rms is not None else None
        ivs = decoder.decode_frames(
            sub_tok,
            sub_rms,
            sample_start_frame=sf,
            frame_duration_s=frame_sec,
        )
        sc = score_rollout_fcdr_plus_acc(
            w,
            ivs,
            correct=correct,
            lambda_acc=lambda_acc,
            miss_penalty=miss_penalty,
            false_alarm_penalty=false_alarm_penalty,
        )
        pg_ef = ef
        if turn_max_frames > 0 and w.kind == "turn":
            cap_ef = int(w.reference_start_frame) + int(turn_max_frames)
            pg_ef = min(ef, max(sf + 1, cap_ef))
        results.append(
            {
                "window_id": w.window_id,
                "kind": w.kind,
                "start_frame": sf,
                "end_frame": pg_ef,
                "eval_end_frame": ef,
                "reward": float(sc["total"]),
                "fcdr": float(sc["fcdr"]),
                "acc_bonus": float(sc["acc_bonus"]),
                "category": str(sc["category"]),
                "correct": correct,
            }
        )
    return windows, results


def build_window_grpo_records(
    rollouts_windows: Sequence[Sequence[dict[str, Any]]],
    *,
    min_reward_std: float = 1e-6,
    clip: float = 5.0,
    no_penalize_spoken_wrong: bool = False,
) -> list[dict[str, Any]]:
    """把同一轮所有 rollout 的窗口奖励按 `window_id` 分组计算 GRPO 优势并过滤无方差组。"""
    flat: list[tuple[int, dict[str, Any]]] = []
    for r_idx, win_list in enumerate(rollouts_windows):
        for w in win_list:
            flat.append((r_idx, w))

    if not flat:
        return []

    rewards = [w["reward"] for _, w in flat]
    group_ids = [w["window_id"] for _, w in flat]
    advantages = compute_group_advantages(rewards, group_ids, clip=clip)

    # 统计每组标准差，零方差组（全部相同结果）不产生策略梯度更新
    by_gid: dict[str, list[float]] = {}
    for _, w in flat:
        by_gid.setdefault(w["window_id"], []).append(w["reward"])
    active_gids = set()
    for gid, vals in by_gid.items():
        if len(vals) <= 1:
            continue
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        if math.sqrt(var) > min_reward_std:
            active_gids.add(gid)

    records: list[dict[str, Any]] = []
    for (r_idx, w), adv in zip(flat, advantages):
        if w["window_id"] not in active_gids:
            continue
        adv_f = float(adv)
        # 防静默坍塌：若回复窗已开口（category=="turn"）但因未答对获负优势，不压低其开口对数概率
        if no_penalize_spoken_wrong and w["kind"] == "turn" and w["category"] == "turn" and adv_f < 0.0:
            continue
        if abs(adv_f) < 1e-8:
            continue
        records.append(
            {
                "rollout_idx": int(r_idx),
                "window_id": w["window_id"],
                "kind": w["kind"],
                "start_frame": int(w["start_frame"]),
                "end_frame": int(w["end_frame"]),
                "reward": float(w["reward"]),
                "advantage": adv_f,
                "category": w["category"],
            }
        )
    return records


def compute_grpo_window_loss(
    cur_lp,
    ref_lp,
    mask,
    advantage: float,
    *,
    kl_beta: float = 0.04,
    kl_log_ratio_clip: float = 10.0,
    kl_value_clip: float = 20.0,
):
    """对齐 `DuplexPO_official` `torch_batch_loss` 的单窗 GRPO 损失（按有效帧数均值归一化）。"""
    import torch

    valid = mask.bool()
    if not valid.any():
        zero = cur_lp.sum() * 0.0
        return zero, zero.detach(), zero.detach()

    cur_v = cur_lp[valid].float()
    ref_v = ref_lp[valid].float().detach()
    n_tok = float(cur_v.numel())

    policy = -float(advantage) * cur_v.sum() / n_tok
    log_ratio = cur_v - ref_v
    exp_in = log_ratio.clamp(-kl_log_ratio_clip, kl_log_ratio_clip)
    kl_elem = (torch.exp(exp_in) - log_ratio - 1.0).clamp(min=0.0, max=kl_value_clip)
    kl = kl_elem.sum() / n_tok
    total = policy + float(kl_beta) * kl
    return total, policy.detach(), kl.detach()


def _sequence_frame_logprobs(lm_model, codes, prefix_emb=None):
    """前向一次计算整条对话序列每帧的 `(logp_text + logp_cb0, valid_mask)`（按有效帧切片避免 NaN 梯度）。"""
    import torch
    import torch.nn.functional as F

    out = forward_train_with_prefix(lm_model, codes, prefix_emb=prefix_emb)
    t_mask = out.text_mask[0, 0]
    a_mask = out.mask[0, 0]
    valid = t_mask & a_mask

    T = valid.numel()
    lp_sum = out.text_logits.new_zeros(T, dtype=torch.float32)
    valid_idx = valid.nonzero(as_tuple=True)[0]
    if valid_idx.numel() > 0:
        t_lsm = F.log_softmax(out.text_logits[0, 0, valid_idx].float(), dim=-1)
        a_lsm = F.log_softmax(out.logits[0, 0, valid_idx].float(), dim=-1)
        lp_text = t_lsm.gather(-1, codes[0, 0, valid_idx].unsqueeze(-1)).squeeze(-1)
        lp_cb0 = a_lsm.gather(-1, codes[0, 1, valid_idx].unsqueeze(-1)).squeeze(-1)
        lp_sum[valid_idx] = lp_text + lp_cb0
    return lp_sum, valid


def _rollout_worker(args) -> None:
    """独立子进程：加载合并权重的 CUDA Graph 推理引擎快速采样每批多条轨迹。"""
    import numpy as np
    import sentencepiece
    import sphn
    import torch
    from huggingface_hub import hf_hub_download
    from moshi.models import LMGen, loaders
    from moshi.models.lm import _iterate_audio, encode_from_sphn
    from moshi.offline import _get_voice_prompt_dir, decode_tokens_to_pcm, seed_all, wrap_with_system_tags

    seed_all(args.seed)
    spec = json.loads(Path(args.rollout_spec).read_text(encoding="utf-8"))
    hf_repo = args.hf_repo or loaders.DEFAULT_REPO
    mimi_w = args.mimi_weight or hf_hub_download(hf_repo, loaders.MIMI_NAME)
    tok_p = args.tokenizer or hf_hub_download(hf_repo, loaders.TEXT_TOKENIZER_NAME)

    mimi = loaders.get_mimi(mimi_w, args.device)
    other_mimi = loaders.get_mimi(mimi_w, args.device)
    spm = sentencepiece.SentencePieceProcessor(tok_p)
    lm = loaders.get_moshi_lm(args.rollout_merged_weight, device=args.device)
    lm.eval()

    temp_schedule = parse_group_temperatures(
        args.group_temps, args.group_size, args.temp_text, args.temp_audio
    )
    init_tt, init_ta = temp_schedule[0]

    lm_gen = LMGen(
        lm,
        audio_silence_frame_cnt=int(0.5 * mimi.frame_rate),
        sample_rate=mimi.sample_rate,
        device=args.device,
        frame_rate=mimi.frame_rate,
        use_sampling=(init_tt > 0.0 or init_ta > 0.0),
        temp=init_ta if init_ta > 0.0 else 1.0,
        temp_text=init_tt if init_tt > 0.0 else 1.0,
        prefill_system_prompt=True,
        pin_system_prompt=True,
    )
    mimi.streaming_forever(1)
    other_mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)

    # warmup
    from moshi.offline import warmup
    from moshi.utils.compile import CUDAGraphed

    warmup(mimi, other_mimi, lm_gen, args.device, int(mimi.sample_rate / mimi.frame_rate))
    disable_graph = lm.device.type != "cuda"
    init_depth_key = round(float(init_ta), 6) if (init_tt > 0.0 or init_ta > 0.0) and init_ta > 0.0 else 0.0
    depth_graphs: dict[float, Any] = {init_depth_key: lm_gen._streaming_state.graphed_depth}
    for tt_g, ta_g in temp_schedule[1:]:
        d_key = round(float(ta_g), 6) if (tt_g > 0.0 or ta_g > 0.0) and ta_g > 0.0 else 0.0
        if d_key not in depth_graphs:
            depth_graphs[d_key] = CUDAGraphed(lm_gen.depformer_step, disable=disable_graph)
    vp_dir = _get_voice_prompt_dir(args.voice_prompt_dir, hf_repo)
    vp_path = os.path.join(vp_dir, args.voice_prompt)
    if vp_path.endswith(".pt"):
        lm_gen.load_voice_prompt_embeddings(vp_path)
    else:
        lm_gen.load_voice_prompt(vp_path)
    lm_gen.text_prompt_tokens = spm.encode(wrap_with_system_tags(args.text_prompt)) if args.text_prompt else None

    results = []
    for item in spec:
        wav_path = item["wav_path"]
        pcm, sr = sphn.read(wav_path)
        if pcm.shape[0] >= 2:
            pcm = pcm[1:2]
        pcm = sphn.resample(pcm, src_sample_rate=sr, dst_sample_rate=mimi.sample_rate)
        # 仅保留 user_end 前的用户音频再拼接固定 tail_silence_sec，避免把训练音频后段的模型区静音也算进来拉长序列
        u_end_s = item["twl"].get("user_end")
        if u_end_s is not None:
            u_end_samples = min(pcm.shape[1], max(1, int(round(float(u_end_s) * mimi.sample_rate))))
            pcm = pcm[:, :u_end_samples]
        n_tail = int(round(args.tail_silence_sec * mimi.sample_rate))
        pcm = np.concatenate([pcm, np.zeros((pcm.shape[0], n_tail), dtype=pcm.dtype)], axis=1)

        for g in range(args.group_size):
            tt_g, ta_g = temp_schedule[g]
            d_key = round(float(ta_g), 6) if (tt_g > 0.0 or ta_g > 0.0) and ta_g > 0.0 else 0.0
            lm_gen.use_sampling = (tt_g > 0.0) or (ta_g > 0.0)
            lm_gen.temp_text = float(tt_g)
            lm_gen.temp = float(ta_g)
            lm_gen._streaming_state.graphed_depth = depth_graphs[d_key]

            mimi.reset_streaming()
            other_mimi.reset_streaming()
            lm_gen.reset_streaming()
            lm_gen.step_system_prompts(mimi)
            mimi.reset_streaming()

            prev_enc = None
            code_cols, txt_toks, rms_list, pieces = [], [], [], []
            with torch.no_grad():
                for enc in encode_from_sphn(mimi, _iterate_audio(pcm, lm_gen._frame_size, pad=True), max_batch=1):
                    for c in range(enc.shape[-1]):
                        u_c = enc[:, :, c : c + 1]
                        tokens = lm_gen.step(u_c)
                        if tokens is not None and prev_enc is not None:
                            col = torch.cat([tokens[:, 0:1, :], tokens[:, 1:9, :], prev_enc], dim=1)
                            code_cols.append(col.cpu())
                            out_pcm = decode_tokens_to_pcm(mimi, other_mimi, lm_gen, tokens)
                            rms_list.append(float(np.sqrt(np.mean(out_pcm ** 2))))
                            tt = int(tokens[0, 0, 0].item())
                            txt_toks.append(tt)
                            if tt not in (0, 3):
                                pieces.append(spm.id_to_piece(tt).replace("▁", " "))
                        prev_enc = u_c
            codes = torch.cat(code_cols, dim=-1) if code_cols else torch.zeros((1, 17, 1), dtype=torch.long)
            results.append(
                {
                    "prompt_idx": int(item["prompt_idx"]),
                    "rollout_in_group": g,
                    "twl": item["twl"],
                    "codes": codes,
                    "text_tokens": txt_toks,
                    "frame_rms": rms_list,
                    "decoded_text": "".join(pieces).strip(),
                    "temp_text": float(tt_g),
                    "temp_audio": float(ta_g),
                }
            )
    torch.save(results, args.rollout_out)
    print(f"[rollout_worker] saved {len(results)} rollouts to {args.rollout_out}")


def _load_rl_prompts(manifest_path: Path, limit: int = 0) -> list[dict[str, Any]]:
    root = manifest_path.parent
    out = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        wav = root / entry["path"]
        meta = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))["twl"]
        out.append({"wav_path": str(wav), "twl": meta})
        if limit and len(out) >= limit:
            break
    return out


def train(args) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.rollout_worker:
        _rollout_worker(args)
        return

    import sentencepiece
    import torch
    from huggingface_hub import hf_hub_download
    from moshi.models import loaders

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    prompts = _load_rl_prompts(Path(args.prompt_manifest), limit=args.limit)
    if not prompts:
        raise ValueError(f"RL prompt manifest 为空: {args.prompt_manifest}")

    hf_repo = args.hf_repo or loaders.DEFAULT_REPO
    tok_p = args.tokenizer or hf_hub_download(hf_repo, loaders.TEXT_TOKENIZER_NAME)
    moshi_w = args.moshi_weight or hf_hub_download(hf_repo, loaders.MOSHI_NAME)
    spm = sentencepiece.SentencePieceProcessor(tok_p)

    lm = loaders.get_moshi_lm(moshi_w, device=args.device, dtype=torch.bfloat16)
    stats = inject_personaplex_lora(
        lm,
        rank=args.rank,
        scaling=args.scaling,
        include_depformer_model_streams=not args.freeze_depformer,
        gradient_checkpointing=True,
        ft_embed=False,
    )
    if args.init_lora:
        n_loaded = load_lora_state(lm, args.init_lora)
        print(f"[train_duplexpo] loaded init LoRA keys={n_loaded} from {args.init_lora}")

    ref_lora_sd = extract_lora_state_cpu(lm)
    prefix_emb = collect_system_prompt_prefix_emb(
        lm,
        spm,
        hf_repo=hf_repo,
        voice_prompt=args.voice_prompt,
        voice_prompt_dir=args.voice_prompt_dir,
        text_prompt=args.text_prompt,
        device=args.device,
    )
    print(f"[train_duplexpo] LoRA={stats} prefix_emb={tuple(prefix_emb.shape)} prompts={len(prompts)}")

    trainable_params = [p for p in lm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.05)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shm_dir = Path(args.shm_dir)
    shm_dir.mkdir(parents=True, exist_ok=True)

    round_logs = []
    t0_all = time.perf_counter()

    for rnd in range(1, args.rounds + 1):
        t_rnd = time.perf_counter()
        n_pick = min(args.prompts_per_round, len(prompts))
        picked = rng.sample(prompts, n_pick) if n_pick < len(prompts) else list(prompts)
        spec = [{"prompt_idx": i, "wav_path": p["wav_path"], "twl": p["twl"]} for i, p in enumerate(picked)]

        spec_p = shm_dir / f"round_{rnd}_spec.json"
        merged_roll_p = shm_dir / f"round_{rnd}_merged.safetensors"
        roll_out_p = shm_dir / f"round_{rnd}_rollouts.pt"
        spec_p.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

        # 导出当前合并权重并暂移主模型至 CPU 让子进程独占 CUDA Graph 采样
        export_merged_safetensors(lm, merged_roll_p)
        cur_lora_sd = extract_lora_state_cpu(lm)
        lm.to("cpu")
        prefix_cpu = prefix_emb.cpu()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cmd = [
            sys.executable,
            "-m",
            "phase1.train_duplexpo",
            "--rollout-worker",
            "--rollout-spec",
            str(spec_p),
            "--rollout-merged-weight",
            str(merged_roll_p),
            "--rollout-out",
            str(roll_out_p),
            "--group-size",
            str(args.group_size),
            "--tail-silence-sec",
            str(args.tail_silence_sec),
            "--temp-text",
            str(args.temp_text),
            "--temp-audio",
            str(args.temp_audio),
            "--voice-prompt",
            args.voice_prompt,
            "--text-prompt",
            args.text_prompt,
            "--device",
            args.device,
            "--seed",
            str(args.seed + rnd * 1000),
        ]
        if args.group_temps:
            cmd.extend(["--group-temps", args.group_temps])
        if args.hf_repo:
            cmd.extend(["--hf-repo", args.hf_repo])
        if args.mimi_weight:
            cmd.extend(["--mimi-weight", args.mimi_weight])
        if args.tokenizer:
            cmd.extend(["--tokenizer", args.tokenizer])
        if args.voice_prompt_dir:
            cmd.extend(["--voice-prompt-dir", args.voice_prompt_dir])

        print(f"[round {rnd}/{args.rounds}] launching CUDA-graphed rollout worker ({n_pick}x{args.group_size})...")
        subprocess.run(cmd, check=True)

        rollouts = torch.load(roll_out_p, weights_only=False)
        merged_roll_p.unlink(missing_ok=True)
        roll_out_p.unlink(missing_ok=True)
        spec_p.unlink(missing_ok=True)

        # 评分与 GRPO 优势构造
        all_win_scores = []
        turn_rewards, pause_rewards, resp_flags, pre_flags, corr_flags = [], [], [], [], []
        for r in rollouts:
            gold = r["twl"].get("meta", {}).get("gold")
            _, wins = score_episode_windows(
                r["twl"],
                r["text_tokens"],
                r["frame_rms"],
                r["decoded_text"],
                gold,
                miss_penalty=args.miss_penalty,
                false_alarm_penalty=args.false_alarm_penalty,
                lambda_acc=args.lambda_acc,
                turn_max_frames=args.turn_max_frames,
            )
            all_win_scores.append(wins)
            for w in wins:
                if w["kind"] == "turn":
                    turn_rewards.append(w["reward"])
                    resp_flags.append(w["category"] != "miss")
                    corr_flags.append(bool(w["correct"]))
                else:
                    pause_rewards.append(w["reward"])
                    pre_flags.append(w["category"] == "false_alarm")

        records = build_window_grpo_records(
            all_win_scores, no_penalize_spoken_wrong=args.no_penalize_spoken_wrong
        )
        by_rollout: dict[int, list[dict[str, Any]]] = {}
        for rec in records:
            by_rollout.setdefault(rec["rollout_idx"], []).append(rec)

        print(
            f"[round {rnd}] rollouts={len(rollouts)} active_records={len(records)} "
            f"resp={sum(resp_flags)}/{len(resp_flags)} corr={sum(corr_flags)}/{len(corr_flags)} "
            f"pause_fa={sum(pre_flags)}/{max(1, len(pause_rewards))}"
        )

        # 迁回 GPU 并计算冻结参考策略 logprobs
        lm.to(args.device)
        prefix_emb = prefix_cpu.to(args.device)
        lm.eval()
        load_lora_state(lm, ref_lora_sd)
        ref_cache: dict[int, Any] = {}
        with torch.no_grad():
            for r_idx in sorted(by_rollout):
                codes = rollouts[r_idx]["codes"].to(args.device)
                ref_lp, ref_valid = _sequence_frame_logprobs(lm, codes, prefix_emb=prefix_emb)
                ref_cache[r_idx] = (ref_lp.cpu(), ref_valid.cpu())

        # 恢复当前策略权重并按 --prompts-per-step 分 mini-batch 执行梯度累积更新（每条 rollout 仅更新一次）
        load_lora_state(lm, cur_lora_sd)
        lm.train()
        tot_pol = tot_kl = tot_loss = 0.0
        n_win_updates = 0
        prompt_groups: dict[int, list[int]] = {}
        for r_idx in sorted(by_rollout):
            p_idx = int(rollouts[r_idx]["prompt_idx"])
            prompt_groups.setdefault(p_idx, []).append(r_idx)
        p_keys = sorted(prompt_groups)
        step_size = max(1, int(args.prompts_per_step))
        n_opt_steps = 0

        for start_i in range(0, len(p_keys), step_size):
            batch_r_idxs = [ri for pk in p_keys[start_i : start_i + step_size] for ri in prompt_groups[pk]]
            if not batch_r_idxs:
                continue
            opt.zero_grad(set_to_none=True)
            n_mb = len(batch_r_idxs)
            for r_idx in batch_r_idxs:
                recs = by_rollout[r_idx]
                codes = rollouts[r_idx]["codes"].to(args.device)
                ref_lp_cpu, ref_valid_cpu = ref_cache[r_idx]
                ref_lp = ref_lp_cpu.to(args.device)
                ref_valid = ref_valid_cpu.to(args.device)

                cur_lp, cur_valid = _sequence_frame_logprobs(lm, codes, prefix_emb=prefix_emb)
                valid = cur_valid & ref_valid
                T = cur_lp.numel()
                r_loss = cur_lp.sum() * 0.0
                for rec in recs:
                    w_mask = torch.zeros(T, dtype=torch.bool, device=args.device)
                    w_mask[max(0, rec["start_frame"]) : min(T, rec["end_frame"])] = True
                    w_mask &= valid
                    wl, pl, kl = compute_grpo_window_loss(
                        cur_lp, ref_lp, w_mask, rec["advantage"], kl_beta=args.kl_beta
                    )
                    w_scale = 1.0 if rec["kind"] == "turn" else float(args.pause_loss_weight)
                    r_loss = r_loss + (w_scale * wl) / len(recs)
                    tot_pol += float(pl.item())
                    tot_kl += float(kl.item())
                    tot_loss += float(wl.item())
                    n_win_updates += 1
                (r_loss / n_mb).backward()

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            n_opt_steps += 1

        denom_u = max(1, n_win_updates)
        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        row = {
            "round": rnd,
            "n_rollouts": len(rollouts),
            "active_records": len(records),
            "opt_steps": n_opt_steps,
            "resp_rate": round(sum(resp_flags) / max(1, len(resp_flags)), 4),
            "accuracy": round(sum(corr_flags) / max(1, len(corr_flags)), 4),
            "pause_fa_rate": round(sum(pre_flags) / max(1, len(pause_rewards)), 4),
            "mean_turn_reward": round(sum(turn_rewards) / max(1, len(turn_rewards)), 4),
            "policy_loss": round(tot_pol / denom_u, 4),
            "kl_loss": round(tot_kl / denom_u, 4),
            "total_loss": round(tot_loss / denom_u, 4),
            "peak_gb": round(peak_gb, 2),
            "elapsed_sec": round(time.perf_counter() - t_rnd, 2),
        }
        round_logs.append(row)
        print(f"[round {rnd} done] {row}")
        save_lora_only(lm, out_dir / f"round_{rnd:02d}_lora.safetensors")

    save_lora_only(lm, out_dir / "final_lora.safetensors")
    if args.save_merged:
        export_merged_safetensors(lm, out_dir / "merged_model.safetensors")
    summary = {"elapsed_sec": round(time.perf_counter() - t0_all, 2), "lora_stats": stats, "rounds": round_logs}
    (out_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PersonaPlex-7B DuplexPO (GRPO) 回合窗口强化学习")
    ap.add_argument("--prompt-manifest", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--init-lora", default=None)
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--moshi-weight", default=None)
    ap.add_argument("--mimi-weight", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scaling", type=float, default=32.0)
    ap.add_argument("--freeze-depformer", action="store_true")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--prompts-per-round", type=int, default=40)
    ap.add_argument("--prompts-per-step", type=int, default=8, help="每多少个 prompt 做一次 mini-batch opt.step")
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--tail-silence-sec", type=float, default=6.0)
    ap.add_argument("--temp-text", type=float, default=0.8)
    ap.add_argument("--temp-audio", type=float, default=0.8)
    ap.add_argument(
        "--group-temps",
        default="",
        help="可选：逗号分隔的组内混合采样温度表（如 '0.0,0.35,0.6,0.85'），第 0 条 0.0 作贪心锚点",
    )
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--miss-penalty", type=float, default=-1.0)
    ap.add_argument("--false-alarm-penalty", type=float, default=-0.5)
    ap.add_argument("--lambda-acc", type=float, default=1.5)
    ap.add_argument(
        "--turn-max-frames",
        type=int,
        default=0,
        help=">0 时将 turn 窗策略梯度掩码限制在 reference_start_frame 后最多 N 帧，聚焦起声与前段 CoT",
    )
    ap.add_argument(
        "--pause-loss-weight",
        type=float,
        default=1.0,
        help="可答前停顿窗相对于回复窗的损失权重缩放（如 0.25，防止停顿负梯度压倒开口唤醒）",
    )
    ap.add_argument(
        "--no-penalize-spoken-wrong",
        action="store_true",
        help="防静默坍塌：跳过回复窗中已开口但因未答对得到的负优势，仅惩罚沉默 miss 与停顿抢答",
    )
    ap.add_argument("--voice-prompt", default="NATF2.pt")
    ap.add_argument("--voice-prompt-dir", default=None)
    ap.add_argument("--text-prompt", default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--shm-dir", default="/dev/shm/p1b_rl_work")
    ap.add_argument("--save-merged", action="store_true")
    ap.add_argument("--seed", type=int, default=20261216)
    # 内部子进程 rollout worker 参数
    ap.add_argument("--rollout-worker", action="store_true")
    ap.add_argument("--rollout-spec", default="")
    ap.add_argument("--rollout-merged-weight", default="")
    ap.add_argument("--rollout-out", default="")
    return ap


def main(argv: list[str] | None = None) -> None:
    train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
