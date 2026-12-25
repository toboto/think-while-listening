#!/usr/bin/env bash
# Phase 1C (Phase 1 收官): 延迟静默唤醒 + 混合温度锚点 DuplexPO v3 + Spoken-GSM8K / OnlineGate 全基准评测
# 注意：本脚本仅在本地完成准备，需用户在 AutoDL 开机并明确确认后才上传至 707机 (RTX 4090) 执行。
set -euo pipefail

export PATH="/root/miniconda3/bin:$PATH"
export HF_HOME="/root/autodl-tmp/hf_cache"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export EXP_DIR="/root/autodl-tmp/twl_repo/experiments"
export PYTHONPATH="$EXP_DIR"

P1A_V2_LORA="/root/autodl-tmp/twl_p1a/runs/p1a_filler_think_seq_v2/final_lora.safetensors"
OUT_ROOT="/root/autodl-tmp/twl_p1c/runs"
mkdir -p "$OUT_ROOT" /dev/shm/p1c_merged /dev/shm/p1c_eval

cd "$EXP_DIR"
echo "=== [0/5] Remote Pytest & Data Cache Rebuild (from permanent tts_cache) ==="
date
python -m pytest -q tests/

if [ ! -f /dev/shm/p1b_data/filler_think_seq/manifest.jsonl ]; then
  python -m twl.data.build \
    --input /root/autodl-tmp/twl_p1a/data/phase1a_train_800.jsonl \
    --out /dev/shm/p1b_data/filler_think_seq \
    --role train --layout question_last --style filler_think_seq --sentence-gap 0.8 \
    --tts tone --tts-cache /root/autodl-tmp/twl_p0/tts_cache
fi

merge_to_shm() {
  local LORA_P="$1"
  local SCALE_VAL="$2"
  local DST_P="$3"
  rm -rf /dev/shm/p1c_merged/*
  mkdir -p "$(dirname "$DST_P")"
  python - <<PY
import torch
from huggingface_hub import hf_hub_download
from moshi.models import loaders
from phase1.lora_adapter import inject_personaplex_lora, load_lora_state, export_merged_safetensors

moshi_w = hf_hub_download(loaders.DEFAULT_REPO, loaders.MOSHI_NAME)
lm = loaders.get_moshi_lm(moshi_w, device="cpu", dtype=torch.bfloat16)
inject_personaplex_lora(lm, rank=32, scaling=32.0, gradient_checkpointing=False)
load_lora_state(lm, "$LORA_P")
export_merged_safetensors(lm, "$DST_P", scaling_override=float("$SCALE_VAL"))
print("[merge] $LORA_P (scale=$SCALE_VAL) -> $DST_P")
PY
}

score_m1_dir() {
  local TAG="$1"
  local WAV_ROOT="$2"
  local SAVE_DIR="$3"
  mkdir -p "$SAVE_DIR" "$SAVE_DIR/demo_wav"
  cp -r "$WAV_ROOT/stats" "$SAVE_DIR/"
  for ID in m1_0000 m1_0001 m1_0020 m1_0021 m1_0040 m1_0041; do
    if [ -f "$WAV_ROOT/wav/${ID}.wav" ]; then
      cp "$WAV_ROOT/wav/${ID}.wav" "$SAVE_DIR/demo_wav/${ID}.wav"
    fi
  done
  python - <<PY
import json
from pathlib import Path
stats_dir = Path("$SAVE_DIR/stats")
with Path("$SAVE_DIR/asr.jsonl").open("w", encoding="utf-8") as fw:
    for js in sorted(stats_dir.glob("*.json")):
        d = json.loads(js.read_text(encoding="utf-8"))
        fw.write(json.dumps({"id": d["id"], "text": d["text_preview"]}, ensure_ascii=False) + "\n")
PY
  python -m twl.eval.run_eval \
    --data /root/autodl-tmp/twl_p0/data/spoken_m1_qlast \
    --outputs "$WAV_ROOT/wav" \
    --transcripts "$SAVE_DIR/asr.jsonl" \
    --out "$SAVE_DIR/metrics.json"
  echo "[$TAG]" && head -n 14 "$SAVE_DIR/metrics.json"
}

echo "=== [1/5] Tier 1: Zero-Training Causal Wakeup & Scaling Calibration (~18 min) ==="
# 1A) p1a_v2 原缩放 + 抽取隐状态 + 5折 OOF 双因子因果唤醒闭环评测
merge_to_shm "$P1A_V2_LORA" "32.0" "/dev/shm/p1c_merged/v2_s32.safetensors"
rm -rf /dev/shm/p1c_states_v2 /dev/shm/p1c_eval/*
python phase0/personaplex_probe.py extract \
  --layers 22,28,31 --greedy \
  --moshi-weight /dev/shm/p1c_merged/v2_s32.safetensors \
  --manifest /root/autodl-tmp/twl_p0/data/spoken_m1_qlast/manifest.jsonl \
  --limit 60 --tail-silence-sec 8.0 \
  --out-dir /dev/shm/p1c_states_v2

python -m phase1.closed_loop_eval \
  --moshi-weight /dev/shm/p1c_merged/v2_s32.safetensors \
  --manifest /root/autodl-tmp/twl_p0/data/spoken_m1_qlast/manifest.jsonl \
  --limit 60 --tail-silence-sec 8.0 \
  --states-dir /dev/shm/p1c_states_v2 \
  --oof-asr /root/autodl-tmp/twl_p1a/runs/p1a_filler_think_seq_v2/eval/asr.jsonl \
  --fallback-silence-frames 16 \
  --out-dir /dev/shm/p1c_eval/tier1_oof_wakeup
score_m1_dir "tier1_oof_wakeup" "/dev/shm/p1c_eval/tier1_oof_wakeup" "$OUT_ROOT/tier1_oof_wakeup"

# 1B) LoRA 融合缩放系数 0.75x (scaling=24.0) 零训练对照
merge_to_shm "$P1A_V2_LORA" "24.0" "/dev/shm/p1c_merged/v2_s24.safetensors"
rm -rf /dev/shm/p1c_eval/*
python phase0/personaplex_probe.py loop \
  --k 1 --greedy \
  --moshi-weight /dev/shm/p1c_merged/v2_s24.safetensors \
  --manifest /root/autodl-tmp/twl_p0/data/spoken_m1_qlast/manifest.jsonl \
  --limit 60 --tail-silence-sec 8.0 \
  --out-dir /dev/shm/p1c_eval/tier1_scale24
score_m1_dir "tier1_scale24" "/dev/shm/p1c_eval/tier1_scale24" "$OUT_ROOT/tier1_scale24"

echo "=== [2/5] Tier 2: Audio-Decoupled Two-Region Continuation SFT (~15 min) ==="
python -m phase1.train_sft \
  --data-manifest /dev/shm/p1b_data/filler_think_seq/manifest.jsonl \
  --out-dir "$OUT_ROOT/tier2_audio_decoupled_sft" \
  --init-lora "$P1A_V2_LORA" \
  --rank 32 --scaling 32.0 \
  --batch-size 1 --grad-accum 8 --duration-sec 24 \
  --max-steps 60 --warmup-steps 8 --lr 3e-6 \
  --first-codebook-weight 25.0 --text-padding-weight 1.0 \
  --response-token-weight 4.0 --post-padding-weight 0.05 \
  --post-silence-audio-weight 0.05 \
  --log-freq 10 --ckpt-freq 60

merge_to_shm "$OUT_ROOT/tier2_audio_decoupled_sft/final_lora.safetensors" "32.0" "/dev/shm/p1c_merged/tier2.safetensors"
rm -rf /dev/shm/p1c_eval/*
python phase0/personaplex_probe.py loop \
  --k 1 --greedy \
  --moshi-weight /dev/shm/p1c_merged/tier2.safetensors \
  --manifest /root/autodl-tmp/twl_p0/data/spoken_m1_qlast/manifest.jsonl \
  --limit 60 --tail-silence-sec 8.0 \
  --out-dir /dev/shm/p1c_eval/tier2
score_m1_dir "tier2_audio_decoupled_sft" "/dev/shm/p1c_eval/tier2" "$OUT_ROOT/tier2_audio_decoupled_sft/eval"

echo "=== [3/5] Tier 3: Mixed-Temp Greedy-Anchor + Onset-Band DuplexPO v3 (~32 min) ==="
# 若RL提示池尚未建立则软链生成
if [ ! -f /dev/shm/p1b_data/rl_prompts_120/manifest.jsonl ]; then
  python - <<PY
import json, os
from collections import defaultdict
from pathlib import Path
src = Path("/dev/shm/p1b_data/filler_think_seq")
dst = Path("/dev/shm/p1b_data/rl_prompts_120")
dst.mkdir(parents=True, exist_ok=True)
by_b = defaultdict(list)
for line in (src / "manifest.jsonl").read_text().splitlines():
    if not line.strip():
        continue
    e = json.loads(line)
    wp = src / e["path"]
    jp = wp.with_suffix(".json")
    b = json.loads(jp.read_text())["twl"].get("meta", {}).get("bucket", "other")
    by_b[b].append((e, wp, jp))
picked = []
for b in sorted(by_b):
    for item in by_b[b][:24]:
        picked.append(item)
with (dst / "manifest.jsonl").open("w") as fw:
    for e, wp, jp in picked[:120]:
        for fp in (wp, jp):
            tp = dst / fp.name
            if not tp.exists():
                os.symlink(fp, tp)
        fw.write(json.dumps({"path": wp.name, "duration": e["duration"]}) + "\n")
PY
fi

python -m phase1.train_duplexpo \
  --prompt-manifest /dev/shm/p1b_data/rl_prompts_120/manifest.jsonl \
  --out-dir "$OUT_ROOT/tier3_duplexpo_v3" \
  --init-lora "$P1A_V2_LORA" \
  --rounds 2 --prompts-per-round 20 --prompts-per-step 10 --group-size 4 \
  --group-temps "0.0,0.35,0.6,0.85" \
  --turn-max-frames 32 --pause-loss-weight 0.25 \
  --tail-silence-sec 6.0 --lr 3e-6 --kl-beta 0.15 \
  --miss-penalty -1.5 --false-alarm-penalty -0.3 --lambda-acc 1.5 \
  --no-penalize-spoken-wrong \
  --shm-dir /dev/shm/p1c_rl_work

merge_to_shm "$OUT_ROOT/tier3_duplexpo_v3/final_lora.safetensors" "32.0" "/dev/shm/p1c_merged/tier3.safetensors"
rm -rf /dev/shm/p1c_eval/*
python phase0/personaplex_probe.py loop \
  --k 1 --greedy \
  --moshi-weight /dev/shm/p1c_merged/tier3.safetensors \
  --manifest /root/autodl-tmp/twl_p0/data/spoken_m1_qlast/manifest.jsonl \
  --limit 60 --tail-silence-sec 8.0 \
  --out-dir /dev/shm/p1c_eval/tier3
score_m1_dir "tier3_duplexpo_v3" "/dev/shm/p1c_eval/tier3" "$OUT_ROOT/tier3_duplexpo_v3/eval"

echo "=== [4/5] Spoken-GSM8K (qlast 40 + qfirst 40) Closing Eval on Best Weights (~16 min) ==="
BEST_LORA=$(python - <<PY
import json
from pathlib import Path
cands = [
    ("$P1A_V2_LORA", "32.0", Path("/root/autodl-tmp/twl_p1a/runs/p1a_filler_think_seq_v2/eval/metrics.json")),
    ("$P1A_V2_LORA", "24.0", Path("$OUT_ROOT/tier1_scale24/metrics.json")),
    ("$OUT_ROOT/tier2_audio_decoupled_sft/final_lora.safetensors", "32.0", Path("$OUT_ROOT/tier2_audio_decoupled_sft/eval/metrics.json")),
    ("$OUT_ROOT/tier3_duplexpo_v3/final_lora.safetensors", "32.0", Path("$OUT_ROOT/tier3_duplexpo_v3/eval/metrics.json")),
]
best = None
for lp, sc, mp in cands:
    if not mp.exists():
        continue
    agg = json.loads(mp.read_text())["aggregate"]
    prr = agg["PRR"] if agg["PRR"] is not None else 1.0
    if prr <= 0.12:
        key = (agg["accuracy"], agg["response_rate"])
        if best is None or key > best[0]:
            best = (key, lp, sc)
print(f"{best[1]}|{best[2]}")
PY
)
BEST_PATH="${BEST_LORA%|*}"
BEST_SCALE="${BEST_LORA#*|}"
echo "[best] weight=$BEST_PATH scale=$BEST_SCALE"
merge_to_shm "$BEST_PATH" "$BEST_SCALE" "/dev/shm/p1c_merged/best.safetensors"

for SPLIT in sgsm8k_question_last sgsm8k_question_first; do
  rm -rf /dev/shm/p1c_eval/*
  python phase0/personaplex_probe.py loop \
    --k 1 --greedy \
    --moshi-weight /dev/shm/p1c_merged/best.safetensors \
    --manifest "/root/autodl-tmp/twl_p0/data/${SPLIT}/manifest.jsonl" \
    --limit 40 --tail-silence-sec 12.0 \
    --out-dir "/dev/shm/p1c_eval/${SPLIT}"
  mkdir -p "$OUT_ROOT/best_generalization/${SPLIT}"
  cp -r "/dev/shm/p1c_eval/${SPLIT}/stats" "$OUT_ROOT/best_generalization/${SPLIT}/"
  python - <<PY
import json
from pathlib import Path
sd = Path("$OUT_ROOT/best_generalization/${SPLIT}/stats")
with Path("$OUT_ROOT/best_generalization/${SPLIT}/asr.jsonl").open("w") as fw:
    for js in sorted(sd.glob("*.json")):
        d = json.loads(js.read_text())
        fw.write(json.dumps({"id": d["id"], "text": d["text_preview"]}, ensure_ascii=False) + "\n")
PY
  python -m twl.eval.run_eval \
    --data "/root/autodl-tmp/twl_p0/data/${SPLIT}" \
    --outputs "/dev/shm/p1c_eval/${SPLIT}/wav" \
    --transcripts "$OUT_ROOT/best_generalization/${SPLIT}/asr.jsonl" \
    --out "$OUT_ROOT/best_generalization/${SPLIT}/metrics.json"
done

echo "=== [5/5] Pack Lightweight Bundle & Clean /dev/shm ==="
cd /root/autodl-tmp/twl_p1c
tar -czf p1c_results_bundle.tar.gz --exclude='*.safetensors' runs/
rm -rf /dev/shm/p1c_* /dev/shm/p1b_*
ls -lh /root/autodl-tmp/twl_p1c/p1c_results_bundle.tar.gz
date
