#!/usr/bin/env bash
# AutoDL (RTX 4090 24GB / A800 80GB) 一键执行 Phase 0 全部 GPU 侧工作：
#   1. 安装依赖（PersonaPlex + 开源 Fun-CosyVoice3-0.5B + faster-whisper，国内镜像加速）
#   2. 用 Fun-CosyVoice3-0.5B 合成 Spoken GSM8K 200题 × 双布局 = 400 条双声道 wav + 词级时间戳
#   3. 跑 PersonaPlex 单帧预算实测（timing）
#   4. 跑 k=1, 2, 3 听帧免费循环对照（loop）+ faster-whisper 转写
#   5. 跑 5 个候选层残差流抽取（extract）并打包 p0_bundle.tar.gz 供拷回 Mac 本机分析
#
# 用法（在 AutoDL 实例终端中，确保已设置 HF_TOKEN）：
#   export HF_TOKEN=hf_xxx
#   bash phase0/autodl_run_p0.sh

set -euo pipefail

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "请先 export HF_TOKEN=hf_xxx（并确保已在 Hugging Face 同意 nvidia/personaplex-7b-v1 许可）"
  exit 1
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
WORK="${AUTODL_TMP:-/root/autodl-tmp}/twl_p0"
EXP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$WORK"

echo "=== [1/5] 安装系统与 Python 依赖 ==="
apt-get update -qq && apt-get install -y -qq libopus-dev ffmpeg
pip install -q -e "$EXP_DIR[asr]" sphn sentencepiece huggingface_hub modelscope

if [[ ! -d "$WORK/personaplex" ]]; then
  git clone --depth 1 https://github.com/NVIDIA/personaplex.git "$WORK/personaplex"
  pip install -q "$WORK/personaplex/moshi"
fi

if [[ ! -d "$WORK/CosyVoice" ]]; then
  git clone --depth 1 --recursive https://github.com/FunAudioLLM/CosyVoice.git "$WORK/CosyVoice"
  pip install -q -r "$WORK/CosyVoice/requirements.txt"
fi
export PYTHONPATH="$WORK/CosyVoice:$WORK/CosyVoice/third_party/Matcha-TTS:${PYTHONPATH:-}"

COSY_DIR="$WORK/pretrained_models/Fun-CosyVoice3-0.5B"
if [[ ! -d "$COSY_DIR" ]]; then
  python3 -c "from modelscope import snapshot_download; snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='$COSY_DIR')"
fi

echo "=== [2/5] 用 Fun-CosyVoice3-0.5B 合成 Spoken GSM8K 双布局评测集 ==="
SRC_JSONL="$EXP_DIR/data/raw/gsm8k_p0_200_annotated.jsonl"
[[ -f "$SRC_JSONL" ]] || SRC_JSONL="$EXP_DIR/data/raw/gsm8k_p0_200.jsonl"
if [[ ! -f "$SRC_JSONL" ]]; then
  echo "未检测到本机同步的 gsm8k_p0_200_annotated.jsonl，自动拉取 GSM8K 测试集抽样（建议用 rsync 把本机 experiments/data/raw/ 同步上来以保留 LLM 可答句标注）"
  mkdir -p "$EXP_DIR/data/raw"
  curl -sSL "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl" -o "$EXP_DIR/data/raw/gsm8k_test.jsonl"
  python3 -c '
import json, random
rows = [dict(json.loads(l), id=f"gsm8k_{i:04d}") for i, l in enumerate(open("'"$EXP_DIR"'/data/raw/gsm8k_test.jsonl"))]
for r in rows: r["n_steps"] = len([s for s in r["answer"].partition("####")[0].strip().splitlines() if s.strip()])
rng = random.Random(42)
sub = sorted(rng.sample([r for r in rows if r["n_steps"] <= 2], 100) + rng.sample([r for r in rows if r["n_steps"] >= 4], 100), key=lambda r: r["id"])
open("'"$EXP_DIR"'/data/raw/gsm8k_p0_200.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in sub)
'
  SRC_JSONL="$EXP_DIR/data/raw/gsm8k_p0_200.jsonl"
fi
PROMPT_WAV="$WORK/CosyVoice/asset/zero_shot_prompt.wav"
PROMPT_TXT="希望你以后能够做的比我还好呦。"

cd "$EXP_DIR"
for LAYOUT in question_last question_first; do
  OUT_DATA="$WORK/data/sgsm8k_${LAYOUT}"
  if [[ ! -f "$OUT_DATA/manifest.jsonl" ]]; then
    python3 -m twl.data.build \
      --input "$SRC_JSONL" \
      --out "$OUT_DATA" \
      --role eval \
      --layout "$LAYOUT" \
      --tts cosyvoice3 \
      --tts-mode local \
      --cosyvoice-dir "$COSY_DIR" \
      --user-prompt-wav "$PROMPT_WAV" \
      --user-prompt-text "$PROMPT_TXT" \
      --align-whisper
  fi
done

echo "=== [3/5] 实测 PersonaPlex 80ms 帧内预算余量 ==="
SAMPLE_WAV="$(head -n 1 "$WORK/data/sgsm8k_question_first/manifest.jsonl" | python3 -c "import sys,json; print(json.load(sys.stdin)['path'])")"
python3 phase0/personaplex_probe.py timing \
  --input-wav "$WORK/data/sgsm8k_question_first/$SAMPLE_WAV" \
  --out "$WORK/runs/p0_timing.json"

echo "=== [4/5] 抽取 question_first 200 题隐状态（单进程常驻模型，毫秒级切换样本） ==="
python3 phase0/personaplex_probe.py extract \
  --manifest "$WORK/data/sgsm8k_question_first/manifest.jsonl" \
  --layers "8,16,22,28,31" \
  --out-dir "$WORK/runs/states_qfirst"

python3 - <<PY
import json
from pathlib import Path
from twl.eval.asr import transcribe

wav_dir = Path("$WORK/runs/states_qfirst/wav")
asr_out = Path("$WORK/runs/states_qfirst/asr.jsonl")
with asr_out.open("w", encoding="utf-8") as fa:
    for w in sorted(wav_dir.glob("*.wav")):
        tr = transcribe(str(w), model_size="small", device="cuda", language="en", word_timestamps=False)
        fa.write(json.dumps({"id": w.stem, "text": tr["text"]}, ensure_ascii=False) + "\n")
PY

echo "=== [5/5] 听帧免费循环 k=1,2,3 对照（前 50 题单次常驻跑完定 k 上限） ==="
for K in 1 2 3; do
  python3 phase0/personaplex_probe.py loop \
    --k "$K" \
    --manifest "$WORK/data/sgsm8k_question_first/manifest.jsonl" \
    --limit 50 \
    --out-dir "$WORK/runs/loop_k${K}"
  python3 - <<PY
import json
from pathlib import Path
from twl.eval.asr import transcribe

out_dir = Path("$WORK/runs/loop_k${K}")
with (out_dir / "asr.jsonl").open("w", encoding="utf-8") as fa:
    for w in sorted((out_dir / "wav").glob("*.wav")):
        tr = transcribe(str(w), model_size="small", device="cuda", language="en", word_timestamps=False)
        fa.write(json.dumps({"id": w.stem, "text": tr["text"]}, ensure_ascii=False) + "\n")
PY
  python3 -m twl.eval.run_eval \
    --data "$WORK/data/sgsm8k_question_first" \
    --outputs "$WORK/runs/loop_k${K}/wav" \
    --transcripts "$WORK/runs/loop_k${K}/asr.jsonl" \
    --out "$WORK/runs/loop_k${K}/metrics.json"
done

echo "=== 打包回传文件（不含大 wav，仅含元数据 json + 隐状态 npz + 汇总指标） ==="
tar -czf "$WORK/p0_bundle.tar.gz" \
  --exclude='*.wav' \
  -C "$WORK" \
  runs/p0_timing.json \
  runs/loop_k1/metrics.json runs/loop_k1/stats \
  runs/loop_k2/metrics.json runs/loop_k2/stats \
  runs/loop_k3/metrics.json runs/loop_k3/stats \
  runs/states_qfirst \
  data/sgsm8k_question_first

ls -lh "$WORK/p0_bundle.tar.gz"
echo "全部完成！把 $WORK/p0_bundle.tar.gz 拷回 Mac 后即可立刻关机停费。"
