# experiments

实验代码与配置。数据、音频、权重、训练输出放在各目录下的 `data/` 与 `runs/`，已被 `.gitignore` 排除。

```
experiments/
  pyproject.toml   依赖只有 numpy；可选 extras：asr（faster-whisper）、vad（silero）、dev（pytest）
  twl/             横切管线（与基座无关）
    script.py        对话剧本：轮次 / 相对时间锚点 / 事件（可答点、注入）/ 思考文本
    audio.py         16-bit wav 读写（标准库 wave）
    gate.py          两因子开口门离线拟合与 Pareto 扫描（initiative 方向 w_f + 对偶牛顿逻辑回归 w_c，纯 NumPy）
    data/
      tts.py           TTS 接口：ToneTTS（单测）、CosyVoice3DashScopeTTS（原生词时间戳）、CosyVoice3LocalTTS（Fun-CosyVoice3-0.5B）
      compose.py       剧本 → 双声道 wav（左 = 模型，右 = 用户）+ moshi-finetune 对齐 json + `twl` 扩展元数据
      spoken_reasoning.py  Spoken GSM8K 剧本：问句后置 / 前置布局、可答点、RUBATO 填充语占位布局、注入变体（LLM）
      build.py         命令行：jsonl → 样本 + manifest.jsonl + scripts.jsonl
    eval/
      vad.py           能量 VAD（默认）/ Silero（可选）
      timing.py        开口延迟、PRR、TOR、onset MAE、RFES 近似
      answer.py        数值答案抽取、OpenAI 兼容 LLM judge
      asr.py           faster-whisper 懒加载包装
      run_eval.py      命令行：模型输出 wav + 合成元数据 → metrics.json
  tests/           端到端单测（合成 → 评测）
  phase0/          零训练探针运行手册（PersonaPlex，需 GPU）
  phase1/ phase2/ phase3/ configs/   待建
```

## 用法

```bash
cd experiments
# 单测（本机全局 pytest 有坏插件时加环境变量）
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q

# 合成：GSM8K 格式 jsonl（{"id","question","answer"}）→ 双声道样本
python3 -m twl.data.build --input items.jsonl --out data/sgsm8k_eval --role eval --layout question_first --tts tone
python3 -m twl.data.build --input items.jsonl --out data/sgsm8k_train --role train --style filler_think --tts tone

# 评测：模型输出（单声道或双声道）放在 runs/<name>/wav/<id>.wav
python3 -m twl.eval.run_eval --data data/sgsm8k_eval --outputs runs/<name>/wav \
    --transcripts runs/<name>/asr.jsonl --out runs/<name>/metrics.json
```

## 数据约定

- 每个样本：`<id>.wav`（双声道，24 kHz，左 = 模型、右 = 用户）+ `<id>.json`：
  - `alignments`：`[[词, [起, 止], "SPEAKER_MAIN"], ...]`，只含模型的发声词与思考词（moshi-finetune 直接读取）；
  - `twl`：扩展元数据——各轮起止、`user_start` / `user_end`、`events`（可答点、注入点，绝对秒）、`pauses`（用户停顿区间，用于 TOR）、`user_alignments`、`think_alignments`、原始剧本。
- `manifest.jsonl`：`{"path": "data_stereo/<id>.wav", "duration": 秒}`（moshi-finetune 格式）。

## 已知局限

- ToneTTS 只用于测试时间轴；真实 TTS（Qwen3-TTS / CosyVoice2 / 商业 API）待选型后接入 `data/tts.py`。
- 可答点默认用「最后一句含数字的句子」启发式，正式数据需 LLM 标注 + 抽检。
- 英文复合数词（seventy two）只取首词，ASR 侧建议开启数字规范化。
