# experiments

实验代码与配置。规划的布局：

```
experiments/
  eval/        评测管线（Whisper 转写 + LLM judge + VAD 延迟）、基准适配器
  data/        数据构造脚本（双通道对齐、TTS 合成、中途信息注入集）；产物不入库
  phase0/      RetroThinker 复现 + 放置策略变体
  phase1/      两因子开口门
  phase2/      潜化与帧内循环（含 training-free looped 免费实验）
  phase3/      修正动力学
  configs/     训练与评测配置
```

数据、音频、权重、训练输出放在各目录下的 `data/` 与 `runs/`，已被 `.gitignore` 排除。
