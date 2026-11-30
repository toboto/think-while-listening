# Phase 0 · 零训练探针运行手册（冻结 PersonaPlex）

目标与判据见 `plan/phases.md` Phase 0 与 `docs/06-route-final-2026-11-25.md` §3.1。本阶段不训练，只需一张能跑 PersonaPlex bf16 推理的 GPU（moshi-finetune 资料：bf16 推理约 16 GB；帧计时应在目标部署卡上做）。

## 0. 环境（GPU 机器上）

```bash
git clone https://github.com/NVIDIA/personaplex && cd personaplex
pip install moshi/.            # 需 libopus-dev
export HF_TOKEN=...            # 先在 HF 页面接受 nvidia/personaplex-7b-v1 许可
python -m moshi.offline --voice-prompt NATF2.pt --input-wav assets/test/input_assistant.wav \
  --seed 42424242 --output-wav out.wav --output-text out.json   # 冒烟
```

## 1. 基线体检

- FDB v1 / v1.5：用 Full-Duplex-Bench 仓库 `v1_v1.5/model_inference` 中已有的 PersonaPlex 适配（2026-02 加入）；提示词按 PersonaPlex README（Pause / Backchannel / Turn-taking 用 "You enjoy having a good conversation."，Interruption 用 teacher 角色）。
- LateIntent-Bench（代码「即将发布」，待确认）、FD-LHB（长会话，IAP 对 PersonaPlex 已由系统提示常驻实现，记录现状即可）。
- Spoken GSM8K：`twl.data.build --role eval` 合成（真实 TTS 接入后），`moshi.offline` 逐条跑，`twl.eval.run_eval` 出指标。

## 2. 帧预算实测（已实现：`personaplex_probe.py timing`）

- 包装 `LMGen._streaming_state.graphed_main` 与 `graphed_depth`：CUDA 同步计时时序 Transformer（每帧 1 次）与深度 Transformer（每帧 8 码本），分「听帧」（模型输出 PAD / 静音码本）与「说帧」统计 p50 / p95、帧余量 `80 ms − p95` 及估计可容纳的半栈循环数。
- 命令：`python phase0/personaplex_probe.py timing --input-wav assets/test/input_assistant.wav --out runs/p0_timing.json`

## 3. 免费循环（已实现：`personaplex_probe.py loop`）

- 在听帧（`--listen-only`，默认开启）上把 `lm.transformer.layers[loop_start:loop_end]` 重复执行 k 次（k = 1, 2, 3）。
- KV cache 对齐：每次额外循环前精确回退 `StreamingMultiheadAttention._streaming_state.offset` 与 `kv_cache.end_offset` 1 帧，原位覆写当前帧 KV 槽位而不破坏 RoPE 时钟；先跑 `--k 1` 验证与原版逐位一致，再跑 `--k 2`、`--k 3`。
- 命令：`python phase0/personaplex_probe.py loop --input-wav data/sgsm8k_eval/data_stereo/g1.wav --k 2 --output-wav runs/k2/g1.wav --output-json runs/k2/g1.json`

## 4. c / f 读出与两因子门扫描（GPU 抽取 `personaplex_probe.py extract` + 本机 `twl.gate`）

- GPU 端（关闭 CUDA Graph 捕获防静态张量冻结）：`python phase0/personaplex_probe.py extract --input-wav ... --layers 8,16,22,28,31 --out-npz runs/states/g1.npz`
- 本机 M5 Pro 端（零 GPU 费用）：调用 `twl.gate.fit_initiative_vector`、`twl.gate.fit_failure_probe` 与 `twl.gate.sweep_two_factor_gate` 输出 `joint` / `only_c` / `only_f` 三组 Pareto 前沿及 PRR / TOR。
