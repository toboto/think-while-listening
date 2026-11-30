# 分阶段实验计划

> **2026-11-25 修订（v2）**：依据 `docs/05-arxiv-update-2026-11-25.md` 与 `docs/06-route-final-2026-11-25.md` 重排。核心命题不变；新 Phase 0 改为「零训练探针」，原 RetroThinker 三阶段复现瘦身为最小显式基线并后移，RL 工具换为 DuplexPO 官方包 + Window Likelihood。9 月版（v1）见 git 历史（commit ea4f6be）。标「待确认」的项需用户拍板。

详细依据见 `docs/blueprint/research-blueprint.html` 第五节与 `docs/06-route-final-2026-11-25.md`。每项完成后勾掉并在其后写一行结果与日期。

## 横切工作（从第一天开始）

- [ ] 评测集：FDB v1 / v1.5、DuplexAct-Bench（中英）、InteractionBench、FD-LHB（长会话）、LateIntent-Bench（PRR）、Spoken GSM8K + BIG-Bench Audio（TTS 合成，RUBATO 口径）；FDB v3 可选；中文电话域集推迟到应用迁移
- [ ] 双通道时间对齐数据管线：剧本 → TTS → 双声道 wav（左 = 模型，右 = 用户）+ moshi-finetune 兼容 `alignments` json + jsonl manifest；扩展元数据（可答点、注入事件、思考文本）放在 `twl` 键下
  - 进度 2026-11-26：骨架与 CosyVoice 3 适配器（DashScope 原生词时间戳 + 本地 Fun-CosyVoice3-0.5B 两种模式）均已完成（`experiments/twl/data/`）；待跑首批真实语音样本后勾选
- [ ] 评测管线：VAD 测延迟（用户语音结束 → 模型音频起始）+ PRR / TOR / onset MAE / RFES；ASR（与 FDB 一致用 Parakeet 或 faster-whisper）+ 数值答案抽取 / LLM judge
  - 进度 2026-11-26：时机指标、答案抽取、judge 接口、CLI 完成（`experiments/twl/eval/`）；待在真实模型输出上校验 VAD 阈值
- [ ] Spoken GSM8K 剧本生成：问句后置 / 问句前置两种布局 + 可答点标注 + 注入变体改写模板
  - 进度 2026-11-30：两种布局、RUBATO 填充语占位布局、注入变体已完成，并用 `qwen3.8-flash` 完成 Phase 0 首批 200 题（100 易 + 100 难）的最小充分句集合 `required_sentences` 标注（`gsm8k_p0_200_annotated.jsonl`，74/200 题检出冗余/干扰句）；上卡一键脚本见 `experiments/phase0/autodl_run_p0.sh`
- [ ] 可观测 readout 方案：线性探针 + Calibrated Latent Reader（2611.32143）；显式侧参照 Think Aloud（2609.26488）读出头

## Phase 0 · 零训练探针（冻结 PersonaPlex，单卡推理，2–3 周）

- [ ] 环境：PersonaPlex 推理（HF 许可）、每帧计时钩子、隐状态抽取钩子
  - 进度 2026-11-26：已对齐 `NVIDIA/personaplex` 源码写出 `experiments/phase0/personaplex_probe.py`（含 `timing` / KV 原位回退 `loop` / 去 CUDA-Graph `extract` 三子命令）及本机纯 NumPy 拟合库 `experiments/twl/gate.py`；待租 24GB+ GPU（如 AutoDL 4090/A800）实跑
- [ ] 基线体检：FDB v1 / v1.5、LateIntent-Bench、FD-LHB 上的现状（零点）
- [ ] 帧预算实测：时序 / 深度 Transformer 每帧耗时与余量（目标卡）
- [ ] 免费循环：听帧重复中段 block，k = 1、2、3；每帧耗时、FDB 行为漂移、Spoken GSM8K 准确率 → **帧预算内 k 上限**
- [ ] 话权因子 f：复现 initiative vector（2610.20763）读出，检验 800 ms 预判
- [ ] 置信度因子 c：逐层失败探针（2611.01639 做法），找最佳层
- [ ] 离线组合门 σ(a·c + b·f − θ) vs 仅 f / 仅 c / ζ 阈值 / 原生开口：Pareto、PRR、TOR
- 产出：k 上限 + 两因子门的离线证据（可独立成短文）
- 成功判据：k ≥ 2 时每帧仍在 80 ms 内；组合门在相同 PRR 下延迟低于任一单因子

## Phase 1 · 最小显式基线 + 门的训练（1 × 80 GB，4–6 周）

- [ ] 确认 moshi-finetune 加载 PersonaPlex 权重与语音 / 文本提示的兼容性（待确认）
- [ ] 显式基线：RUBATO 填充语占位布局（思考写文本流、先说占位话）单阶段 SFT
- [ ] 变体：用户结束即截断、剩余转先开口（CT 式零延迟放置）
- [ ] 门的三种训练：冻结读出拟合 / SFT 时机头 / RL（DuplexPO 包 FCDR + Window Likelihood 目标 + HiPLEX pad/epad/con 分解）
- [ ] 指标：Pareto + TOR + PRR + onset MAE + RFES；外部参照 RUBATO、StepAudio 3「实时 vs 深思 2.6 分」
- [ ] 子实验（低成本）：冻结 thinker 只训 0.5B think-aloud 读出头 + 两个投影层（2609.26488 附录 A 管线）；指标 L_sil / L_oh / 改口率
- 成功判据：潜继续或显式截断在 ≤ 1 秒延迟下不劣于显式不截断的准确率

## Phase 2 · 潜化与帧内循环（6–8 周）

- [ ] 第二基座定选（已确认在 Phase 0 结束后再定）：NemotronLabs VoiceChat 11B（NeMo，FLAIR 同栈）或冻结 LLM thinker–talker 配方（2611.14774）
- [ ] 潜段用 FLAIR 式非因果专家后验监督；显式段用采样对齐——两种监督各管一段
- [ ] 循环训练：循环数 {2,3,4} 采样（下界 ≥ 2）、学习式退出门 + 自适应 horizon、随机深度训练
- [ ] 停机门与开口门共享置信度 c；听时多循环、说时少循环
- [ ] 对照：ReFrame 式「余量花在检索」、LoopSLM / AURAL 式半双工潜推理
- [ ] 产出：思考深度—延迟曲线；潜 + 短显式验证段的准确率；两个骨干上的结论一致性

## Phase 3 · 修正动力学（4–6 周）

- [ ] 中途注入配对集（共享前缀 + 新信息 / 反向信息两种续接，借 LateIntent-Bench 设计）；「已说出的进度话被否定」子集，指标改口率 / 说错未改率
- [ ] 潜状态更新量探针与专家后验距离；修正成功率 / 冗余率 / 修正延迟
- [ ] 忠实性：删除潜状态 + 替换潜状态两种因果检验（2610.21182）
- [ ] 对比显式 `[✘]` 修正（RetroThinker 配方）、潜更新、DiffuPlex 式「只改未播部分」
- [ ] 产出：修正是否在潜空间原生发生的实证；可公开的修正基准

## 可选

- [ ] 中文迁移：D2（Qwen3-Omni-D2）或 MultiTalk 双语模型（代码 / 权重待确认）上重做 Phase 0 探针
- [ ] 具身迁移：Latent-IM 侧车在冻结 Qwen3-Omni 上做动作通道雏形；客服迁移：中文电话域集 + 三路工具路由；工程侧借 Jarvis「任务版本号 + 播报前复核」与 Heartbeat「输入更新不打断进行中调用」
