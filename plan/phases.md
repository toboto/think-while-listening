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

## Phase 0 · 零训练探针（冻结 PersonaPlex，单卡推理，已完成 2026-12-01，见 `docs/07-phase0-results-2026-12-01.md`）

- [x] 环境：PersonaPlex 推理（HF 许可）、每帧计时钩子、隐状态抽取钩子
  - 完成 2026-12-01：已在 AutoDL RTX 4090D 上跑通 `Fun-CosyVoice3-0.5B` 合成与冻结 `PersonaPlex-7B` 探针全链路（含 CUDA Graph 静态隐状态钩子、RMS 静音判据 `0.008` 与尾部静音扩展）；剩余账户余额 `￥41.45`、实例已关机停费。
- [x] 基线体检：Spoken GSM8K（`question_last` 40 题 / `question_first` 80 题）与自建可控算术基准 `Spoken-M1`（60 题）上的零点表现
  - 完成 2026-12-01：GSM8K 原生准确率仅 `2.5%`（`question_last`, `PRR=0.80`）~ `3.75%`（`question_first`, `PRR=0.9625`）；`Spoken-M1` 全量 60 题准确率 `36.67%`（22/60，`delayed_easy=70%`），存在显著早于可答点的抢答（`PRR=0.6833`、`TOR=0.9875`）；FDB / LateIntent-Bench / FD-LHB 留待 Phase 1 对照补测。
- [x] 帧预算实测：时序 / 深度 Transformer 每帧耗时与余量（RTX 4090D）
  - 完成 2026-12-01：5 题串联（1505 帧）主干 p95 `26.44 ms`、Depformer p95 `9.37 ms`、听帧整步 p95 `41.79 ms`（余量 `38.21 ms`）；静态 CUDA Graph 捕获 `k=1..4` 全成功，整步听帧 p95 为 `42.39 / 55.50 / 69.28 / 81.71 ms`，**80 ms 帧预算内实测上限确认为 $k_{\max}=3$**（余量 `+10.72 ms`）。
- [x] 免费循环：听帧重复中段 block `[8, 24)`，k = 1、2、3；每帧耗时、行为漂移与准确率 → **证明不可无训直接循环**
  - 完成 2026-12-01：`Spoken-M1` 前 30 题配对（10+10+10）上，虽 `immediate_easy` 准确率随 $k$ 升至 `30% -> 40% -> 50%`，但无训回退诱发第 0 帧 `"Hey, let me know if you..."` 寒暄吸引子，导致总 `PRR` 升至 `1.00`、`delayed_easy` 从 `70%` 跌至 `20%~30%`；工程上同时证明动态模式若退出主干 Graph 会增加 `16~22 ms` 开销，Phase 2 需采用多静态 CUDA Graph 按帧分派。
- [x] 话权因子 f：复现 initiative vector（2610.20763）读出，检验 800 ms 预判
  - 完成 2026-12-01：5 折 OOF ROC-AUC 在第 **28** 层达峰——`Spoken-M1` **`0.9174`**、GSM8K **`0.8832`**。
- [x] 置信度因子 c：逐层失败探针（2611.01639 做法）与可答就绪探针，找最佳层
  - 完成 2026-12-01：`Spoken-M1` 上 `c_competence`（`user_end` 预测对错）在顶层第 **31** 层达 **`0.7835`**，`c_readiness`（可答前停顿 vs 终点正确）在第 **31** 层达 **`0.9188`**（GSM8K 仅 `3/80` 正例故能力探针 `0.4719`、就绪探针第 22 层 `0.8625`）。
- [x] 离线组合门 σ(a·c + b·f − θ) vs 仅 f / 仅 c / 原生开口：Pareto、PRR、TOR
  - 完成 2026-12-01：离线无约束从 `user_start` 起扫暴露出 $t=0$ 分布外误触发（`only_c` 全在首帧误触发 `PRR=1.0`, `joint` 最低 `PRR=0.9831`, `only_f` 最好 `PRR=0.7667`、`accuracy=0.0833`），且原始轨迹已被抢答污染；**确立进入 Phase 1 在线静音闭环 + LoRA 训练的必要性**。
- 产出：已完成 `docs/07-phase0-results-2026-12-01.md`；`k_max=3`、L28/L31 探针高可分性与零训练门控/循环的边界均获实证。
- 判据复盘：`k <= 3` 时静态 Graph 下每帧仍在 80 ms 内（`69.28 ms`）获全面证实；「离线门控降 PRR」未能在自由抢答轨迹上通过静态阈值实现，须在 Phase 1 通过在线抑抢答监督闭环兑现。

## Phase 1 · 最小显式基线 + 门的训练（1 × 24 GB RTX 4090，Phase 1A/1B/1C 已完成 2026-12-18，见 `docs/09`–`docs/11`）

- [x] 确认 moshi-finetune 加载 PersonaPlex 权重与语音 / 文本提示的兼容性（已完成 2026-12-07，见 `docs/09-phase1a-results-2026-12-07.md`）
  - 完成 2026-12-07：已在 AutoDL RTX 4090（24 GB）跑通 [lora_adapter.py](../experiments/phase1/lora_adapter.py) + [train_sft.py](../experiments/phase1/train_sft.py)，修复 `_LORA_LINEAR_CLS` 单例、`ActivationGating` `.weight` 兼容、尾部 `NaN` logits 切片、`float32` LoRA 参数与离线 Mimi 预编码（`rank=32` 峰值 `19.53 GB`，`~3.9 s/step`），导出 `merged_model.safetensors` 零修改回载原版 `personaplex_probe.py` 保持 `p95=38.1 ms`；仅消费 `￥9.11`（余额 `￥532.34`）。
- [x] 显式基线：RUBATO 填充语占位布局（思考写文本流、先说占位话）单阶段 SFT（已完成 2026-12-07，见 `docs/09-phase1a-results-2026-12-07.md`）
  - 完成 2026-12-07：基于 800 条均衡训练集比较 v1 (`s/r=0.0625`) 与 v2 (`s/r=1.0`, `w_pad=1.0`, `w_cb0=25.0`)；`filler_think_seq_v2` 在 `Spoken-M1` 60 题取得 **`48.33%`（29/60）**（Phase 0 基线 `36.67%`；开口样本内 **`80.6%`**, `29/36`）、`immediate_easy=75.0%`、`delayed_hard=35.0%`（×7）、**`PRR=0.0000`**、`TOR=0.0875`、中位延迟 **`+0.36 s`**；同超参 `answer_only_v2` 崩坍至 `0.00%`（证明显式顺序 CoT 脚手架不可或缺），遗留短板为 `40%` 延迟题过度保守静默（留待 Phase 1B `DuplexPO` 解决）。
- [x] 变体：用户结束即截断、剩余转先开口（CT 式零延迟放置，已完成 Phase 1A 消融对照 2026-12-07）
  - 完成 2026-12-07：`p1a_ct_zero_latency` 将短 CoT 塞入未说完听窗期，虽让 `immediate_easy` 升至 `40.0%`，但诱发 `delayed_hard` `100%` 抢话（`Acc=0.0%`，总 `Acc=36.67%`、`PRR=0.6667`），证实未说完听窗内不能随意放出非空内部文本流。
- [x] 门的三种训练：冻结读出拟合 / SFT 时机头 / RL（DuplexPO 包 FCDR + Window Likelihood 目标 + 混合温度起声窄窗 GRPO）
  - Phase 1A 进展 2026-12-07：**重校准在线双因子门**（[online_gate.py](../experiments/phase1/online_gate.py)）已完成 5 折交叉验证：`filler_think_seq_v2` 的 L28 话权 $f_t$ AUROC 跃升至 **`0.9477`**（vs Phase 0 `0.9174`）；`OnlineTwoFactorGate(lock=True, consec=2)` 将 `v2` 主动开口率拉升至 **`66.67%`**（`Acc=45.00%`, `PRR=0.075`, `TOR=0.125`, `lat_p50=+0.18 s`），并在 Phase 0 基座状态上把 `PRR` 从 `0.9667` 压至 `0.0455`（`consec=1`）。
  - Phase 1B 进展 2026-12-16（见 `docs/10-phase1b-results-2026-12-16.md`，消费 `￥7.49`，账户余额 `￥524.84`）：已在单卡 RTX 4090 上打通 `forward_train_with_prefix`（102 帧系统提示与 `LMGen.step` 仅 `0.0703~0.1250` 1-ULP 误差）及子进程 CUDA Graph + 零额外显存 `ref_lora_sd` 切换的 `DuplexPO` GRPO 闭环（峰值 `19.47 GB`）；实测揭示直接前缀 SFT（`p1b_prefix_sft`：`0/60` 贪心沉默）与标准 GRPO 负优势（`v1`：`resp 1.0 -> 0.0703 -> 0.0078`）会触发静默坍塌；补丁 `--no-penalize-spoken-wrong` + `kl_beta=0.20` 的 `p1b_duplexpo_v2` 消除训练坍塌（R1→R2：`resp 0.9896 -> 0.8958`, `pause_fa 0.2794 -> 0.2432`），但受少量 `miss` vs `38` 个停顿负梯度不对称影响，`r2` 贪心开口率落回 `30.0%`（`Acc=21.67%`, `PRR=0.000`）。
  - Phase 1C 完成 2026-12-18（见 `docs/11-phase1c-results-2026-12-18.md`，仅消费 `￥3.85 <= ￥4.20`，账户余额 `￥520.99`）：① **LoRA `0.75x` 融合增益校准（`tier1_scale24`）** 在零额外训练下将 `Spoken-M1` 开口率推至 **`93.33%`（56/60）**、总准确率推至 **`66.67%`（40/60，`delayed_easy=90.0%`, `delayed_hard=70.0%`）**、中位延迟 **`+0.16 s`**、`PRR=0.1250`；② **混合温度贪心锚点 + 32 帧起声窄窗 `DuplexPO v3`（`tier3_duplexpo_v3`）** 在严格保持 **`PRR=0.0000`** 下将贪心开口率从 `60.00%` 推升至 **`75.00%`**（`delayed_hard` 准确率 `35.0% → 50.0%`，`Latency_p50=+0.34 s`）；③ 零延迟因果唤醒器 `CausalWakeupController`（`p95=39.03 ms`）与 `user_end` 后静音声道降权 SFT 均保持 `PRR=0.0000` 并完成边界标定。
- [x] 指标：Pareto + TOR + PRR + onset MAE + RFES；跨分布 `Spoken-GSM8K` 泛化验证（外部 FDB / LateIntent-Bench 留作横向扩展）
  - 完成 2026-12-18：已在 `Spoken-M1` 上建立「严格零抢话（`PRR=0.0000, resp=75.00%, Acc=46.67%~48.33%`）$\leftrightarrow$ 高覆盖高智商（`PRR=0.1250, resp=93.33%, Acc=66.67%`）」完整 Pareto 曲线；并在 OOD `Spoken-GSM8K`（`question_last` 40 题）上验证零样本话轮迁移：**`PRR` 从 Phase 0 的 `0.8000` 降至 `0.0000`、`TOR=0.0000`、`Latency_p50=+0.26 s`**（`Acc=0.00%`，确立 Phase 2 多步潜循环推理目标）。
- [ ] 子实验（低成本，可选后移）：冻结 thinker 只训 0.5B think-aloud 读出头 + 两个投影层（2609.26488 附录 A 管线）；指标 L_sil / L_oh / 改口率
- 成功判据复盘：**已达成**——`tier1_scale24` 在 **`+0.16 s`** 中位延迟下取得 **`66.67%`** 总准确率（较基座 `+30.00 pt`、`resp=93.33%`），`tier3_duplexpo_v3` 在 **`+0.34 s`** 延迟与 **`PRR=0.0000`** 零抢话下取得 **`75.00%`** 开口覆盖率与 `50.0%` `delayed_hard` 准确率。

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
