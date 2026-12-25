# 研究历程恢复（截至 2026-12-18）

按时间顺序恢复本研究的来龙去脉与每一步的结论，供后续会话快速接手。详细内容以各日期文件与蓝图为准。

## 2026-08-19 · 起点：「做一个模型，而非做一个工程」

客服系统里用工程手段实现了一套对话节奏：ASR 第一个 final 一到就抢跑 LLM，1–1.5 秒观察窗内新 partial 触发 hold（只挂起 TTS、LLM 后台继续跑），第二个 final 由语义一致性小模型判「留用 / 全量重跑」，已播出音频靠历史截断做承诺管理。由此提出：能否把它做成模型——实时生成、动态修订、端到端语音。

调研结论（在对话中交付，未落文档）：
- 这套机制按 2026-06 全双工综述（arXiv 2606.19453）属 **L0 模块级全双工**；L0 在 2026 年仍是活跃路线；卡脖子的是数据覆盖而非架构。
- 最近邻工作：PredGen 2506.15556（输入期投机 + 验证）、SHANKS 2510.06917（边听边想 + 提前调工具）、LTS-VoiceAgent 2601.19952（语义触发 + Thinker/Speaker）、DuplexCascade 2603.09180（微轮次控制 token，8×H100×5h）、DuplexChat 2607.04941（41.5 万小时双轨数据）。
- 当时的三阶段路线：CosyVoice 2 双流 TTS → 文本层「对话节奏控制模型」→ Qwen3-Omni Talker。

## 2026-08-19 ~ 08-21 · 讲义与手册

为第一次做模型准备的背景材料：讲义一《从 Prefill 到全双工》（自回归 / KV cache 三铁律 / 推理模型即输出协议 / 语音模型三架构与全双工帧循环），讲义二《从 Transformer 到全模态》（decoder 层解剖 → GQA/MLA → 混合与稀疏注意力 → MoE → MTP → RLHF/GRPO → 多模态 → Qwen3-Omni 总装），《LLM 部件手册》（词条库）。写作规范四条见 `CLAUDE.md`。

## 2026-09-11 ~ 09-15 · 研究笔记：RetroThinker 线（`docs/01-research-notes-2026-09-15.md`）

以 UT Austin / Meta FAIR 的 RetroThinker（2609.11864）为起点：前作定义问题完整度 ζ 阈值决定何时开始推理；RetroThinker 用 `[✔]/[✘]` 前向自修正、不回滚，三阶段后训练（规则扰动 → 采样对齐 → LengthDPO）。关键数字：相近延迟下 +11 pt、延迟 −30%，但绝对准确率约 35%、延迟 4–10 秒、42% 冗余修正、oracle 验证只把 35% 提到 42%（瓶颈在「改对」）。笔记还整理了：隐式/循环推理的结合思路（每帧更新 + 帧内循环 k 次的隐状态、保留短显式验证段、课程内化、循环次数 DPO）、基座对比（Moshi / PersonaPlex / BayLing-Duplex / DuplexSLA）、硬件与数据四档、分阶段建议。应用场景定位在具身 / 机器人。

## 2026-09-15 · 补充调研与合并分析（`docs/02-merged-analysis-2026-09-15.md`）

补上另一条线——NTU / StepFun / Mila 的三连发：CT-SDLM 2510.05150（听时结构化思考节点，零延迟）→ FLAIR 2603.17837（潜向量逐帧回灌 + ELBO 专家后验 + 时机头，ICML 2026）→ DuplexPO 2607.07148（「何时说」解耦 RL，0.24 秒且智力不降）；旁支 Mind-paced Speaking 2510.09592（双脑）。以及决策策略与架构旁支：wait/think/answer 控制器 2605.27190、SxS 2605.03314、AdaSR 2606.14694、Latent-IM 2607.26928、LWS 2606.07547、COCONUT / Ouro / 循环 Transformer 系列。

合并判断：笔记里的混合方案与 FLAIR 重叠约一半（每帧潜思考、零延迟、时机头已有）；空白 = 帧内深度循环 + 帧预算停机、潜空间修正动力学、置信度 × 话权双因子开口门、显式文本保留量。六条修正：①零延迟放置 ②潜段监督用 FLAIR 专家后验而非 COCONUT 课程 ③修正在潜空间原生 ④开口门两因子 ⑤先做免费循环实验定 k 上限 ⑥评测扩到 DuplexSLA-Bench / FDB-v3 / 自建中途信息注入基准。

## 2026-09-20 · StepAudio 3 量产参照（`docs/03-stepaudio3-2026-09-20.md`）

StepFun 把双脑思路做到 196B/A11B 量产：320ms 块全双工拿到 98.9 分；思考流用宽松投机接受（MTP3）、语音流严格验证；自听；三路工具路由。报告自认未解决：实时模式比深思模式低 2.6 分、Adaptive Thinking 路由只有 59.5% 命中——正是本项目的空白。未见开放权重。

## 2026-09-20 · 研究蓝图（`docs/blueprint/research-blueprint.html`）

把全部材料合成八节：目标与假设、三条研究线的成就地图（时间轴、指标卡、成就清单）、合成点（五部件）、目标模型的一帧工作流（潜状态更新 → 帧内循环 → 置信度 × 话权开口门）、Phase 0–3 路径、基座/数据/算力、风险、名词释义与文献。

## 2026-09-27 · Think Aloud：边想边说（`docs/04-think-aloud-2026-09-27.md`）

Meta SI Labs + 港中深的 2609.26488：Thinker–Talker 上加一个 0.5B 的 think-aloud 模块，读 Thinker 隐状态（投影 3584→896）在推理里程碑处说一句 ≤ 10 词的进度话，推理时用「音频饥饿 / 推理提前完成」两条规则做动态平衡。数字：未遮盖静默 12.82 s → 0.36 s，准确率与串行 CoT 持平（87.6 vs 88.5），发声开销仍 4.34 s。定位为「边想边说」，与 Moshi 的边说边听、2510.07497 的边听边想互补，非全双工、不开源。对本项目：readout 部件有了显式 CoT 上的参照（潜思考上仍空白）；「说出去又改口」没有度量，归入修正线；客服系统可直接借「有内容的首句 + 两条平衡规则」，并用现有填充语功能做论文缺的对照实验。

## 2026-11-25 · 两个月进展追踪与路线定稿（`docs/05-arxiv-update-2026-11-25.md`、`docs/06-route-final-2026-11-25.md`）

arXiv API 检索 2026-09-25 ~ 11-25 共 539 篇，精读约 70 篇。三条空白仍在，但前提被独立证实：听窗有空闲算力（ReFrame、Speculative Listening）；开口门两因子各自可从冻结模型残差流读出——话权 f（initiative vector 2610.20763，Moshi 族含 PersonaPlex）、置信度 c（Local or Escalate 2611.01639）。RetroThinker 原班的 RUBATO（2610.14299）离开 Moshi、给思考流独立时钟，同步单时钟基线在未见速度下跌到 1.7%。半双工语音潜循环已有 LoopSLM / AURAL / AdaLoop。DuplexPO 代码开源；NemotronLabs VoiceChat 11B（FLAIR 同栈）开放权重 + NeMo 训练代码。更正：PersonaPlex 官方仓库只有推理代码。路线调整：新 Phase 0 = 冻结 PersonaPlex 上的零训练探针（帧预算内 k 上限 + c/f 组合门离线证据），显式基线瘦身为 RUBATO 填充语占位布局，RL 换 DuplexPO 包 + Window Likelihood，第二基座候选换为 VoiceChat 或冻结 LLM thinker–talker。

## 2026-12-01 · 阶段零（Phase 0）4090D 实证完成（`docs/07-phase0-results-2026-12-01.md`）

在 AutoDL RTX 4090D 上用冻结 `PersonaPlex-7B` + 本地 `Fun-CosyVoice3-0.5B` 完成全部阶段零探针实验（并补充 60 题平衡可控算术基准 `Spoken-M1`）：
- **帧预算天花板**：静态 CUDA Graph 下，主干中段 16 层循环 $k=1,2,3,4$ 的听帧整步 p95 为 `42.39 / 55.50 / 69.28 / 81.71 ms`，**确证 80 ms 帧预算内上限 $k_{\max}=3$**；同时实测证明不能关闭 `Depformer` Graph（否则飙升至 `153.21 ms`），动态 $k$ 生产实现必须预捕获多静态 CUDA Graph 按帧分派。
- **可控基准与零训练循环诊断**：GSM8K 基线准确率仅 `2.5%~3.75%` 且 `PRR` 高达 `0.80~0.975`；`Spoken-M1`（60 题）原生 `k=1` 准确率达 **`36.67%`**（`delayed_easy=70%`），`k=2,3` 无训循环虽在首句条件全齐子组将准确率推高至 `30% -> 40% -> 50%`，却因残差漂移诱发帧 0 寒暄吸引子致 `PRR=1.00`，证明**必须通过训练适配而非零训练硬循环**。
- **双因子探针与离线诊断**：5 折 OOF 验证中，`Spoken-M1` 话权方向 $f_t$ 在第 28 层达 **`0.9174`**（GSM8K `0.8832`），置信度 $c_{\mathrm{comp}}$ 与可答就绪 $c_{\mathrm{read}}$ 在第 31 层分别达 **`0.7835`** 与 **`0.9188`**；离线无约束硬阈值扫描暴露出首帧 OOD 误触与免费发声污染轨迹的局限，确立 Phase 1 采用 `moshi-finetune` 闭环微调抑抢答的直接路线。

## 2026-12-02 · Phase 1 离线兼容性审计与实验方案定稿（`docs/08-phase1-design-2026-12-02.md`）

零 GPU 费用完成 `kyutai-labs/moshi-finetune`、`NVIDIA/personaplex` 与 `LiYuxin44/DuplexPO_official` 三仓源码级审计，并锁定 Phase 1 数据与训练配方：
- **微调兼容诊断**：PersonaPlex `LMModel` 内置同构 `forward_train`，但缺少 `CheckpointInfo`、`LoRALinear`、`gradient_checkpointing` 及 `condition_provider`，且 `dep_q=16`（含用户侧 8 个声学码本）若直接传入 `compute_loss_with_mask` 会白耗梯度，可通过约 150~200 行适配层（屏蔽 `output.mask[:, 8:]` + 合并权重导出）兼容；发现 `filler_think` 重叠时间线与 `Interleaver(keep_and_shift=False)` 碰撞隐患，制定顺序低速 CoT + 前端系统提示前缀掩码方案。
- **Phase 1 数据与门控接入**：设计 2,400 条合成配方（`Spoken-M1-Train` 1,200 + `Spoken-GSM8K-Train` 800 + 纯听防抢答负样本 400）；敲定 L28/L31 在线重校准探针、SFT 时机头与接入 `DuplexPO_official`（`FCDRConfig` + `torch_batch_loss`，LoRA 学习率约 `1e-4`）的三条递进路径；单卡显存对标 `moshi-finetune` 1×H100 峰值 `39.6 GB`，建议选用单卡 80 GB 并先跑 10 分钟冒烟验证 [待验证]。

## 2026-12-07 · Phase 1A 单卡 4090 SFT 消融与在线双因子门实证（`docs/09-phase1a-results-2026-12-07.md`）

以仅 **`￥9.11`** 算力（AutoDL RTX 4090 24 GB，余额 `￥541.45 -> ￥532.34`）完成 Phase 1A 全部 SFT 对照与重校准在线门控验证：
- **单卡 24 GB 兼容跑通**：修复 `_LORA_LINEAR_CLS` 单例、`ActivationGating` 直接访问 `.weight` 报错、尾部 `NaN` logits 切片、`float32` LoRA 与梯度检查点后，`rank=32` 峰值显存仅 **`19.53 GB`**（`~3.9~4.1 s/step`），合并导出的 `merged_model.safetensors` 零修改回载原版 `personaplex_probe.py` 维持 `p95=38.13 ms`。
- **`filler_think_seq_v2` 零抢话突破与纯答案崩塌对照**：在修复 LoRA 有效缩放（`s/r: 0.0625 -> 1.0`）与平衡静音损失（`w_pad=1.0, w_cb0=25.0`）的相同 350 步预算下，`p1a_filler_think_seq_v2` 在 `Spoken-M1` 60 题取得 **`Acc=48.33%`**（开口样本内 **`80.6%`**, `immediate_easy=75.0%`, `delayed_hard=35.0%`）、**`PRR=0.0000`**（60 题零抢话）、`TOR=0.0875`、中位延迟 `+0.36 s`；而同超参去掉 CoT 的 `answer_only_v2` 准确率直接崩坍至 `0.00%`，`ct_zero_latency` 在听窗提前插思考词导致 `delayed_hard` `PRR=1.00, Acc=0.0%`。
- **表征锐化与在线门闭环**：SFT 后 L28 话权方向 $f_t$ 5 折 AUROC 从 `0.9174` 升至 **`0.9477`**；重校准 `OnlineTwoFactorGate(lock=True, consec=2)` 在严格 OOF 阈值下把 `v2` 开口覆盖率从 `60.0%` 推至 **`66.67%`**（`Acc=45.0%`, `PRR=0.075`, `lat_p50=+0.18 s`），并在 Phase 0 基座上把 `PRR` 从 `0.9667` 压低至 `0.0455`（`consec=1`）。
- **下步切入 Phase 1B**：`filler_think_seq_v2` 仍有 `40%` 延迟样本因静态静音权重过重而保持全静默超时（`response_rate=60%`），待接入 102 帧系统提示前缀掩码 + `DuplexPO` 回合窗口强化学习补全响应覆盖。

## 2026-12-16 · Phase 1B `DuplexPO` GRPO 闭环跑通与静默坍塌边界实证（`docs/10-phase1b-results-2026-12-16.md`）

以 `￥7.49` 算力（AutoDL RTX 4090 24 GB，总可用余额 `￥532.34 -> ￥524.84`，双实例确认关机）完成单卡前缀对齐前向、两区段防静默 SFT 与两版 `DuplexPO` GRPO 实验：
- **精度对齐与单卡 RL 工程跑通**：`forward_train_with_prefix` 与流式 `LMGen.step` 前 6 步文本 logits 最大绝对差仅 `0.0703~0.1250`（1 个 `bfloat16` ULP）；`train_duplexpo.py` 以子进程 CUDA Graph（`p95 <= 38.02 ms`）采样 + 主进程 CPU 零额外显存切换参考 LoRA 跑通单卡 7B GRPO（峰值显存 `19.17~19.47 GB`）。
- **静默坍塌机制定量定位与局部止血**：直接带前缀从零微调 `p1b_prefix_sft` 受 `audio_loss=0.390` vs `text_loss=0.0297` 的 13:1 静音主导而在贪心下坍塌为 `0/60`（提高温度至 `0.8` 仍能吐出正确 CoT）；无前缀续训 `p1b_v2_wakeup_sft` 仅达 `resp=50%~53.3% / Acc=36.67%`；标准 GRPO v1（`temp=0.8`）因 `0` 次 `miss` 与 `85/192` 停顿抢答 + `93/128` 错答负优势迅速坍塌（R1→R3：`resp 1.0 -> 0.0703 -> 0.0078`）；加入 `--no-penalize-spoken-wrong`、`temp=0.5` 与 `kl_beta=0.20` 的 v2 成功消除训练崩盘（R1→R2：`resp 0.9896 -> 0.8958`, `pause_fa 0.2794 -> 0.2432`, `kl_loss=0.0039`），但因首轮仅 `1/96` 次 `miss` 不足以抵消 `38/136` 个停顿负优势，其 `r2` 贪心评测回落为 `resp=30.0% / Acc=21.67% / PRR=0.000`。

## 2026-12-18 · Phase 1C 延迟静默唤醒突破、混合温度 `DuplexPO v3` 与 `Spoken-GSM8K` 泛化收官（`docs/11-phase1c-results-2026-12-18.md`）

在严格单次预算上限 `<= ￥4.20` 与平台定时关机（`01:10:00 CST`）兜底下，仅花 **`￥3.85`**（AutoDL RTX 4090 24 GB，可用余额 `￥524.84 -> ￥520.99`，双实例核验 `已关机` 且停止计费）完成 Phase 1 收官实验：
- **Tier 1B 零训练 LoRA `0.75x` 融合增益校准（`scale=24.0`，★ 最高准确率与覆盖率）**：将 `p1a_filler_think_seq_v2` 融合缩放从 `32.0` 调至 `24.0`（$\alpha=s/r=0.75$），在 `Spoken-M1` 60 题（`k=1` 贪心）上将 **`response_rate` 从 `60.00%` 推升至 `93.33%`（56/60）**、**总准确率从 `48.33%` 推升至 `66.67%`（40/60，较 Phase 0 `+30.00 pt`，开口内条件准确率 `71.4%`）**、中位延迟缩短至 **`+0.16 s`**，`PRR = 0.1250`（较 Phase 0 `0.6833` 降 `81.7%`）；其中 **`delayed_easy` 达 `90.0%`（18/20）**、**`delayed_hard` 达 `70.0%`（14/20，Phase 0 的 14 倍）**，证明 `p1a_v2` 的低秩子空间已完整内化延迟算术推理，40% 沉默仅源于满增益下的起声阈值过阻尼。
- **Tier 3 混合温度贪心锚点 + 起声窄窗 `DuplexPO v3`（★ 最优零抢话 RL）**：采用 `--group-temps "0.0,0.35,0.6,0.85"` + `--turn-max-frames 32` + `--pause-loss-weight 0.25` 跑 1 轮 `16×4`（`563.99 s`，峰值 `18.91 GB`），自然产生 `9/64` 条真贪心 `miss` 对比锚点，`pause_fa_rate = 0.0`、`kl_loss = 0.0006`；在 `scale=32.0` 贪心评测下**严格维持 `PRR = 0.0000`**，同时**将贪心 `response_rate` 从 `60.00%` 提升至 `75.00%`（`+15.00 pt`）**、`delayed_hard` 准确率从 `35.0%` 提升至 **`50.0%`**（开口率 `80.0%`）、中位延迟 `+0.34 s`，攻克了 Phase 1B 的 RL 贪心退化问题。
- **Tier 1A / Tier 2 定量边界与 `Spoken-GSM8K` OOD 话轮迁移**：Tier 1A 严格因果双因子控制器（`step p95=39.03 ms`）保持 `PRR=0.0000` 并使 `delayed_hard` 升至 `40.0%`，同时测出深静默帧 `pad=3` 对数几率裕度 `> 12.0`；Tier 2 `user_end` 后静音声道降权 SFT（`51.67% / 36.67% / PRR=0.0000`）证实离线交叉熵无法替代在线起声探索。将 `tier1_scale24` 零样本评测于多句应用题 `Spoken-GSM8K`（`question_last` 40 题），**`PRR` 从 Phase 0 的 `0.8000` 降至 `0.0000`、`TOR = 0.0000`、`Latency_p50 = +0.26 s`**（`Acc = 0.00%` vs 基座 `2.50%`），确证话轮控制已实现跨分布泛化，而多步应用题推理需由 Phase 2 帧内潜循环（$k \in \{1,2,3\}$）解决。

## 当前结论

- **Phase 0 + Phase 1 已全部实证收官**：单卡 RTX 4090（累计 Phase 1 总算力仅 `￥20.45`）已在 `PersonaPlex-7B` 上构建出两条互补帕累托工作点——**高覆盖高智商点 `tier1_scale24`（`Acc=66.67%`, `resp=93.33%`, `del_easy=90.0%`, `del_hard=70.0%`, `Latency_p50=+0.16 s`, `PRR=0.1250`）** 与 **严格零抢话 RL 点 `tier3_duplexpo_v3`（`PRR=0.0000`, `resp=75.00%`, `Acc=46.67%`, `del_hard=50.0%`, `Latency_p50=+0.34 s`）**，并在未见分布 `Spoken-GSM8K` 上实现 **`PRR: 0.8000 → 0.0000`** 的零样本话轮迁移。
- **下一步（Phase 2）**：以 Phase 1 最优检查点为底座，结合 Phase 0 确立的预捕获多静态 CUDA Graph（$k \in \{1,2,3\}$, `p95 <= 69.28 ms`）与 `Spoken-M1 + Spoken-GSM8K-Train` 多步推理数据，启动听帧中段层潜空间循环与 FLAIR 式非因果专家后验蒸馏。
