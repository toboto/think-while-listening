# 分阶段实验计划

详细依据见 `docs/blueprint/research-blueprint.html` 第五节。每项完成后勾掉并在其后写一行结果与日期。

## 横切工作（从第一天开始）

- [ ] 评测集：DuplexSLA-Bench（停顿 / 打断 / 附和 / 工具）、Full-Duplex-Bench v3、自建中文电话域集（来自客服线上 case 库）
- [ ] 双通道时间对齐数据管线：双声道 wav（左 = 模型，右 = 用户）+ 带时间戳转写 + jsonl manifest（参照 moshi-finetune 格式）
- [ ] 评测管线：Whisper 转写 + LLM judge + VAD 测延迟（用户语音结束 → 模型音频起始）
- [ ] 可观测 readout 方案：显式验证段 + 潜状态探针（决定「保留多少显式文本」）；参照 Think Aloud（2609.26488）的「投影 + 0.5B 读出头」设计，见 `docs/04-think-aloud-2026-09-27.md` §6.2

## Phase 0 · 复现与放置策略对照（单卡，4–6 周）

- [ ] PersonaPlex + LoRA 复现 RetroThinker 三阶段（规则扰动 → 采样对齐 → LengthDPO）
- [ ] 变体 A：CT 式零延迟放置——思考只放听窗内，用户结束即硬截断，剩余转 Speak-First
- [ ] 变体 B：FLAIR 式潜回灌基线——静音帧输入换成 softmax-embedding 回灌 + BERT 级非因果专家给后验
- [ ] 纳入 pause / interrupt 子集评测（PersonaPlex pause 弱点作为显式跟踪项）
- [ ] 产出：显式不截断 / 显式截断 / 潜继续三种策略的 accuracy–latency Pareto；以 StepAudio 3 的「实时 vs 深思 2.6 分」为外部参照
- 成功判据：潜继续或显式截断在 ≤ 1 秒延迟下不劣于显式不截断的准确率

## Phase 1 · 两因子开口门

- [ ] 实现 speak = σ(a·c + b·f − θ)：置信度 c（答案熵或时机头）× 话权 f（残差流读出）
- [ ] 三种训练方式对比：ζ 阈值 / FLAIR 式 SFT 时机头 / DuplexPO 式关键窗口 RL（FCDR 做外部因子奖励）
- [ ] 指标：Pareto + 语音打断率 VIR / 让位率 / 开口时刻误差 onset MAE
- [ ] 产出：门 vs 阈值对照；置信度信号的最优来源
- [ ] 子实验（低成本）：冻结 thinker，只训 0.5B think-aloud 读出头 + 两个投影层，触发用「段落边界 + 音频饥饿」规则，数据按 2609.26488 附录 A 的 R1 管线合成；指标 L_sil / L_oh / 改口率

## Phase 2 · 潜化与帧内循环

- [ ] 潜段用 FLAIR 全局专家后验监督；显式验证段用 RetroThinker 采样对齐——两种监督各管一段
- [ ] 免费实验：Training-Free Looped（冻结模型循环中段 block），在听的帧上试 k = 2、3，实测单 H100 每帧耗时 → **帧预算内 k 的上限**
- [ ] 学习停机：Ouro / Mixture-of-Recursions 式退出门；循环次数 DPO 或 AdaSR 式延迟感知奖励；听时多循环、说时少循环
- [ ] 产出：k 上限；思考深度—延迟曲线；潜 + 短显式验证段的准确率

## Phase 3 · 修正动力学

- [ ] 自建「中途信息注入」测试集（推理中注入新信息 / 反向信息）；加「已说出的进度话被后续推理否定」子集，指标改口率 / 说错未改率
- [ ] 潜状态更新量探针（Latent-IM 读出方式）与专家后验距离；修正成功率 / 冗余率 / 修正延迟
- [ ] 对比显式 [✘] 修正与潜更新
- [ ] 产出：修正是否在潜空间原生发生的实证；可公开的修正基准

## 可选

- [ ] 在 BayLing-Duplex 配方（GLM-4-Voice 9B）上重做 Phase 0，检验骨干强弱对结论的影响
- [ ] 具身迁移：Latent-IM 侧车在冻结 Qwen3-Omni 上做动作通道雏形；客服迁移：中文电话域集 + 三路工具路由
