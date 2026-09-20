# 合并分析：两条研究线与我们的合成点（2026-09-15）

本文合并研究笔记（RetroThinker 线）与补充调研（NTU / StepFun / Mila 线），回答笔记 §7.3 的待确认事项并给出修正建议。

## 1. 两条线的对照

| | UT Austin / Meta 线 | NTU / StepFun / Mila 线 |
|---|---|---|
| 代表工作 | Think-while-listening 2510.07497（ICLR 2026）→ RetroThinker 2609.11864 | CT-SDLM 2510.05150 → FLAIR 2603.17837（ICML 2026）→ DuplexPO 2607.07148；旁支 Mind-paced Speaking 2510.09592 |
| 思考形态 | 显式文本 CoT 写在 Moshi 文本流，`[✔]/[✘]` 前向修正 | CT：结构化节点；FLAIR：潜向量逐帧回灌；MPS：双脑 |
| 何时开始想 | ζ 问题完整度阈值（KL 定义） | 第一帧就想，听的窗口全部利用 |
| 何时开口 | 由 θ 与 CoT 长度间接决定 | FLAIR 时机头（SFT）；DuplexPO RL 因子化奖励；MPS-spkfirst 立即开口 |
| 延迟 | 4–10 秒（CoT 占时间轴） | 零附加延迟（听窗内截断） |
| 监督 | 步级（judge 逐步）——强 | FLAIR：全局专家后验，无标注；DuplexPO：奖励 |
| 数据 / 算力 | 7.5k GSM8K TTS，LoRA 单卡 | 620K 小时合成，7B + 600M 编码器 |
| 开源 | Moshi 开放，配方可复现 | 代码未公开 |
| 硬伤 | 35% 准确率、42% 冗余修正、瓶颈在改对 | 无修正机制、潜思考不可观测 |

## 2. 待确认事项的回答

**Silent Thought（FLAIR）与混合方案的重叠度**：保留多流结构——重叠；长 CoT → 每帧更新的隐式状态——完全重叠（FLAIR 核心）；帧内循环 k 次——空白；短显式验证段——半空白（有回复段无验证段）；课程式内化——FLAIR 不走课程而用专家后验做潜标签，这是「步级监督消失」顾虑的替代解法；循环次数 DPO——空白。结论：重叠约一半，重叠部分恰是最难从零建立的；建议把 FLAIR 当 Phase 0 基线自实现（静音帧输入换成 softmax-embedding 回灌 + BERT 级非因果专家）。

**DuplexSLA 权重**：无新证据，维持待确认；动作通道可用 Latent-IM 侧车在冻结 Qwen3-Omni 上做雏形。

**PersonaPlex pause 22%**：会影响，且是实验材料——停顿正是「继续想 / 附和 / 开口」的决策时刻，也是自适应深度的天然触发信号。

## 3. 六条修正建议

1. **零延迟放置进 Phase 0**：RetroThinker 的延迟来自 CoT 在用户说完后继续占时间轴；加变体「早推理 + 用户结束即硬截断 + 剩余转 Speak-First」（MPS 证明先开口几乎不掉点：92.8 vs 93.0）。三种放置策略的 Pareto 对照本身可发表。
2. **潜段监督用 FLAIR 专家后验，不用 COCONUT 课程**；RetroThinker 的采样对齐只用于显式验证段。两种监督各管一段。
3. **修正在潜空间原生**：RetroThinker 不能回滚是因为文本流与音频帧时钟同步；潜状态每帧更新即修正，42% 冗余不存在；「改对」瓶颈转化为「潜状态是否正确更新」，用探针量状态更新量与专家后验的距离。
4. **开口门 = 置信度 × 话权**：speak = σ(a·c + b·f − θ)；置信度做内部因子（答案熵或时机头），话权做外部因子（DuplexPO FCDR 做奖励；Latent-IM 证明残差流可读出话权，AUROC 0.95）；停机门与开口门共用置信度即统一。
5. **帧内循环先做免费实验**：Training-Free Looped Transformers（2605.23872）证明冻结模型循环中段 block 不训练也有收益；先在听的帧上试 k = 2、3，实测帧预算内 k 的上限——这一个数字决定整条线可行性。
6. **评测扩到三类**：DuplexSLA-Bench、Full-Duplex-Bench v3、自建「中途信息注入」基准（对应 RetroThinker 32% 的新信息修正，无公开基准）。

## 4. 基座选型（两轨并行）

机制研究用 **PersonaPlex**（Moshi 架构、80ms、训练代码开放、动态优于 Moshi；pause 弱点显式跟踪）；中文 / 应用迁移用 **BayLing-Duplex**（GLM-4-Voice 9B，0.8s 块太粗不适合精细开口研究）或 **TASTE2**（CosyVoice2 解码，与客服 TTS 同源）、**LWS**（开源代码 + 数据，可见文本通道）；具身 / 工具跟踪 DuplexSLA。

## 5. 笔记没有、建议补进的文献

DuplexPO 2607.07148（★）、SxS 2605.03314、AdaSR 2606.14694、Latent-IM 2607.26928、LWS 2606.07547、Training-Free Looped 2605.23872、Fixed-Point Reasoners 2606.18206、Generative Recursive Reasoning 2605.19376、停机门诊断 2607.20519、Do Latent Tokens Think? 2512.21711、State Inertia 激活导向 2606.11386、SteerDuplex 2609.12623、Omni-Streaming Thinking 2609.15128、Recurrent Looped Transformer（项目页：yifanzhang-pro.github.io/recurrent-looped-tranformer）。
