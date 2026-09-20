# 全双工语音模型的"边听边想"研究笔记

整理自 2026-09-11 至 09-15 的讨论。目的：为一个新的科研项目沉淀背景、假设、文献、基座与资源判断。

---

## 1. 研究动机与核心假设

传统文本 LLM 的对话逻辑是：接收完整用户消息 → prefill → 逐 token 生成回复。人类对话不是这样：听到前半句时已经产生部分思考；再听半句，思路被完善或被修正；达到某个阈值后开口，而不是等对方说完才开始想。

由此提出的目标：训练一个像人一样工作的全双工语音模型，具备三种能力。

1. 边听边想（Early / concurrent reasoning）：在用户说话过程中就开始形成推理状态。
2. 增量修正（Incremental revision）：新输入到达后，能修正而不是推倒重来已有的推理。
3. 开口时机（Reply onset）：由对答案的置信度决定何时开始回复，而不是由"用户是否说完"决定。

应用场景的判断：具身智能、机器人语音交互需要同时具备可打断和快速响应，而且对复杂逻辑不能总是"等很久"。当前 GPT / Gemini 语音模式感觉很快，但那是在低推理密度任务上靠会话工程实现的快（见第 4 节），高推理密度任务下的缝隙仍然存在。

---

## 2. 起点论文：RetroThinker（arXiv 2609.11864）

**RetroThinker: Enabling Retrospective Thinking in Speech LLMs** — Shih, Peng, Mohamed, Harwath（UT Austin / Meta FAIR），2026-09-10。
https://www.alphaxiv.org/abs/2609.11864

### 2.1 与本研究思路的对应关系

| 本研究的构想 | RetroThinker 及其前作的实现 |
|---|---|
| 听到前半句就开始想 | 前作 *Can speech LLMs think while listening?*（ICLR 2026）：定义 Question Completeness 阈值 θ ∈ {65, 75, 85, 95}%，训练数据在问题说到 θ 时插入 CoT 起点；推理时模型自发发出特殊 token 开始推理 |
| 再听半句后修正思路 | RetroThinker：CoT 切成步，每步后跟自验证标记 [✔]/[✘]；判定错误时直接在文本流中写出修正步骤继续，**不回滚**（流式语音不能倒带） |
| 达到阈值开口 | 未显式建模；开口时机由 θ 和 CoT 长度共同决定，且加入 retrospective 后 θ 对延迟的控制力减弱（作者列为 future work） |

### 2.2 方法：三阶段后训练（基座 Moshi，LoRA）

- Stage 1 规则扰动：对 GSM8K 标准推理步做数值/运算符扰动生成错误步，序列为 `错误步 [✘] 修正步 [✔] 下一步…`，错误步 token 上 mask loss。
- Stage 2 采样对齐：用 Stage 1 模型自己采样推理轨迹，LLM judge（Qwen3-235B）逐步判错并改写后续，用真实错误构造训练样本。**这是准确率提升的主要来源**，Stage 1 单独几乎无效。
- Stage 3 LengthDPO：偏好"正确且短"的样本，压缩推理长度；同时缓解 judge 未见过"问题尚未说完"这一约束带来的分布错配。

### 2.3 关键结果与数字

- 评测：TTS 合成的 GSM8K；延迟 = 用户语音结束到模型音频起始。
- 最佳设定 EarlyReasoning + Retro + DPO（θ=95%）：比 Standard Reasoning 在相近延迟下准确率 +11 个百分点；比 Standard + Retro 延迟 −30%。
- 绝对准确率仍低（最好约 35%），延迟 4–10 秒。
- 修正类型统计（θ=65%）：23% 纠正自身逻辑错误，32% 基于新听到的用户信息（Table I 第一例：先猜 "rug is 5 feet wide"，听到 "wider than the chair… chair is 3 feet" 后打 [✘] 改为 8），42% 修正与原步骤逻辑相同（冗余）。
- Oracle verifier 消融：把验证 token 换成外部 LLM，35% → 42%，说明瓶颈在"改对"而不在"发现错"。
- LengthDPO 副作用：θ=95% 时 retrospective 比例 65% → 7%，模型在信息充分时更"挑剔"。
- 按复杂度：3 步题 +14.8pt，4 步题 +12.4pt，5 步以上增益落入误差范围。

### 2.4 局限

只在合成 GSM8K 上做；没有打断、口语不流畅、噪声；推理是显式 CoT 文本 + 事后补丁式修正，不是连续更新的内部状态。

---

## 3. 与隐式/循环推理的结合

### 3.1 关于 GPT-6 的事实澄清

"GPT-6 Astra 的 CoT 在内部多转几圈而不输出"主要来自 The Information 一篇未经证实的报道。OpenAI 首席科学家 Jakub Pachocki 回应：计算图深度在 GPT-4 的两倍以内，模型仍生成文本推理轨迹，并否认"用循环隐藏思维链"的解读；system card 中的"可监控性下降"归因于轨迹变短。所以应把它当作 looped transformer / recurrent depth / COCONUT 这一系列学术方向，而不是 GPT-6 已验证的路线。

学术前例：Universal Transformers（自适应停机）、Mixture-of-Recursions、Ouro-Thinking（ByteDance，48 层循环 4 次 + exit gate）、Nanbeige 4.2-3B（两遍最优）、Latent Reasoning / COCONUT、SMELT。经验规律：循环两次左右收益最大，再多递减。

### 3.2 为什么对语音比对文本更有价值

- RetroThinker 的延迟几乎全部来自 CoT 长度（100–160 token），每个 token 占用时间轴——"想得更多 = 回得更晚"。隐式循环把计算从**水平（时间）**挪到**垂直（深度）**，不占时间轴。
- Moshi 在用户说话时系统音频流输出全是静音 token，前向计算基本空转；把这部分算力用于内部循环是零成本利用。
- 与"思路逐渐成形"更贴近：推理状态是每帧被新音频更新、帧内循环精炼的隐向量，"听到后半句修正前半句"成为递归状态更新的自然结果，不需要 [✘] 补丁。
- 自适应停机门（halting / exit gate）与"达到阈值开口"是同一个决策：何时停止内部循环 = 何时开口，可由同一个置信度信号驱动，替代 θ。

### 3.3 主要难点

- **步级监督消失**：RetroThinker 最有效的 Stage 2 依赖 judge 逐步检查可读文本；推理进入隐空间后只剩结果奖励，COCONUT 系列表明隐式推理很难只靠结果奖励学会，需要从显式 CoT 出发逐步内化。
- **瓶颈在"改对"**：oracle 消融显示改正过程最需要结构化监督，恰是隐式化后最难监督的部分。
- **实时预算**：Moshi 每帧 80ms，7B 模型循环 k 次 = k 倍每帧计算，实时性紧张。
- **可监控/可调试性**：语音产品失去文本流会更难 debug。

### 3.4 建议的混合方案

保留多流结构；把长 CoT 换成每帧更新、帧内循环 k 次的隐式思考状态；保留一小段显式文本只写最终验证与答案（judge 仍有东西可查）。训练走课程路线：先按 RetroThinker 用文本 CoT 学会自验证和修正 → 像 COCONUT 那样逐步把中间步压进隐状态 → 用正确性 + 延迟奖励做 RL。LengthDPO 对应变成"循环次数 DPO"。循环次数动态分配：听时多循环，说时少循环。

关键设计决策：**保留多少显式文本作为训练和调试的抓手。**

相关文献（同一团队，值得优先读）：
- The Silent Thought: Modeling Internal Cognition in Full-Duplex Spoken Dialogue Models via Latent Reasoning（arXiv 2603.17837，2026-03）— 标题即本方向。
- Mind-paced Speaking: A Dual-Brain Approach to Real-Time Reasoning in Spoken Language Models（arXiv 2510.09592）
- Chronological Thinking in Full-Duplex Spoken Dialogue Language Models（arXiv 2510.05150）

---

## 4. 现有产品为什么"快"，缝隙在哪

GPT / Gemini 语音模式的快主要来自：语义级 turn detection（结合内容判断是否说完，压缩"说完 → 系统知道说完"的空白）；流式合成（首包延迟而非整句延迟）；以及最关键的——语音模式下基本不做深度推理，走原生语音到语音的直接回答路径，回复短、口语化，多步逻辑要么答浅、答错，要么建议切文字。

RetroThinker 的数据正好说明差距：小学数学题加 CoT 后延迟 4–10 秒；不加推理可 1 秒内开口但准确率很低。当前产品的"快"与"能推理"是两个分开的模式。

具身场景放大这一缝隙的三个原因：
1. 动作可以先于回复启动（"把桌上那个杯子拿到——"说到一半机械臂已朝桌子移动），文本对话没有这种结构。
2. 打断的语义不同：聊天里打断只是重新生成一句话，具身场景里打断意味着撤销或修改正在执行的计划，要求推理状态可增量修正。
3. 环境噪声、多人对话让"用户说完了"信号不可靠，依赖端点检测的快感会退化；全双工不依赖显式轮次切换。

DuplexSLA 的评测佐证：gpt-realtime-1.5 / gemini-3.1-flash-live 在 turn-taking 上准确率高但延迟 > 1 秒，backchannel 场景几乎不能处理（≤ 40%）；原生全双工模型可做到 0.3 秒。

---

## 5. 基座模型现状（截至 2026-09）

### 5.1 Moshi 的位置

- 2024-09 发布，已两年。Kyutai 2025–2026 的发布转向 Unmute（级联）、Hibiki、Pocket TTS、MoshiRAG（2026-04）、RL 后训练（2026-06），**没有 Moshi 2**。
- 仍是学术界最常用的全双工基座：开放权重、开放微调代码（moshi-finetune）、多流架构干净、改动方便；NVIDIA PersonaPlex 直接建于其上。
- 弱点：Helium 7B 骨干知识与推理弱（Llama Questions 21% vs GLM-4-Voice 骨干的 46%）；中文能力弱。RetroThinker 的 35% 很大程度是骨干天花板。
- CoT 代表性：**机制层面有**（几乎所有原生全双工模型都有一条不播放的文本通道：Moshi inner monologue / BayLing text channel / DuplexSLA action channel），**数值层面没有**。

### 5.2 候选基座对比

| 模型 | 机构/时间 | 骨干 | 架构要点 | 开放程度 | 优点 | 缺点 |
|---|---|---|---|---|---|---|
| Moshi | Kyutai, 2024-09 | Helium 7B | Temporal + Depth Transformer，Mimi codec 80ms/帧，8 codebook | 权重 CC-BY-4.0，微调代码开放 | 生态最成熟，RetroThinker 配方现成 | 推理弱、中文弱、对话动态一般 |
| PersonaPlex-7B | NVIDIA, 2026-01 | Helium 7B（Moshi 架构） | 同 Moshi + 角色/音色控制 | 代码 MIT，权重 NVIDIA Open Model License，训练代码开放 | 对话动态明显好于 Moshi（89.1% vs 71.8%），延迟 0.17s，8GB 显存可量化推理 | 骨干同 Moshi；DuplexSLA-Bench 中 pause 场景仅 22% |
| BayLing-Duplex | 中科院计算所, 2026-06 | GLM-4-Voice 9B | 单个自回归 LLM，加 4 个状态 token，用户音频/助手文本/助手音频按块交织（N=10, M=5，块 0.8s） | 代码与模型开放，用 LLaMA-Factory 训练 | 骨干强、中文好、标准 LLM 训练栈即可；40 万合成样本 + 轻量 DPO 即达 92% turn-taking / 100% 打断 | 块粒度 0.8s，延迟下限比 Moshi 高一个量级 |
| DuplexSLA | StepFun 等, 2026-05 | Step-Audio 2 mini 7B | 160ms chunk；用户音频 / 助手 TA4 / 动作通道三通道，动作通道并行输出规划文本与工具调用（≤10 token/chunk） | 评测集与 demo 公开，**权重是否放出未确认** | 最接近具身场景；工具调用延迟 0.6s（级联的 1/4）；turn-taking 0.3s | 训练规模巨大（50 万小时 CPT + 5 万小时后训练），不可复现 |
| 其他 | — | — | MiniCPM-o（端侧全双工）、Freeze-Omni、Qwen3-Omni（流式但轮次制）、JoyAI-Talker（2026-08）、TASTE2（MediaTek/NVIDIA，2026-09）、Step-Audio 2 mini（可作 BayLing 式改造的骨干） | 多数开放 | — | — |

### 5.3 选型建议

- 目标是尽快复现并扩展 RetroThinker 式实验：**Moshi 或 PersonaPlex**，微调代码、多流文本通道、前作配方全部现成。
- 目标是抬高推理上限并兼顾中文：**BayLing-Duplex 配方套在 GLM-4-Voice 或 Step-Audio 2 mini 上**，代价是要自己把 CoT 塞进块级文本通道，并接受更粗的时间粒度。
- 目标偏具身/工具调用：跟踪 DuplexSLA 的动作通道设计，确认权重后再决定。

---

## 6. 硬件与数据规模

### 6.1 硬件（来源：kyutai-labs/moshi-finetune）

- LoRA 微调：单张 H100 峰值显存约 40GB；8×H100 每卡约 24GB。推荐 LoRA rank ≤ 128，序列 100 秒，每卡 batch 16，2000 步可出结果，lr 约 2e-6。
- 结论：一张 80GB A100/H100 可做 RetroThinker 级别的工作（他们也用 LoRA）；48GB 卡缩 batch 有机会；全参微调 7B 需多卡。
- 推理：bf16 约 16GB；量化后 8GB 显存可跑 PersonaPlex。
- 数据格式：双声道 wav（左=模型，右=用户）+ 带时间戳的 json 转写 + jsonl manifest。**时间对齐双通道对话的数据管线工程量往往大于训练本身。**
- RetroThinker 训练细节：SFT lr 2e-5 ~ 2e-6；DPO lr 1e-7 ~ 1e-6，β=0.1，加 0.1 权重 NLL、长度归一化、只用文本流算策略分布。

### 6.2 数据规模的四个刻度

| 档位 | 代表 | 规模 | 能得到什么 |
|---|---|---|---|
| 行为级发现 | RetroThinker | GSM8K ~7.5k 题 TTS，几十小时音频，LoRA | 一篇论文级的机制验证；瓶颈在文本侧数据管线（judge、DPO 对） |
| 轮次制 → 全双工改造 | BayLing-Duplex | 40 万条全合成样本 + 200 步 DPO | 92% turn-taking、100% 打断 |
| 角色/风格改造 | PersonaPlex | ~2,467 小时（1,217h Fisher 真人 + ~2,250h 合成） | 对话动态大幅改善；纯合成数据缺少真实行为丰富度，必须混合 |
| 从头做基座 | Moshi / DuplexSLA | 700 万小时预训练 / 50 万小时 CPT + 5 万小时后训练 | 个人或小团队不可及 |

本研究属于第一到第二档：几十到几百小时合成数据 + 一张大卡即可出结果；稀缺的是任务设计和监督信号的构造。

---

## 7. 建议的研究路线与开放问题

### 7.1 可差异化的切入点

1. 把"思路更新"做成对已有推理状态的增量修正，而不是追加一段新 CoT。
2. 显式建模"开始回复"决策，与当前对答案的置信度挂钩，替代问题完整度阈值 θ；与循环模型的停机门统一。
3. 解决 RetroThinker 中 42% 的冗余修正（验证 token 误判），以及"改对"这一瓶颈。
4. 把评测从合成 GSM8K 推向带打断、口语不流畅、噪声的场景。

### 7.2 分阶段实验建议

- Phase 0：在 Moshi/PersonaPlex 上复现 RetroThinker 三阶段（LoRA，单卡），建立评测管线（Whisper 转写 + LLM judge，VAD 测延迟）。
- Phase 1：引入置信度驱动的开口决策，对比 θ 阈值；测量 accuracy–latency Pareto。
- Phase 2：显式 CoT → 隐式状态的课程内化（COCONUT 式），保留短显式验证段；引入循环次数 DPO 与动态循环分配。
- Phase 3：打断/修正实验——推理中途注入新信息或反向信息，衡量修正成本与正确率。
- 可选：在 BayLing-Duplex 配方上用 GLM-4-Voice 重做，对比骨干强弱对结论的影响。

### 7.3 待确认事项

- DuplexSLA 权重是否公开（查 https://github.com/hyzhang24/DuplexSLA）。
- The Silent Thought（2603.17837）的具体隐式推理设计与本方案的重叠程度。
- PersonaPlex 在 pause 场景表现差的原因是否影响早期推理实验。

---

## 8. 完整文献与资料清单

按主题分组。arXiv 编号可直接用 `https://arxiv.org/abs/<id>` 或 `https://www.alphaxiv.org/abs/<id>` 打开。标注 ★ 的是本方向最应优先精读的。

### 8.1 边听边想 / 并发推理 / 回溯修正（核心）

| # | 论文 | 编号 / 链接 | 备注 |
|---|---|---|---|
| ★ | RetroThinker: Enabling Retrospective Thinking in Speech LLMs (Shih, Peng, Mohamed, Harwath, 2026-09) | 2609.11864 | 起点论文；early reasoning + 前向自修正 + LengthDPO |
| ★ | Can Speech LLMs Think while Listening? (Shih et al., ICLR 2026) | 2510.07497 | RetroThinker 前作；Question Completeness 阈值 θ、LengthDPO 的来源 |
| ★ | The Silent Thought: Modeling Internal Cognition in Full-Duplex Spoken Dialogue Models via Latent Reasoning (Wu et al., 2026-03) | 2603.17837 | 全双工 + 隐式推理，与第 3 节直接重叠 |
| ★ | Learning When to Think While Listening in Large Audio-Language Models (2026-05) | 2605.27190 | 学习"何时开始想"，与开口时机建模相关 |
| | Mind-paced Speaking: A Dual-Brain Approach to Real-Time Reasoning in Spoken Language Models (Wu et al., 2025-10) | 2510.09592 | 双脑实时推理 |
| | Chronological Thinking in Full-Duplex Spoken Dialogue Language Models (Wu et al., 2025-10) | 2510.05150 | 按时间顺序的推理 |
| | SHANKS: Simultaneous Hearing and Thinking for Spoken Language Models (Chiang et al., 2025) | 2510.06917 | 边听边想的并发方案 |
| | STITCH: Simultaneous Thinking and Talking with Chunked Reasoning for Spoken Language Models (Chiang et al., ICLR 2026) | 2507.15375 | 边说边想，分块推理 |
| | Mini-Omni-Reasoner: Token-Level Thinking-in-Speaking in Large Speech Models (Xie et al., 2025) | 2508.15827 | token 级 thinking-in-speaking |
| | Generate, but Verify: Reducing Hallucination in Vision-Language Models with Retrospective Resampling — REVERSE (Wu et al., NeurIPS 2025) | 2504.13169 | retrospective sampling 的来源（VLM，带回滚） |
| | Voice Evaluation of Reasoning Ability: Diagnosing the Modality-Induced Performance Gap (Lin et al., 2025) | 2509.26542 | 语音模态下推理的 accuracy–latency 权衡 |
| | Understanding the Modality Gap: An Empirical Study on the Speech-Text Alignment Mechanism of Large Speech Language Models (Xiang et al., EMNLP 2025) | https://aclanthology.org/2025.emnlp-main.262/ | SpeechLLM 为何落后于文本 LLM |
| | Chain-of-Thought Prompting Elicits Reasoning in Large Language Models (Wei et al., NeurIPS 2022) | 2201.11903 | CoT 原始论文 |

### 8.2 全双工语音对话模型（基座与系统）

| # | 论文 / 模型 | 编号 / 链接 | 备注 |
|---|---|---|---|
| ★ | Moshi: a speech-text foundation model for real-time dialogue (Défossez et al., Kyutai, 2024) | 2410.00037 · https://github.com/kyutai-labs/moshi | 多流 + Mimi codec，RetroThinker 基座 |
| ★ | PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models (Roy et al., NVIDIA, 2026-02) | 2602.06053 · https://research.nvidia.com/labs/adlr/personaplex/ · https://huggingface.co/nvidia/personaplex-7b-v1 · https://github.com/NVIDIA/personaplex | Moshi 架构升级替代，训练代码开放 |
| ★ | BayLing-Duplex: Native Full-Duplex Speech Dialogue with a Single Autoregressive LLM (Fang, Guo, Feng, 中科院计算所, 2026-06) | 2606.14528 · https://github.com/BayLing-Models/BayLing-Duplex | GLM-4-Voice 骨干，40 万样本改造出全双工 |
| ★ | DuplexSLA: A Full-Duplex Spoken Language Model with Synchronized Speech, Language, and Action (Zhang, Chen et al., StepFun, 2026-05) | 2605.20755 · https://github.com/hyzhang24/DuplexSLA | 动作通道并行输出规划与工具调用；DuplexSLA-Bench |
| | GLM-4-Voice: Towards Intelligent and Human-like End-to-End Spoken Chatbot (Zeng et al., 2024) | 2412.02612 | BayLing-Duplex 骨干 |
| | Step-Audio: Unified Understanding and Generation in Intelligent Speech Interaction (Huang et al., 2025) | 2502.11946 | |
| | Step-Audio 2 Technical Report (Wu et al., 2025) | 2507.16632 | DuplexSLA 骨干（Step-Audio 2 mini 7B） |
| | Step-Audio-R1 Technical Report (Tian et al., 2025) | 2511.15848 | 语音推理模型 |
| | Step-Audio-R1.5 Technical Report (Zhang et al., 2026) | 2604.25719 | |
| | Qwen3-Omni Technical Report (Xu et al., 2025) | 2509.17765 | 流式但轮次制；可作改造骨干 |
| | Qwen2-Audio Technical Report (Chu et al., 2024) | 2407.10759 | |
| | Freeze-Omni: A Smart and Low Latency Speech-to-Speech Dialogue Model with Frozen LLM (Wang et al., 2024) | 2411.00774 | 输入侧打断的半双工 |
| | SALMONN-omni: A Codec-free LLM for Full-duplex Speech Understanding and Generation (Yu et al., 2024) | 2411.18138 | 连续 embedding + thinking 分支 |
| | Mini-Omni: Language Models Can Hear, Talk While Thinking in Streaming (Xie & Wu, 2024) | 2408.16725 | |
| | Mini-Omni2: Towards Open-source GPT-4o with Vision, Speech and Duplex Capabilities (Xie & Wu, 2024) | 2410.11190 | |
| | LLaMA-Omni: Seamless Speech Interaction with Large Language Models (Fang et al., ICLR 2025) | 2409.06666 | InstructS2S-Eval 来源 |
| | LLaMA-Omni 2: LLM-based Real-time Spoken Chatbot with Autoregressive Streaming Speech Synthesis (Fang et al., ACL 2025) | 2505.02625 | BayLing-Duplex 数据来源 |
| | OmniFlatten: An End-to-end GPT Model for Seamless Voice Conversation (Zhang et al., 2024) | 2410.17799 | 单流扁平化 |
| | Beyond Turn-Based Interfaces: Synchronous LLMs as Full-Duplex Dialogue Agents — SyncLLM (Veluri et al., 2024) | 2409.15594 | 显式时钟 token |
| | Generative Spoken Dialogue Language Modeling — dGSLM (Nguyen et al., 2023) | 2203.16502 | 双通道全双工建模先驱 |
| | A Full-duplex Speech Dialogue Scheme Based on Large Language Model (Wang et al., 2024) | 2405.19487 | |
| | Efficient and Direct Duplex Modeling for Speech-to-Speech Language Model (Hu et al., NVIDIA, Interspeech 2025) | 2505.15670 | |
| | Spirit LM: Interleaved Spoken and Written Language Model (Nguyen et al., TACL 2025) | 2402.05755 | |
| | Voila: Voice-Language Foundation Models for Real-Time Autonomous Interaction and Voice Role-Play (Shi et al., 2025) | 2505.02707 | |
| | CoVo-Audio Technical Report (Wang et al., 2026) | 2602.09823 | |
| | VITA-1.5: Towards GPT-4o Level Real-Time Vision and Speech Interaction (Fu et al., 2025) | 2501.01957 | |
| | VITA-Audio: Fast Interleaved Cross-Modal Token Generation (Long et al., 2025) | 2505.03739 | |
| | MinMo: A Multimodal Large Language Model for Seamless Voice Interaction (Chen et al., 2025) | 2501.06282 | |
| | Stream-Omni (Zhang et al., 2025) | 2506.13642 | |
| | MiniCPM-o 2.6 (OpenBMB, 2025) | https://github.com/OpenBMB/MiniCPM-o | 端侧全双工；DuplexSLA-Bench 中 82% |
| | FLM-Audio (Yao et al., 2025) | 2509.02521 | 与 BayLing-Duplex 最接近的并行工作，保留自然文本独白 |
| | IntrinsicVoice (Zhang et al., 2024) | 2410.08035 | |
| | SpeechGPT (Zhang et al., 2023) | 2305.11000 | |
| | JoyAI-Talker: Full-Duplex Speech Interactive Large Model Built for Empathetic Voice Agents (2026-08) | 2608.01119 | |
| | TASTE2: Text-Aligned Speech Modeling and Deployment toward Full-Duplex Voice Interaction (MediaTek / NTU / NVIDIA, 2026-09) | 2609.08956 | |
| | What Did I Just Say? Self-Listening for Full-Duplex Speech Models (2026-09) | 2609.05592 | |
| | AuK Technical Report: An Open-Source Foundational Model for Speech Generation and Editing (SJTU / 腾讯混元, 2026-09) | 2609.08936 | 语音生成基座 |
| | Alignment-Free Text-Audiobox for Voice Dubbing and Full-Duplex Dialogue Synthesis (Meta, 2026-09) | 2609.03992 | 全双工对话数据合成 |
| | FlashLabs Chroma 1.0: A Real-Time End-to-End Spoken Dialogue Model with Personalized Voice Cloning (2026-01) | 2601.11141 | |
| | DialectS2S: End-to-End Speech Dialogue Modeling for Low-Resource Chinese Dialects (2026-08) | 2608.08067 | 中文方言 |
| | MoshiVis (Kyutai, 2025-03) | https://kyutai.org/blog/ | Moshi 加视觉 |
| | MoshiRAG (Kyutai, 2026-04) | https://github.com/kyutai-labs/moshi-rag | Moshi + 异步检索 |
| | Post-training speech models with RL for improved interactivity (Kyutai, 2026-06) | https://kyutai.org/blog/ | |
| | Aligning Spoken Dialogue Models from User Interactions (Wu, Mazaré, Zeghidour, Défossez, 2025) | 2506.21463 | Moshi 上的 DPO（只用文本流算策略分布） |
| | Hibiki / Hibiki-Zero (Kyutai, 2025-02 / 2026-02) | https://kyutai.org/blog/ | 同传，全双工相关技术 |
| | Unmute (Kyutai, 2025-05) | https://kyutai.org/blog/ | 级联方案：任意文本 LLM + 流式 STT/TTS |

### 8.3 级联式实时对话系统（对照）

| 论文 / 系统 | 编号 / 链接 |
|---|---|
| ChipChat: Low-latency Cascaded Conversational Agent in MLX (Apple, ASRU 2025) | 2509.00078 |
| FireRedChat: A Pluggable, Full-Duplex Voice Interaction System with Cascaded and Semi-Cascaded Implementations (2025) | 2509.06502 |
| ESPnet-SDS: Unified Toolkit and Demo for Spoken Dialogue Systems (NAACL 2025 Demo) | https://aclanthology.org/2025.naacl-demo.21/ |

### 8.4 评测基准

| 基准 | 编号 / 链接 | 测什么 |
|---|---|---|
| Full-Duplex-Bench (Lin et al., 2025) | 2503.04721 | turn-taking 能力 |
| Talking Turns: Benchmarking Audio Foundation Models on Turn-Taking Dynamics (Arora et al., ICLR 2025) | 2503.01174 | 轮次动态 |
| DuplexSLA-Bench (2026) | https://github.com/hyzhang24/DuplexSLA | pause / interrupt / backchannel + 工具调用，2,100 例 |
| InstructS2S-Eval（LLaMA-Omni） | 2409.06666 | 199 条口语指令 |
| VoiceBench (Chen et al., 2024) | 2410.17196 | 语音助手综合 |
| WildSpeech-Bench (2025) | 2506.21875 | 自然语音对话 |
| MMSU (2025) | 2506.04779 | 口语理解与推理 |
| MMAU (2024) | 2410.19168 | 音频理解与推理 |
| Multi-Bench (2025) | 2511.00850 | 多轮情感智能 |
| AIR-Bench (ACL 2024) | 2402.07729 | 音频语言模型 |
| SD-Eval (NeurIPS 2024) | 2406.13340 | 副语言信息理解 |
| URO-Bench (EMNLP 2025 Findings) | 2502.17810 | 端到端口语对话 |
| VocalBench (2025) | 2505.15727 | 语音交互能力 |
| GSM8K (Cobbe et al., 2021) | 2110.14168 | RetroThinker 所用（TTS 合成） |
| Kairos (Kyutai, 2026-05) | https://kyutai.org/blog/ | 答案随时间变化的问题 |

### 8.5 隐式推理 / 循环 Transformer

| # | 论文 | 编号 / 链接 | 备注 |
|---|---|---|---|
| ★ | Training Large Language Models to Reason in a Continuous Latent Space — COCONUT (Hao et al., Meta, 2024-12) | 2412.06769 | 隐式 CoT；课程式从显式 CoT 内化 |
| ★ | Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Geiping et al., 2025-02) | 2502.05171 | recurrent depth，测试时可变循环次数 |
| ★ | Scaling Latent Reasoning via Looped Language Models — Ouro (ByteDance 等, 2025-10) | 2510.25741 | 预训练阶段的循环 LM，带学习到的退出门 |
| | Universal Transformers (Dehghani et al., 2018) | 1807.03819 | 共享块重复 + 自适应停机（ACT） |
| | Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation (2025-07) | 2507.10524 | 路由器决定每个 token 的循环次数 |
| | SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers (清华 / ByteDance Seed, 2026-09) | 2609.01343 | 算力匹配下循环 vs 常规的 scaling law |
| | Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers (UW-Madison / Microsoft / ETH, 2026-06) | 2606.31779 | 隐式与显式推理的衔接 |
| | A Mechanistic Analysis of Looped Reasoning Language Models (Oxford / Mila, 2026-04) | 2604.11791 | 循环推理的机制分析 |
| | DeepLoop: Depth Scaling for Looped Transformers (Princeton / UCLA, 2026-07) | 2607.13491 | |
| | Recurrent Looped Transformer (2026-09) | 见 alphaXiv 检索 | 无界时间深度的隐式推理 + 硬件/RL 协同设计；编号待确认 |
| | Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching (TUM 等, 2026-08) | 2608.09444 | 自适应深度推理的部署 |
| | Memory-Efficient Looped Transformer: Decoupling Compute from Memory (Qualcomm, 2026-05) | 2605.07721 | 端侧部署相关 |
| | Looped Latent Attention: Cross-Loop KV Compression (2026-07) | 2607.15456 | KV cache 压缩 |
| | LT2: Linear-Time Looped Transformers (Rice / Apple / CMU, 2026-05) | 2605.20670 | |
| | LoopMTP: A Looped Transformer Guided by Latent Multi-Token Prediction (2026-08) | 2608.03624 | |
| | T-LoopFormer: Token-Level Elastic-Depth Looped Transformers (中科院 / SJTU, 2026-09) | 2609.15160 | |
| | Nanbeige 4.2-3B（技术报告） | 见 Raschka 博客 | 22 层过两遍最优 |

### 8.6 训练方法与工具

| 论文 / 工具 | 编号 / 链接 |
|---|---|
| Direct Preference Optimization (Rafailov et al., NeurIPS 2023) | 2305.18290 |
| LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., ICLR 2022) | 2106.09685 |
| SimPO: Simple Preference Optimization with a Reference-Free Reward (Meng et al., NeurIPS 2024) | 2405.14734 |
| Contrastive Preference Optimization (Xu et al., ICML 2024) | 2401.08417 |
| Whisper: Robust Speech Recognition via Large-Scale Weak Supervision (Radford et al., ICML 2023) | 2212.04356 |
| Qwen3 Technical Report (2025) | 2505.09388 |
| CosyVoice (Du et al., 2024) | 2407.05407 |
| HiFi-GAN (Kong et al., NeurIPS 2020) | 2010.05646 |
| LLaMA-Factory (Zheng et al., 2024) | 2403.13372 |
| moshi-finetune | https://github.com/kyutai-labs/moshi-finetune |
| moshi (PyPI) | https://pypi.org/project/moshi/ |
| kyutai/DailyTalkContiguous 示例数据集（14GB） | Hugging Face |
| llm-jp-moshi-v1（日文 Moshi 复现，参考数据管线） | https://huggingface.co/llm-jp/llm-jp-moshi-v1 |

### 8.7 博客与二手资料

| 资料 | 链接 |
|---|---|
| Kyutai 官方博客（发布时间线） | https://kyutai.org/blog/ |
| Sebastian Raschka, *GPT-6 Astra, Looped Transformers, and Hidden Reasoning* | https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and |
| Introl, *Thinking Without Tokens: How Latent Reasoning Works* | https://introl.com/blog/latent-reasoning-recurrent-depth-thinking-without-tokens-2026 |
| MindStudio, *GPT-6 Astra's Silent Reasoning Is Rattling OpenAI's Own Safety Team* | https://www.mindstudio.ai/blog/gpt-6-astra-monitorability-safety |
| Open Source For You, *Nvidia Open Sources PersonaPlex Built On Moshi* | https://www.opensourceforu.com/2026/08/nvidia-open-sources-personaplex-built-on-moshi/ |
| MakeUseOf, PersonaPlex 8GB 显存本地运行 | https://www.makeuseof.com/nvidia-personaplex-local-speech-model-8gb-vram/ |
| Moshi Real-Time Speech Guide (2026) | https://localaimaster.com/blog/moshi-realtime-speech-guide |
