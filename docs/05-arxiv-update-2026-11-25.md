# arXiv 进展追踪 2026-09-25 ~ 2026-11-25 · 快照 2026-11-25

检索方式：arXiv API 按 18 组关键词（full-duplex / turn-taking / while listening / think aloud / spoken LM + reasoning / latent reasoning / looped / backchannel / voice agent / response timing 等）限定提交日期 2026-09-25 ~ 2026-11-26，去重后 539 篇，人工筛出约 70 篇精读摘要，其中 12 篇读了全文 HTML 的实现细节。另查了 GitHub / Hugging Face 上相关仓库与权重的开放状态（2026-11-26 查询）。所有数字均出自所引论文摘要或正文；未核实的标「待确认」。

## 0. 一页结论

1. **我们的三条核心空白都还在，但每条的「邻居」都变多了**：
   - 听窗空闲算力 → 推理深度：多篇工作证明听的时候算力是闲的（ReFrame、Speculative Listening、Acoustic-to-Text KV 压缩），并把它花在**加速 / 检索 / 压缩**上；还没人把它花在**逐帧潜推理深度**上。半双工语音模型里的潜循环已有三篇（LoopSLM、AURAL、AdaLoop），全双工听窗内逐帧循环 + 帧预算停机仍空白。
   - 开口门 = 置信度 × 话权：**两个因子各自都已被证明能从冻结模型的残差流读出**——话权方向（initiative vector，2610.20763，Moshi 族含 PersonaPlex，提前 800 ms）与答错概率读出（Local or Escalate，2611.01639，MiniCPM-o 4.5，+27.1 分）。没有人把二者合成一个门。**这是最容易被抢发的一条，应提前做。**
   - 潜空间修正动力学：仍空白；但任务级「改需求 / 取消」已有基准（Joi-Bench-Task、Jarvis），推理级的中途注入基准仍无。
2. **显式思考线的原班人马换了架构**：RetroThinker 作者（Shih et al.）的新作 RUBATO（2610.14299）离开 Moshi，改用 Gemma-4 E4B + NanoCodec 交织单序列，给思考流独立时钟；并报告同步单时钟基线在未见解码速度下 Spoken GSM8K 跌到 1.7%。含义：在 Moshi 同步文本流上复现 RetroThinker 的价值下降，应改为「最小显式基线」。
3. **开口时机 RL 有了现成工具**：DuplexPO 官方代码 2026-11-03 开源（MIT，框架无关，`pip install duplexpo`）；Window Likelihood（2610.35581）指出朴素 GRPO 在停/不停决策上的梯度缺陷并给出精确积分目标；HiPLEX（2610.07727）在 Moshi / PersonaPlex 文本头上把 pad / epad / con 控制与内容分解训练。
4. **基座格局变化**：NVIDIA NemotronLabs VoiceChat 11B（2026-08-03 发布，开放权重 + NeMo 训练代码，与 FLAIR / DuplexPO 同一技术栈）；D2 把 Qwen3-Omni 改造成 12.5 Hz 全双工；「An LLM Is All You Need」用冻结多模态 LLM + 97M 适配器在约 30 GPU 小时内做成 80 ms 全双工。**更正蓝图一处事实：PersonaPlex 官方仓库只有推理代码，没有训练代码**；微调需走 moshi-finetune 或社区仓库（兼容性待确认）。
5. **评测生态成熟**：Full-Duplex-Bench 仓库持续维护（v1–v3），新增 InteractionBench、DuplexAct(-Bench，中英双语)、LateIntent-Bench（抢答率）、FD-LHB（长会话崩溃）、People Making Conversation 等，可直接拿来，自建部分可以收窄到「推理 + 时机 + 修正」。

## 1. 与五个合成部件的对照

| 部件（蓝图第三节） | 9 月判断 | 新进展 | 11 月判断 |
|---|---|---|---|
| 听时潜思考 | FLAIR 已有 | CounselPlex 在静默时更新短状态注入 PAD 位；JELAR（FLAIR 一作）把「非因果专家给潜目标」用于 LALM；AURAL / LoopSLM 半双工潜推理 | 仍可复用 FLAIR；「非因果专家后验」作为潜监督的做法被同组再次验证 |
| 帧内深度循环 + 预算停机 | 空白 | 听窗空闲被量化（Speculative Listening：95.3% 的块输出不受下一块音频影响）；循环训练经验（R 下界 ≥ 2、自适应 horizon、LoopRes） | **仍空白**，且前提（有空闲算力）被独立证实 |
| 开口门 | 一半 | c、f 两因子各自可读出；Window Likelihood / HiPLEX / DuplexPO 代码 | **合成门仍空白，紧迫度上升** |
| 自验证修正 | 一半 | DiffuPlex 回放已播内容、只改未播部分；Jarvis 版本化任务记录；SayWhen 把早说视为不可撤回承诺 | 任务级有了；**推理级潜修正仍空白** |
| 潜思考可观测 readout | 显式 CoT 上有参照 | Calibrated Latent Reader（CLR）+ 保形校准；潜推理忠实性分类法（2610.21182） | 读出工具更多；忠实性检验成为必做项 |

## 2. 按主题的论文摘要

### 2.1 边听边想 / 思考流与实时性（最相关）

- **RUBATO**（2610.14299，UT Austin，Shih / Peng / Harwath 等，2026-10-09）：给多流全双工模型的思考流分配独立位置时钟，只用两个极端预算（思考按音频速度走、配填充语 / 思考瞬时完成）训练，就能零样本插值到任意硬件解码速度。基座 Gemma-4 E4B-IT + NanoCodec 12.5 Hz（80 ms 帧）4 码本，交织单序列；合成数据 Spoken GSM8K 2,474 h、Spoken BBH 667 h（Qwen3 TTS）；2 节点 × 8 张 H200 训练。Spoken GSM8K：单时钟基线在插值速度下 1.7%，RUBATO-Full 48.7–51.1%，答案时间缩短 6.5 倍、首响时间不变；用户在模型边说边想时插话，RUBATO-Full 40.0–45.1%，基线完全失败。**对我们**：显式思考上界的最新参照；其「填充语占位」布局可直接在 Moshi 文本流上做；「同步单时钟」是我们原 Phase 0 显式基线的已知失败模式。
- **ReFrame**（2611.01835）：把全双工推理当作静默感知计算——双方都静默时投机多帧（MSS），用户说话时折叠已到的听帧并行处理（LFF），把省下的帧预算转给检索 / LLM 工作者（FBR）。5 个模型上 GPU 执行时间 −18.80~31.01%，非 PAD 文本一致率 96.92–100%；HaluEval 正确口语回答 86 → 205。**对我们**：「帧预算再投资」与我们「帧内循环」是同一资源的不同用法，必须作为对照与引用。
- **Speculative Listening**（2611.06982）：块交织全双工模型在听块空闲时假设下一块是静音预先解码；95.3% 的块不受下一块真实音频影响，88% 的变化发生在第一个输出 token。说话块提速 2.6–2.8 倍，工具调用块最高 23.4 倍，开口前解码延迟 −73% 至 74–241 ms。
- **Acoustic-to-Text KV Compression**（2609.31224）：利用「听时余量」（listening-time slack）把旧声学 KV 转成文本记忆，MiniCPM-o 4.5 峰值 KV −64.6%。
- **CounselPlex**（2610.32702）：在求助者静默时更新一个短「压力源状态」，并注入听时的 PAD 位置——最小化版本的「听时潜状态」。
- **Heartbeat Thinking**（2610.26233）：级联语音 Agent 中，用户更新输入时启动新的 Thinker 调用、但不打断进行中的推理与工具；FDB v3 工具覆盖率 +16 pt，最终回答延迟 −36.4%。
- **Diffuplex**（2610.17780，NVIDIA）：离散扩散全双工；AR 交互策略跟踪用户，扩散并行生成并精修内容；思考模式每次前向 13.0 token、1872 token/s；「何时说 / 说什么」在训练层面分离。代码与权重「即将发布」。
- **DiffuPlex**（2610.12214，另一组）：滚动掩码扩散，一次唤醒预测多帧；用户输入偏离时**保留已播内容、只修改未播未来**；1.46× / 1.59× 端到端提速。

### 2.2 语音模型里的潜推理 / 循环（半双工）

- **LoopSLM**（2609.37818）：循环 Transformer 复用一个 decoder block 做潜推理，每次循环带声学接地；对 CoT-SFT 推理准确率 +20 pt 以上、少生成 64.5% token、延迟减半；比 Qwen3-Omni-Thinking 延迟低 34 倍。
- **AURAL**（2610.01560）：潜空间多路径分布 + 联合预测未来状态块；AuralReason-683K（约 1,000 h，中英）；Qwen2.5-Omni 上首答 token 时间 1.22 → 0.10 s，难题自动使用更多潜步。
- **AdaLoop**（2610.06949）：插在音频编码器与 LLM 之间的循环块 + 学习停机，参数 < 3%，MMSU / MMAU-Pro / MMAR 平均 +2.9~3.8。
- **JELAR**（2609.34407，FLAIR 一作 Donghang Wu）：非因果专家构造答案感知查询，交叉注意 WavJEPA 表征生成潜推理目标；MMAU-mini +2.70、MMAR +9.10。
- **DeALR**（2611.15439）：测试时在潜空间回溯关键声学片段，置信度引导的策略梯度。

**判断**：「语音 LM + 潜循环」本身已不新；我们的差异化必须落在**全双工听窗内逐帧**与**帧预算停机**，并与上述三篇半双工工作对照。

### 2.3 开口时机 / 话权 / 承诺

- **Initiative vector**（2610.20763）：在 Moshika、Moshika-RL、PersonaPlex 上找到一个晚层残差流方向，无需训练与标注；它既能**读**（提前 800 ms 预判开口），也能**写**（缩放后说话占比从无引导的 21–30% 调到 6–12% 或 42–61%）。层间分析：「是否正在说」第一层可解码，「让出话权」证据在较早层达峰。**= 我们的话权因子 f。**
- **Local or Escalate?**（2611.01639）：冻结 MiniCPM-o 4.5，在其原生「听→说」转换时刻的隐状态上拟合逻辑回归失败读出，决定「立即答 / 转交强推理」；答案准确率 +27.1 pt，首答音频服务器时间 −31.5%；文本输入训练的探针在 L22 达 AUC 0.931（末层 0.366）。**= 我们的置信度因子 c。**
- **HiPLEX**（2610.07727）：把全双工文本策略分解为控制策略（pad / epad / con）与条件内容策略，时机优势只回传给控制因子、LLM judge 语义优势回传给内容因子；在 Moshi 与 PersonaPlex 上比 GRPO 更贴近人类轮转时长与附和率。
- **Window Likelihood**（2610.35581）：打断 vs 附和判别上，GRPO 主要是挪阈值而非提升判别；窗口内停止概率可由策略输出的几个停止概率精确积分，WL 采样词但对停止决策积分；HumDial-FDBench 四个开源模型上 F1 最好。文中评测了 Kyutai 为 PersonaPlex / Moshika 发布的 GRPO 检查点（Ohashi et al. 2026，arXiv 编号待确认）。
- **DuplexPO 代码开源**（github.com/LiYuxin44/DuplexPO_official，2026-11-03）：FCDR 奖励、关键窗口构造、事件级 GRPO 记录，框架无关，带 TRL / verl / NeMo RL 适配；论文检查点基于 NeMo Nemotron-VoiceChat 配方（Qwen2.5-7B + Parakeet + CosyVoice2），64 × A800 全参。
- **SayWhen**（2611.31101）：早说 = 不可撤回的公开承诺；定义 RFES（无悔早说率）；τ-Voice 30 个任务中 21 个实现无悔早说，在有早说的 22 个任务里音频比用户结束早 1.51 s。
- **Heard Enough to Act**（2610.34653，与 FLAIR 同组）：合成「最早可行动点」监督，26,694 段对话 / 786 h / 48 个领域；全模态模型逐块因果决策，正确调用平均领先轮末级联 1.8–2.0 s（τ² 上 1.1 s）；承诺开源管线。**= ζ / 可答点标签的现成构造法。**
- **HiThink Turn**（2609.34096）：「最小意图充分前缀」监督（LLM 判断 + 语音对齐），240 ms 块；打断成功率 89% → 98%，停止延迟 −60.9%。
- **LateIntent-Bench**（2610.00272）：共享歧义前缀 + 良性 / 有害续接的配对设计，定义抢答率 PRR（开口早于意图揭示）；3,136 个会话、4 个原生全双工模型。**其配对设计可直接借给 Phase 3 中途注入基准。**
- **PACT-SLM**（2609.38232）：主张部分语音评测要分开度量「动作身份」与「开口时刻」。
- 其他：XTurnix（文本轮转控制，代码开源）、VoxTurn（0.8B 多问题一次前向）、Omni-JEV（五类交互动作）、DuplexJev（冻结 LLM 单 token 决策，代码权重开源）、Coupled but Late（两个 PersonaPlex 对话时话权转移中位 400–560 ms，人类 137 ms）。

### 2.4 双脑 / 前后端协调（工程侧参照）

- **Jarvis**（2610.23804）：独立的协调脑 + 版本化任务记录，代码强制校验；τ-Voice 成功任务 29 → 192 / 278；FDB v3 Pass@1 69%（开源 9B 前端）vs GPT-Realtime 60%。
- **SALMONN-duo**（2609.34247）、**Duopra**（2611.25773，FDB v3 Pass@1 4.7% → 44.7%）、**Context Spanning**（2609.33443，帧预算内分块预填外部信息）。
- 对客服线（`realtime-customer-service`）最可借：Jarvis 的「任务版本号 + 播报前复核」与 Heartbeat 的「输入更新不打断进行中调用」。

### 2.5 基座与数据

| 名称 | 要点 | 开放状态（2026-11-26） |
|---|---|---|
| PersonaPlex-7B | Moshi 架构，80 ms；新增系统提示常驻上下文（兼作 attention sink），滑窗约 2.5 分钟 | 仓库 MIT、**仅推理代码**；权重 NVIDIA Open Model License（HF 需接受许可）；最近更新 2026-11-06 |
| moshi-finetune | LoRA，单 H100 峰值 39.6 GB；双声道 wav（左 = 模型，右 = 用户）+ 词级对齐 json | Apache-2.0；最近更新 2026-09-09 |
| NemotronLabs VoiceChat 11B | Nemotron Nano 9B v2（Mamba / Transformer 混合）+ 流式 FastConformer + TTS 解码器 + 独立工具通道；约 550k h 训练音频；FDB v1 合成停顿 TOR 0.153、轮转延迟 448 ms | 权重 OpenMDW-1.1；NeMo 训练脚本（`examples/speechlm2/s2s_duplex_train.py`）；仅英文 |
| D2（Qwen3-Omni-D2） | 半双工 → 全双工转换，12.5 Hz 下轮转成功 99.2%、延迟 521 ms、VoiceBench 70.1；单张 RTX PRO 6000 实时 | 代码 / 权重待确认 |
| An LLM Is All You Need（2611.14774） | 冻结多模态 LLM，只训 97M 适配器 + 新 token；80 ms 帧，停顿 / 让位 / 开口为词表 token + 有限状态机；四阶段课程约 30 GPU 小时（单张 B200）；talker 源自 PersonaPlex 谱系 | 代码待确认 |
| Apriel Voice 27B Preview | Gemma 4 26B-A4B，思考模式 Big Bench Audio 98.90、τ-Voice 65.51% | 开放；**半双工**，可作推理上界参照 |
| MultiTalk | 中英双语、多方、长时 Moshi 式模型；释出 57.6k h 合成数据与 MultiTalkBench（平均 32.6 分钟） | 数据已上 HF；模型权重待确认 |
| SmoothConv / DuplexConv | 普通话多方对话，共 2,100 h，参与者级同步音轨 | 公开 |
| Kezek | 单声道双人录音 → 每人一轨，约 230 h 音频 / GPU 小时 | 代码 + 权重开源 |

### 2.6 评测

FDB v1 / v1.5 / v2 / v3（仓库 2026-11-21 仍在更新，已适配 PersonaPlex）；InteractionBench（时机与口语任务准确率秩相关 ρ = 0.83；开源全双工模型 groundedness 仅 14–35%）；DuplexAct-Bench（中英 1,290 次试验、12 个系统）与 DuplexAct（4,691 例，含客服）；LateIntent-Bench（PRR）；FD-LHB（每个被测模型最终都会退化或耗尽上下文；IAP + DRP 无需重训即可缓解）；People Making Conversation（只有全双工模型会在停顿处保持沉默）；Joi-Bench-Task（需求变更后结果完成率最高仅 55%）；MultiTalkBench。

### 2.7 潜推理与循环（通用，影响 Phase 2 / 3 设计）

- **忠实性**：2610.21182 发现 COCONUT 在逻辑任务上答案在链开始前已可读、删链几乎不变；提出「表征什么 / 是否被使用 / 状态如何移动」三分法。2611.31015：辅助损失可让完全潜推理深 5 倍以上，且可藏匿目标而 CoT 无痕。→ Phase 3 必须做**删除 + 内容替换**两种因果检验。
- **固定 horizon 有害**：2611.24001 发现潜 CoT 跑满预设步数反而会降低准确率，估计剩余进展自适应截断，+7.2 pt、−29.0% 计算。→ 支持学习停机。
- **循环训练经验**：2611.29704 训练时循环次数下界必须 ≥ 2（{2,3,4} 最好）；LoopRes（2611.31094）在预训练 LLM 上加循环残差，Qwen3-1.7B 2 倍算力下比 SFT +29.1%；2610.15218 少跑循环会显著削弱拒答，随机深度训练可修复。
- **读出**：Calibrated Latent Reader（2611.32143），保形校准给覆盖率 / 误报率保证。

## 3. 对蓝图与计划的影响（详见 `06-route-final-2026-11-25.md`）

1. 更正：PersonaPlex「训练代码开放」→「权重开放、仅推理代码；微调走 moshi-finetune（兼容性待确认）」。
2. Phase 顺序：把两条「零训练即可检验」的假设（帧预算内 k 上限、c / f 两因子可读出）提到最前，作为新 Phase 0。
3. 显式基线：RetroThinker 三阶段复现降级；改用 RUBATO 的「填充语占位」布局做最小显式基线；RetroThinker 的 `[✔]/[✘]` 只在 Phase 3 作为显式修正对照。
4. RL 工具：DuplexPO 包 + Window Likelihood 目标 + HiPLEX 控制 / 内容分解。
5. 第二基座候选从 BayLing-Duplex 换为 NemotronLabs VoiceChat（与 FLAIR 同栈）或冻结 LLM thinker–talker 配方。
6. 评测：自建部分收窄到「推理 + 时机 + 修正」，交互能力直接用 FDB / DuplexAct / InteractionBench / LateIntent / FD-LHB。

## 名词释义与出处

| 名词 | 释义 | 出处 |
|---|---|---|
| FDX / FD-SLM（Full-Duplex Spoken Language Model，全双工语音语言模型） | 同时听与说、逐帧决定是否发声的语音模型 | [Moshi 2410.00037](https://arxiv.org/abs/2410.00037) |
| 思考流独立时钟（RUBATO） | 多流位置编码中给思考流单独计数，使其解码速度与音频帧率解耦 | [2610.14299](https://arxiv.org/abs/2610.14299) |
| TTA / TTFR（Time-to-Answer / Time-to-First-Response，答案时间 / 首响时间） | 从用户问题结束到说出答案 / 第一次发声的时间 | [2610.14299](https://arxiv.org/abs/2610.14299) |
| 听时余量（listening-time slack） | 听的帧在下一帧到来前处理完后剩下的计算时间 | [2609.31224](https://arxiv.org/abs/2609.31224) |
| 帧预算再投资（FBR, Frame-Budget Reinvestment） | 把静默期省下的帧时间分给检索 / LLM 工作者 | [2611.01835](https://arxiv.org/abs/2611.01835) |
| Initiative vector（主动性方向） | 晚层残差流中决定说话倾向的单一方向 | [2610.20763](https://arxiv.org/abs/2610.20763) |
| 失败读出（failure readout） | 冻结模型隐状态上的逻辑回归，预测本轮答案会不会错 | [2611.01639](https://arxiv.org/abs/2611.01639) |
| TOR（Take-Over Rate，接管率） | 用户停顿 / 附和时模型错误抢过话权的比例 | [Full-Duplex-Bench 2503.04721](https://arxiv.org/abs/2503.04721) |
| PRR（Premature Response Rate，抢答率） | 开口时刻早于决定意图的信息到达的比例 | [2610.00272](https://arxiv.org/abs/2610.00272) |
| RFES（Regret-Free Early Speech，无悔早说率） | 用户说完前就开口、且事后未被证伪的比例 | [2611.31101](https://arxiv.org/abs/2611.31101) |
| 最早可行动点（earliest actionable point） | 已听到的语音首次足以确定工具及其必需参数的时刻 | [2610.34653](https://arxiv.org/abs/2610.34653) |
| GRPO（Group Relative Policy Optimization，组相对策略优化） | 组内奖励归一化的策略梯度 RL | [DeepSeekMath 2402.03300](https://arxiv.org/abs/2402.03300) |
| FCDR（Factorized Conversational Dynamics Reward，因子化对话动态奖励） | DuplexPO 的时机奖励：开口高斯、附和平台、不停惩罚 | [2607.07148](https://arxiv.org/abs/2607.07148) |
| WL（Window Likelihood，窗口似然） | 对窗口内停止决策精确积分的训练目标，替代采样估计 | [2610.35581](https://arxiv.org/abs/2610.35581) |
| 循环 Transformer（looped transformer） | 同一组层重复执行 R 次以加深计算而不增参数 | [Ouro 2510.25741](https://arxiv.org/abs/2510.25741) |
| IAP（Initialization-Anchor Pinning，初始锚点固定） | 滑窗时保留第一个 KV 条目，防长会话崩溃 | [2610.32349](https://arxiv.org/abs/2610.32349) |
