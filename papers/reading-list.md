# 文献清单

完整清单（含基座、评测、训练工具、二手资料）见 `docs/01-research-notes-2026-09-15.md` §8；本文只列核心与后续新增。★ = 优先精读。编号可用 `https://arxiv.org/abs/<id>` 或 `https://www.alphaxiv.org/abs/<id>` 打开。

## 显式修正线（UT Austin / Meta）
- ★ RetroThinker: Enabling Retrospective Thinking in Speech LLMs — 2609.11864
- ★ Can Speech LLMs Think while Listening?（ICLR 2026）— 2510.07497

## 潜思考与开口时机线（NTU / StepFun / Mila）
- ★ The Silent Thought: … via Latent Reasoning（FLAIR，ICML 2026）— 2603.17837
- ★ Chronological Thinking in Full-Duplex SDLMs（CT-SDLM）— 2510.05150
- ★ Decoupling Conversational Dynamics in Full-Duplex Spoken Models through RL（DuplexPO）— 2607.07148
- Mind-paced Speaking: A Dual-Brain Approach — 2510.09592
- ★ StepAudio 3 Realtime Technical Report（量产参照）— 2609.14005

## 决策策略与可观测
- ★ Spoken Language Models that Think Aloud（边想边说：隐状态读出头 + 动态平衡状态机，Meta）— 2609.26488 · 分析见 `docs/04-think-aloud-2026-09-27.md`
- AsyncVoice Agent: Real-time Explanation for LLM Planning and Reasoning（ASRU 2025）
- Learning When to Think While Listening in LALMs（wait/think/answer 控制器）— 2605.27190
- When to Think, When to Speak: Learning Disclosure Policies（SxS）— 2605.03314
- AdaSR: Adaptive Streaming Reasoning with HRPO — 2606.14694
- Latent-IM: Latent Interaction Management for Speech LLMs — 2607.26928
- Liberating LLM Capabilities in Full-Duplex Speech Models（LWS，开源）— 2606.07547
- SHANKS — 2510.06917；STITCH — 2507.15375；Mini-Omni-Reasoner — 2508.15827

## 循环与潜推理
- ★ COCONUT: Training LLMs to Reason in a Continuous Latent Space — 2412.06769
- ★ Scaling up Test-Time Compute with Latent Reasoning: Recurrent Depth — 2502.05171
- ★ Ouro: Scaling Latent Reasoning via Looped Language Models — 2510.25741
- Training-Free Looped Transformers — 2605.23872
- Fixed-Point Reasoners — 2606.18206；Generative Recursive Reasoning — 2605.19376
- Depth-adaptive Inference of Looped LMs — 2608.09444；Adaptive Depth: Halting Gates — 2607.20519
- Mixture-of-Recursions — 2507.10524；Universal Transformers — 1807.03819
- Recurrent Looped Transformer — https://yifanzhang-pro.github.io/recurrent-looped-tranformer/
- Do Latent Tokens Think?（风险）— 2512.21711

## 基座与系统
- ★ Moshi — 2410.00037 · https://github.com/kyutai-labs/moshi-finetune
- ★ PersonaPlex — 2602.06053 · https://github.com/NVIDIA/personaplex
- ★ BayLing-Duplex — 2606.14528 · https://github.com/BayLing-Models/BayLing-Duplex
- ★ DuplexSLA — 2605.20755 · https://github.com/hyzhang24/DuplexSLA（权重待确认）
- TASTE2 — 2609.08956；Self-Listening — 2609.05592；Qwen3-Omni — 2509.17765
- 全双工综述（L0–L3）— 2606.19453；DuplexChat 数据 — 2607.04941

## 评测
- Full-Duplex-Bench — 2503.04721；FDB-v3 — 2604.04847；DuplexSLA-Bench — 见 DuplexSLA 仓库
- SpokenWOZ 类任务型对话；MMSU — 2506.04779；GSM8K — 2110.14168

## 2026-09-25 ~ 11-25 新增（分析见 `docs/05-arxiv-update-2026-11-25.md`）

### 思考流 / 听时余量
- ★ RUBATO: Decoupled Clocks Allow Full-Duplex Models to Think as Fast as They Can（RetroThinker 原班）— 2610.14299
- ★ ReFrame: Silence-Aware Compute Reclamation for Full-Duplex Speech Models — 2611.01835
- ★ Decode Before You Hear: Speculative Listening — 2611.06982
- Acoustic-to-Text KV Compression for Full-Duplex Speech Models — 2609.31224；CounselPlex — 2610.32702
- Heartbeat Thinking（听时投机推理与工具）— 2610.26233
- Diffuplex（NVIDIA，离散扩散全双工）— 2610.17780；DiffuPlex（滚动掩码扩散）— 2610.12214

### 语音潜推理 / 循环（半双工）
- ★ LoopSLM: Thinking in Depth, Speaking Directly — 2609.37818
- ★ AURAL: Adaptive Latent Reasoning with Joint Chunk — 2610.01560
- AdaLoop — 2610.06949；JELAR（JEPA 条件潜推理，FLAIR 一作）— 2609.34407；DeALR — 2611.15439

### 开口时机 / 话权 / 承诺
- ★ Reference-Guided Turn-Taking Style Transfer（initiative vector = 话权因子 f）— 2610.20763
- ★ Local or Escalate? Post-Training Expert Routing（失败读出 = 置信度因子 c）— 2611.01639
- ★ HiPLEX: Hierarchical Policy Factorization — 2610.07727
- ★ Window Likelihood for Interruptions and Backchannels — 2610.35581
- ★ DuplexPO 官方代码 — https://github.com/LiYuxin44/DuplexPO_official
- SayWhen（RFES）— 2611.31101；Heard Enough to Act（最早可行动点）— 2610.34653；HiThink Turn — 2609.34096；PACT-SLM — 2609.38232
- XTurnix — 2610.04400；VoxTurn — 2610.21150；Omni-JEV — 2611.13777；DuplexJev — 2610.02638；Coupled but Late — 2610.08683

### 双脑 / 协调
- Jarvis — 2610.23804；SALMONN-duo — 2609.34247；Duopra — 2611.25773；Context Spanning — 2609.33443；SteerablePlex — 2610.12201

### 基座与数据
- ★ NemotronLabs VoiceChat 11B — https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B（NeMo 训练代码）
- ★ D2: Full-Duplex SLMs from Half-Duplex Backbones — 2610.17124
- ★ An LLM Is All You Need: Data-Efficient Adaptation to Full-Duplex — 2611.14774
- Apriel Voice 27B Preview — 2610.40738；MultiTalk — 2609.36903；SmoothConv / DuplexConv — 2610.11150；Kezek — 2611.16933；Beyond Two Tracks — 2610.27109
- 长会话：FD-LHB — 2610.32349；Long-Session Degradation — 2610.34991

### 评测
- ★ LateIntent-Bench（PRR）— 2610.00272
- InteractionBench — 2611.02430；DuplexAct-Bench — 2609.39446；DuplexAct — 2610.17738；People Making Conversation — 2610.12802；DyaFDB — 2610.08125；Joi-Bench-Task — 2611.12118

### 潜推理通用（忠实性 / 循环训练）
- ★ Does Latent CoT Actually Reason? A Unifying Taxonomy — 2610.21182
- ★ Rethinking Fixed-Horizon Latent Reasoning — 2611.24001
- Loop-Count Schedules in Looped Transformers — 2611.29704；LoopRes — 2611.31094；Running Fewer Loops Removes Refusal — 2610.15218
- Calibrated Latent Reader — 2611.32143；Can Latent Reasoning Drive Outputs Without a Trace? — 2611.31015；Spherical Fixed-Point Reasoners — 2610.25646
