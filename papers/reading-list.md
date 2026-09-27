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
