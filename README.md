# think-while-listening

**边听边想的全双工语音模型**研究项目。目标是训练一个像人一样工作的语音对话模型：

1. **边听边想**（think-while-listening）——用户说话过程中就形成并持续更新推理状态；
2. **增量修正**（incremental revision）——新输入到达后修正已有推理，而不是推倒重来；
3. **开口时机**（reply onset）——由对答案的置信度与话权可用性共同决定何时开口，而不是由"用户是否说完"决定。

这是一个独立的科研项目，与产品仓库分离：机制研究在这里做；应用落点有两个——具身/机器人语音交互（`coffee brain`、`duplex-voice-agent`）与客服电话（`realtime-customer-service`），两边各留一个迁移实验。

## 从这里开始读

| 材料 | 本地文件 | 线上页面 |
|---|---|---|
| **研究蓝图**（成就地图 · 合成点 · 目标模型 · Phase 0–3 · 基座/数据/算力 · 文献） | `docs/blueprint/research-blueprint.html` | https://claude.ai/artifact/MSST9rpFuv9Pfk77BFtRdE |
| 研究历程恢复（按日期的结论摘要） | `docs/00-research-recap.md` | — |
| 研究笔记 2026-09-11~15（RetroThinker 线、基座与资源） | `docs/01-research-notes-2026-09-15.md` | — |
| 合并分析 2026-09-15（两条线对照、FLAIR 重叠度、六条修正） | `docs/02-merged-analysis-2026-09-15.md` | — |
| StepAudio 3 分析 2026-09-20（量产参照） | `docs/03-stepaudio3-2026-09-20.md` | — |
| Think Aloud 分析 2026-09-27（边想边说：readout 参照、工程可借项） | `docs/04-think-aloud-2026-09-27.md` | — |
| arXiv 进展追踪 2026-11-25（9 月底至今 539 篇筛 70 篇：思考流、听时余量、两因子读出、基座与评测） | `docs/05-arxiv-update-2026-11-25.md` | — |
| **研发路线定稿建议 2026-11-25**（三条可证伪假设、Phase 重排、基座与评测定稿、待确认项） | `docs/06-route-final-2026-11-25.md` | — |
| 讲义一《从 Prefill 到全双工》（推理循环 / KV cache / 语音模型三架构） | `docs/lectures/01-from-prefill-to-full-duplex.html` | https://claude.ai/code/artifact/3390d889-bc7f-466c-b054-5afb916b0cc1 |
| 讲义二《从 Transformer 到全模态》（架构演进 / RL / 多模态） | `docs/lectures/02-from-transformer-to-omni.html` | https://claude.ai/code/artifact/b45da51a-86a3-4634-a701-4957992db05d |
| 《LLM 部件手册》（技术词条库） | `docs/lectures/03-llm-parts-manual.html` | https://claude.ai/code/artifact/957ea554-e2bd-4764-826b-287588ab6388 |
| 分阶段实验计划（含勾选清单） | `plan/phases.md` | — |
| 文献清单（★ 优先精读） | `papers/reading-list.md` | — |

HTML 文件是页面片段（无 `<html>/<body>` 外壳），直接用浏览器打开即可阅读；线上页面为私有 Artifact，更新时以本地文件为源。

## 目录

```
docs/        研究笔记、分析、蓝图与讲义源文件
plan/        分阶段实验计划
papers/      文献清单
experiments/ 实验代码与配置（数据与模型权重不入库，见 .gitignore）
```

## 当前状态（2026-11-25）

- 9 月底至今的进展没有覆盖三条空白，但证实了两条前提：听窗有空闲算力；开口门的置信度、话权两因子各自可从冻结模型残差流读出（见 `docs/05`）。
- 路线定稿建议（`docs/06`）：新 **Phase 0 = 冻结 PersonaPlex 上的零训练探针**（帧预算内循环次数上限 + 两因子组合门离线证据）；显式基线瘦身为 RUBATO 填充语占位布局；RL 用 DuplexPO 官方包 + Window Likelihood。
- 横切管线骨架在 `experiments/twl/`（数据剧本 → 双声道 → moshi-finetune 格式；VAD 时机指标；答案抽取）。
- 更正：PersonaPlex 官方仓库只有推理代码，微调走 moshi-finetune（兼容性待确认）。
- 待确认：GPU 算力、第二基座、LLM / TTS 选型。

### 2026-09-20 状态（存档）

- 文献与方向已收敛（见蓝图第 2–3 节）：五个部件中「听时潜思考」可直接复用 FLAIR；「帧内深度循环 + 预算停机」「潜思考可观测」是空白；「自验证修正」「开口门」各有一半。
- 下一步是 **Phase 0**：在 PersonaPlex 上复现 RetroThinker，并做「显式不截断 / 显式截断 / 潜继续」三种思考放置策略的 accuracy–latency 对照；评测集与双通道数据管线从第一天开始建。
- 资源判断：一张 80GB 卡（LoRA）可完成 Phase 0–2；数据几十到几百小时合成；瓶颈是任务设计与监督信号，不是算力。

## 相关仓库

- `~/dev/projects/duplex-voice-agent` —— 全双工语音 Agent 网关（工程，基于云端模型），本研究的具身侧落点之一。
- `~/dev/npm/realtime-customer-service` —— AI 语音客服系统（工程，级联架构），本研究的客服侧落点；其「抢跑 + 观察窗 + redo」机制是本研究的工程起点。
