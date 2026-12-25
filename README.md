# think-while-listening

**边听边想的全双工语音模型（Think-While-Listening Full-Duplex Spoken Reasoning Model）**研究与实验仓库。

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](experiments/pyproject.toml)
[![Stage: Phase 1 Complete](https://img.shields.io/badge/Stage-Phase%201%20Complete-2EA44F.svg)](docs/11-phase1c-results-2026-12-18.md)

---

## 一、研究目标与核心问题

本项目致力于训练一个在连续全双工语音流（12.5 Hz，每帧 80 ms）上工作的对话推理模型，使其同时具备三项能力：

1. **边听边想（Think-While-Listening）**：在用户说话过程中及句间停顿期就持续更新潜推理状态，利用听帧内的空闲算力做额外思考循环；
2. **增量修正（Incremental Revision）**：当后续语音补充或推翻前置条件时，在潜空间增量修正推理结论而非推倒重算；
3. **双因子开口时机（Confidence × Initiative Reply Onset）**：由内部置信度/可答就绪度 $c_t$ 与话权可用性 $f_t$ 共同决定何时开口，而非机械依赖 VAD（语音活动检测）判断「用户是否说完」。

> **直观例子**：用户先说「我开的是 2024 款问界 M9，只贴车衣不贴窗膜，」（停顿 0.8 秒），随后补充「请问这款车衣多少钱？」。全双工模型若仅靠听觉停顿判断，就会在条件不全时过早插话（Premature Response）；理想模型应在第一段停顿期憋住不乱报价、利用停顿算力预备条件状态，待「车衣多少钱」这一可答点到达并确认就绪后再低延迟回应。

研究机制在本仓库独立验证，后续主要面向**具身/机器人语音交互**与**实时电话客服**两类全双工应用迁移验证。

---

## 二、Phase 0 实证亮点（冻结 PersonaPlex-7B，RTX 4090D）

已完成全部零训练探针验证，完整实验报告与全部可复现数据见 [docs/07-phase0-results-2026-12-01.md](docs/07-phase0-results-2026-12-01.md)：

| 实验维度 | 核心实测结果 | 对下一阶段的决策意义 |
|---|---|---|
| **80 ms 帧预算与动态执行** | 开启静态 CUDA Graph 时，主干中段 16 层（`layers[8:24]`）循环 $k=1,2,3,4$ 次的听帧整步 p95 分别为 **`42.39 / 55.50 / 69.28 / 81.71 ms`**（实测上限 **$k_{\max}=3$**，仍余 `+10.72 ms`）；动态关闭主干 CUDA Graph 会额外引入 `16.09~21.52 ms` 启动开销（若连 Depformer 一并关 Graph 更飙至 `153.21 ms`）。 | Phase 2 听时动态循环必须**预捕获多份静态 CUDA Graph（$G_{k=1,2,3}$）按帧分派**。 |
| **基线诊断与自建基准 `Spoken-M1`** | 多步口语 GSM8K 在 7B 无 CoT 冻结基座上触底（`question_last` 40 题 `2.50%`、`question_first` 80 题 `3.75%`，`PRR` 高达 `0.80~0.975`）；自建 60 题平衡算术基准 `Spoken-M1` 原生 `k=1` 准确率达 **`36.67%`（22/60）**，其中 `delayed_easy` 为 **`70.0%`（14/20）**、`delayed_hard` 为 `5.0%`（1/20），整体 `PRR = 0.6833`。 | `Spoken-M1` 成功拉开可读实验梯度，作为 Phase 1 控抢答与推理强化基准。 |
| **零训练听帧中段循环对照** | 在 `Spoken-M1` 前 30 题配对（10+10+10）上，直接对冻结权重重复中段层 $k=2,3$ 虽让首句条件全齐的 `immediate_easy` 准确率升至 **`30% → 40% → 50%`**，但未受训的残差回退使模型在第 0 帧滑入通用寒暄吸引子，总 `PRR` 升至 **`1.00`**、`delayed_easy` 跌至 `20%~30%`。 | 证实**算力空间存在但不可无训硬循环**，必须进入 SFT/潜推理适配训练。 |
| **残差流双因子线性探针** | 5 折交叉验证 OOF ROC-AUC：话权方向 $f_t$（未来 800 ms 开口预判）一致在 **Layer 28** 达峰（`Spoken-M1` **`0.9174`**、GSM8K **`0.8832`**）；置信度能力 $c_{\mathrm{comp}}$（`user_end` 预测对错）在 **Layer 31** 达 **`0.7835`**、可答就绪 $c_{\mathrm{read}}$ 达 **`0.9188`**。 | 明确 Phase 1 门控读出头的先验层索引（L28 / L31），同时离线无约束硬切暴露的初帧分布外误触发说明必须接入在线静音闭环训练。 |

### Phase 1A 实证亮点（单卡 RTX 4090 24 GB LoRA 微调与重校准门，2026-12-07）

完整实验设置、消融与案例对比见 [docs/09-phase1a-results-2026-12-07.md](docs/09-phase1a-results-2026-12-07.md)：

| 实验组 / 对比维度 | 核心实测结果（`Spoken-M1` 60 题, `k=1`） | 关键发现 |
|---|---|---|
| **`p1a_filler_think_seq_v2` (★ 最优)** | 总准确率 **`48.33%`**（开口样本内 **`80.6%`**, `29/36`），**`PRR = 0.0000`**（0 抢话），`TOR = 0.0875`，中位延迟 **`+0.36 s`**；`immediate_easy = 75.0%`、`delayed_hard = 35.0%`（vs Phase 0 `5.0%`, ×7） | 在 `24 GB` 单卡上仅 `19.53 GB` 峰值显存与 `￥9.11` 总耗即验证了「占位语 + 静音低速思维链」可大幅提智且零抢话（仅遗留 40% 保守静默待 Phase 1B DuplexPO 消除）。 |
| **同超参对照 `p1a_answer_only_v2`** | 准确率跌至 **`0.00%`（0/60）**，开口覆盖率萎缩至 `21.67%` | 证实在强力抑抢话纠偏下，显式 CoT 脚手架是保住算术推理链条的严格必要条件。 |
| **重校准 `OnlineTwoFactorGate` (5 折 OOF)** | SFT 后 **Layer 28** 话权方向 AUROC 升至 **`0.9477`**（`+3.03 pt`）；`lock=True, consec=2` 将 `v2` 开口覆盖率推高至 **`66.67%`**（`Acc = 45.0%`, `PRR = 0.075`, `Latency_p50 = +0.18 s`），并在 Phase 0 基座上将 `PRR` 从 `0.9667` 压至 `0.0455` | 彻底解决 Phase 0 遗留的首帧分布外误触发问题。 |

### Phase 1B 实证亮点（前缀对齐前向与单卡 `DuplexPO` GRPO 边界诊断，2026-12-16）

完整实验设置、坍塌诊断与全量对照见 [docs/10-phase1b-results-2026-12-16.md](docs/10-phase1b-results-2026-12-16.md)（RTX 4090，实花 `￥7.49`，累计余额 `￥524.84`）：

| 实验组 / 对比维度 | 核心实测结果 | 关键发现 |
|---|---|---|
| **102 帧前缀对齐 + 单卡 GRPO 闭环** | 与 `LMGen.step` 前 6 步文本 logits 最大差 **`0.0703~0.1250`**（1 `bf16` ULP）；子进程 CUDA Graph（`p95 <= 38.02 ms`）+ CPU 切参考权重，峰值仅 `19.47 GB` | 验证单卡 24 GB 完全胜任 PersonaPlex-7B `DuplexPO` 强化学习闭环。 |
| **`p1b_prefix_sft` / `p1b_duplexpo` v1** | `p1b_prefix_sft` 贪心 `0/60` 静默；v1 3 轮 GRPO 训练期 `resp: 1.000 -> 0.0703 -> 0.0078` | 定位出「13:1 静音 `audio_loss`」与「错答/抢答负优势淹没 `pad=3`」两类**静默坍塌（Silence Collapse）**机制。 |
| **`p1b_duplexpo_v2`（`--no-penalize-spoken-wrong`）** | 训练期稳定收敛（R1→R2：`resp 0.9896 -> 0.8958`, `pause_fa 0.2794 -> 0.2432`, `kl_loss=0.0039`）；贪心评测 `resp=30.0%`, `Acc=21.67%`, **`PRR=0.0000`** | 彻底消除训练期崩盘，但仍凸显混合温度 `miss` 锚点与起声窄窗的必要性。 |

### Phase 1C 收官实证亮点（LoRA 增益校准、混合温度 `DuplexPO v3` 与 `Spoken-GSM8K` 泛化，2026-12-18）

完整实验机制、帕累托对照与精确账单核验见 [docs/11-phase1c-results-2026-12-18.md](docs/11-phase1c-results-2026-12-18.md)（RTX 4090，实花 `￥3.85 <= ￥4.20`，账户余额 `￥520.99`）：

| 实验组 / 对比维度 | 核心实测结果 | 关键发现 |
|---|---|---|
| **Tier 1B · `tier1_scale24` (★ 最高准确率/覆盖率)** | `Spoken-M1` 60 题：**`Acc = 66.67%`（40/60，较基座 `+30.00 pt`）**，**`resp = 93.33%`（56/60）**，**`Latency_p50 = +0.16 s`**，`PRR = 0.1250`（降 `81.7%`）；**`delayed_easy = 90.0%`、`delayed_hard = 70.0%`（×14）** | 零训练将 `p1a_v2` 融合增益校准至 `0.75x`（`scale=24.0`），证实低秩子空间已内化延迟算术 CoT，满增益下的 40% 沉默纯属起声阈值过阻尼。 |
| **Tier 3 · `tier3_duplexpo_v3` (★ 最优零抢话 RL)** | `Spoken-M1` 60 题：**`PRR = 0.0000`（0 抢话）**，**`resp = 75.00%`（较 `p1a_v2` `+15.00 pt`）**，`Acc = 46.67%`，**`delayed_hard = 50.0%`（`+15.0 pt`）**，`Latency_p50 = +0.34 s` | 混合温度 `(0.0, 0.35, 0.6, 0.85)` 捕获 `9/64` 条真贪心 `miss` 锚点 + 32 帧起声窄窗梯度，首次让单卡 RL 在零抢话下正向拉升贪心开口率与延迟难题准确率。 |
| **OOD 泛化 · `Spoken-GSM8K` (`question_last` 40 题)** | **`PRR = 0.0000`**（vs Phase 0 基座 **`0.8000`**），**`TOR = 0.0000`**，`resp = 62.50%`，**`Latency_p50 = +0.26 s`**（`Acc = 0.00%` vs 基座 `2.50%`） | 话轮等待与准时开口机制零样本完美迁移至多句长故事应用题；多步数学推理能力边界清晰锚定 Phase 2 听帧潜循环（$k \in \{1,2,3\}$）。 |

---

## 三、分阶段路线图（Phase 0–3）

详细可证伪假设与检查清单见 [plan/phases.md](plan/phases.md) 与 [docs/06-route-final-2026-11-25.md](docs/06-route-final-2026-11-25.md)：

| 阶段 | 核心目标 | 当前状态 | 关键文档 |
|---|---|---|---|
| **Phase 0** | 冻结 PersonaPlex 零训练探针（帧预算上限 + 双因子线性读出） | **已完成（2026-12-01）** | [docs/07-phase0-results-2026-12-01.md](docs/07-phase0-results-2026-12-01.md) |
| **Phase 1** | 最小显式思考基线（RUBATO 占位 vs 零延迟截断）+ 在线双因子开口门训练（SFT & DuplexPO GRPO） | **已完成（2026-12-18）**：`tier1_scale24` (`Acc=66.67%, resp=93.33%`) & `tier3_duplexpo_v3` (`PRR=0.000, resp=75.0%`) | [docs/11](docs/11-phase1c-results-2026-12-18.md) · [docs/10](docs/10-phase1b-results-2026-12-16.md) · [docs/09](docs/09-phase1a-results-2026-12-07.md) |
| **Phase 2** | 潜空间思考 + 多静态 CUDA Graph 帧内自适应深度循环（$k \in \{1,2,3\}$）+ 共享退出门 | 待启动 | [plan/phases.md](plan/phases.md) |
| **Phase 3** | 中途信息注入与修正动力学因果检验（`inject_contra` / `inject_new`） | 待启动 | [plan/phases.md](plan/phases.md) |

---

## 四、快速开始（Quick Start）

### 1. 安装实验包并运行本地单元测试

```bash
cd experiments
pip install -e ".[dev]"
pytest -q
```

### 2. 生成 `Spoken-M1` 可控基准与推理/分析工具

```bash
# 生成 60 题平衡算术基准 Spoken-M1（Immediate-Easy / Delayed-Easy / Delayed-Hard 各 20 题）
python phase0/make_spoken_m1.py --out data/raw/spoken_m1_60.jsonl

# 合成双声道语音与对齐 JSON（支持 CosyVoice3 本地 / API 或测试 dummy 模式）
python -m twl.data.build \
  --input data/raw/spoken_m1_60.jsonl \
  --out data/spoken_m1_qlast \
  --role eval --layout question_last --sentence-gap 0.8 \
  --tts dummy

# GPU 端运行帧耗时测试、隐状态抽取与循环对照（详见 experiments/phase0/README.md）
python phase0/personaplex_probe.py timing --k 1 --input-wav sample.wav --out runs/p0_timing_k1.json
python phase0/analyze_probes.py \
  --data data/spoken_m1_qlast \
  --states-dir runs/states_m1 \
  --transcripts runs/states_m1/asr.jsonl \
  --out runs/analysis_spoken_m1.json
```

更多脚本说明与端到端一键脚本见 [experiments/README.md](experiments/README.md) 与 [experiments/phase0/README.md](experiments/phase0/README.md)。

---

## 五、仓库目录与阅读索引

```text
├── docs/          调研历程、技术分析、阶段实证报告、蓝图与讲义
├── plan/          分阶段实验计划与进度勾选清单
├── papers/        重点论文追踪与精读清单
├── experiments/   全双工双声道合成、时机评测、探针提取与门控分析代码（数据与权重不入库）
├── LICENSE        MIT 开源协议
└── README.md
```

| 材料 | 路径 | 内容摘要 |
|---|---|---|
| **研究蓝图（HTML）** | [docs/blueprint/research-blueprint.html](docs/blueprint/research-blueprint.html) | 目标与假设、三条研究线、合成点、目标模型帧流、Phase 0–3 全局图景 |
| 研究历程恢复 | [docs/00-research-recap.md](docs/00-research-recap.md) | 按日期梳理项目起点、文献调研、路线修订与阶段实测摘要 |
| **研发路线定稿建议（2026-11-25）** | [docs/06-route-final-2026-11-25.md](docs/06-route-final-2026-11-25.md) | 三条可证伪假设、Phase 0–3 重排、基座与评测定稿 |
| **阶段零实证报告（2026-12-01）** | [docs/07-phase0-results-2026-12-01.md](docs/07-phase0-results-2026-12-01.md) | 4090D $k_{\max}=3$ 帧预算、Spoken-M1 无训循环对照、L28/L31 双因子探针实测 |
| **Phase 1 实证报告（2026-12-07）** | [docs/09-phase1a-results-2026-12-07.md](docs/09-phase1a-results-2026-12-07.md) | 单卡 24 GB RTX 4090 LoRA SFT 消融（`Acc 48.33%`, `PRR 0.0000` vs 纯答案 `0.00%`）与重校准在线门验证 |
| **Phase 1B 实证报告（2026-12-16）** | [docs/10-phase1b-results-2026-12-16.md](docs/10-phase1b-results-2026-12-16.md) | 102 帧系统提示前缀对齐、单卡 `DuplexPO` GRPO 闭环跑通与静默坍塌机制诊断 |
| **Phase 1C 收官实证报告（2026-12-18）** | [docs/11-phase1c-results-2026-12-18.md](docs/11-phase1c-results-2026-12-18.md) | LoRA `0.75x` 增益校准（`Acc 66.67%, resp 93.33%`）、混合温度 `DuplexPO v3`（`PRR 0.000, resp 75.0%`）与 `Spoken-GSM8K` 话轮泛化 |
| **Phase 1 设计与兼容审计（2026-12-02）** | [docs/08-phase1-design-2026-12-02.md](docs/08-phase1-design-2026-12-02.md) | `moshi-finetune` × `PersonaPlex-7B` × `DuplexPO` 源码兼容矩阵与 2,400 条训练配方 |
| 分阶段实验计划 | [plan/phases.md](plan/phases.md) | 横切管线与 Phase 0–3 检查清单及最新勾选项 |
| 文献清单 | [papers/reading-list.md](papers/reading-list.md) | arXiv 核心论文索引与精读笔记 |
| 早期研究与基座分析笔记 | [docs/01](docs/01-research-notes-2026-09-15.md) · [02](docs/02-merged-analysis-2026-09-15.md) · [03](docs/03-stepaudio3-2026-09-20.md) · [04](docs/04-think-aloud-2026-09-27.md) · [05](docs/05-arxiv-update-2026-11-25.md) | RetroThinker、FLAIR、StepAudio 3、Think Aloud 及 arXiv 最新进展梳理 |
| 内部背景讲义与手册（HTML） | [讲义一](docs/lectures/01-from-prefill-to-full-duplex.html) · [讲义二](docs/lectures/02-from-transformer-to-omni.html) · [部件手册](docs/lectures/03-llm-parts-manual.html) | 《从 Prefill 到全双工》《从 Transformer 到全模态》《LLM 部件手册》 |

---

## 六、开源协议与第三方声明

- 本仓库全部原创代码、实验脚本与研究文档均采用 [MIT License](LICENSE) 开源发布。
- 本仓库不包含任何第三方模型权重、语音合成产物或外部基准原始数据；实验中所涉及的第三方模型与数据集（包括但不限于 `nvidia/personaplex-7b-v1`、`Fun-CosyVoice3-0.5B`、`kyutai-labs/moshi-finetune`、`DuplexPO` 及 GSM8K 等）版权与使用条款均归各自原作者或发行方所有，复现实验时请自行遵照其上游开源/模型许可协议获取与使用。
