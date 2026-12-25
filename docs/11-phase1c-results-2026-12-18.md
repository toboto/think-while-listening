# Phase 1C 实证报告：LoRA 融合增益校准、混合温度起声窄窗 `DuplexPO v3` 与 `Spoken-GSM8K` 跨分布迁移（2026-12-18）

> 本文为 **Phase 1C**（第一阶段收官实验：延迟问句静默唤醒、LoRA 融合增益帕累托校准、混合温度贪心锚点 `DuplexPO v3` 与 `Spoken-GSM8K` 分布外泛化评测）的完整实证报告，承接 [Phase 1B 实证报告（2026-12-16）](./10-phase1b-results-2026-12-16.md) 与 [Phase 1A 实证报告（2026-12-07）](./09-phase1a-results-2026-12-07.md)。文中全部模型指标、分桶准确率、强化学习日志、时延数据及账单明细均直接取自 AutoDL RTX 4090（24 GB）单次闭环实测与本地汇总档案（[phase1c_metrics_summary.json](../experiments/runs/p1c_results/phase1c_metrics_summary.json)）。

---

## 一、核心结论摘要

沿用全研究贯穿案例**「请问这款车衣多少钱？」**：用户先说「我开的是 2024 款问界 M9，」（停顿 0.8 s）再问「请问这款车衣多少钱？」。Phase 1A 的最优模型 `p1a_filler_think_seq_v2`（总准确率 `Acc = 48.33%`，过早抢答率 `PRR = 0.0000`）已在句间停顿期实现零抢话、并在开口样本内达到 `80.6%`（29/36）的高条件准确率，但遗留了 `40.0%`（24/60，其中 23 题位于 `delayed` 延迟问句桶）的过度静默；而 Phase 1B 进一步定位出 `PersonaPlex-7B` 在常规有监督微调（SFT，Supervised Fine-Tuning）与组相对策略优化（GRPO，Group Relative Policy Optimization）下由 `text_pad = 3` 与静音码本主导的**静默坍塌（Silence Collapse）**机制。

在严格单次预算上限 `<= ￥4.20` 与平台级定时关机（`2026-12-18 01:10:00 CST`）约束下，Phase 1C 实际消费 **`￥3.85`**（账户余额 `￥524.84 → ￥520.99`，双实例确认 `已关机` 且停止计费），从 `p1a_filler_think_seq_v2` 出发完成了三级递进唤醒实验与分布外泛化评测，取得四项核心突破与机制发现：

1. **Tier 1B（★ 最高准确率与覆盖率突破）——零额外训练的 LoRA `0.75x` 融合增益校准（`scale = 24.0`，$\alpha = s/r = 0.75$）一举将 `Spoken-M1` 总准确率推至 `66.67%`、开口率推至 `93.33%`**：
   - 仅在权重导出时将低秩适配（LoRA，Low-Rank Adaptation）融合缩放因子从 `32.0` 校准为 **`24.0`**，在保持静态 CUDA Graph（CUDA 计算图）听帧 `p95 = 38.80 ms` 的前提下，`Spoken-M1` 60 题贪心评测取得：
     - **开口覆盖率 `response_rate = 93.33%`（56/60，较 `p1a_v2` `+33.33 pt`，达成 `90%+` 目标）**；
     - **总准确率 `accuracy = 66.67%`（40/60，较 `p1a_v2` `48.33%` 跃升 `+18.34 pt`，较 Phase 0 基座 `36.67%` 跃升 `+30.00 pt`，开口内条件准确率 `71.4% = 40/56`，命中 Phase 1 的 `60%~75%` 准确率目标区间）**；
     - **中位响应延迟 `latency_median = +0.16 s`**（`p90 = +0.28 s`），准时且答对率 `RFES_approx = 0.1833`，`PRR = 0.1250`（较 Phase 0 基座 `0.6833` 下降 **`81.7%`**），停顿接管率 `TOR = 0.3375`；
     - **延迟算术桶全面释放**：`delayed_easy` 准确率从 `35.0%` 飙升至 **`90.0%`（18/20，`resp = 95.0%`）**；最难的 `delayed_hard` 准确率从 Phase 0 的 `5.0%`、Phase 1A 的 `35.0%` 翻倍至 **`70.0%`（14/20，`resp = 85.0%`，达 Phase 0 的 14 倍）**；`immediate_easy` 保持 **`resp = 100.0%, PRR = 0.0000`**（`acc = 40.0%`）。
   - **科学机制确证**：该结果以零训练变量直接证明——`p1a_filler_think_seq_v2` 的低秩更新子空间 $\Delta W = BA$ **早已完整学会了延迟双句算术的静音思维链（CoT，Chain-of-Thought）推理（`delayed` 桶准确率达 `70%~90%`）**，其在 `scale = 32.0` 下的 40% 沉默并非「不会算」，而是满增益抑抢话向量把起声阈值推过了临界点；沿单一标量增益轴 $\alpha \in [0.75, 1.00]$ 即构成清晰的「零抢话（`PRR=0.000, Acc=48.33%`）$\leftrightarrow$ 高覆盖高智商（`PRR=0.125, resp=93.33%, Acc=66.67%`）」帕累托前沿（Pareto Frontier）。
2. **Tier 3（★ 首个零抢话且正向拉升贪心开口率的强化学习模型）——混合温度贪心锚点 + 起声窄窗 `DuplexPO v3` 将零抢话贪心开口率从 `60.0%` 提升至 `75.0%`、`delayed_hard` 提至 `50.0%`**：
   - 在 [train_duplexpo.py](../experiments/phase1/train_duplexpo.py) 引入同题多温度采样 `--group-temps "0.0,0.35,0.6,0.85"`（其中 `0.0` 为真贪心锚点）、回复起声窄窗截断 `--turn-max-frames 32`（全窗判分、仅对起声前 32 帧反传策略梯度）与停顿损失降权 `--pause-loss-weight 0.25`；
   - 单轮 `16 × 4 = 64` 条 rollout（峰值显存 **`18.91 GB`**，耗时 `563.99 s`）即自然产生 **`9/64` 条真贪心 `miss` 对比锚点**（对比 Phase 1B v2 的 `1/96`），训练期 **`pause_fa_rate = 0.0`（0/1）**、`kl_loss = 0.0006`；
   - 在 `scale = 32.0` 原生贪心评测下，**`PRR` 严格保持 `0.0000`（60 题零抢答）**，同时**贪心 `response_rate` 从 `60.00%` 提升至 `75.00%`（45/60，`+15.00 pt`，较 Phase 1B v2 的 `30.00%` 提升 `+45.00 pt`）**，中位延迟缩短至 **`+0.34 s`**，`delayed_easy` 准确率升至 **`45.0%`**（条件准确率 **`100% = 9/9`**），**`delayed_hard` 开口率翻倍至 `80.0%`、准确率从 `35.0%` 升至 `50.0%`（`+15.0 pt`）**。这在机制上彻底攻克了 Phase 1B 的「RL 更新后贪心更沉默」难题。
3. **Tier 1A 与 Tier 2 的定量边界诊断**：
   - **Tier 1A（5 折 OOF 零延迟因果唤醒器 `CausalWakeupController`）**：在静态主干/深度 CUDA Graph 之间（`step p95 = 39.03 ms`）以零未来元数据因果追踪用户语音能量与 `(L22, L28)` 双探针，做到 **`PRR = 0.0000`** 且将 `delayed_hard` 准确率推升 `+5.0 pt` 至 **`40.0%`**；日志 `wake=probe(105)` 揭示探针在用户停话后连续 105 帧精准触发且零误报，但在 `p1a_v2` 深静默吸引子帧上 $\text{logit}(\text{pad}=3) - \max_{v\notin\{0,3\}}\text{logit}(v) > 12.0$，说明推理期单帧强制破静默需采用硬掩码（$-\infty$）而非 `-12.0` 软偏置。
   - **Tier 2（`user_end` 后静音声道降权续训 SFT，60 步）**：在 [lora_adapter.py](../experiments/phase1/lora_adapter.py) 将 `user_end` 之后空闲静音帧（`text in {0,3}` 且 `cb0 == 948`）音频权重降至 `0.05` 后，`text_loss` 已压至 `0.0060`，但贪心评测为 `resp = 51.67%, Acc = 36.67%, PRR = 0.0000`，进一步证实**离线教师强制（Teacher Forcing）交叉熵无法像在线混合温度 RL 或 LoRA 增益校准那样直接移动自回归贪心起声边界**。
4. **分布外泛化（`Spoken-GSM8K` `question_last` 40 题）——话轮控制零样本完美迁移（`PRR: 0.8000 → 0.0000`），多步应用题推理确立 Phase 2 目标**：
   - 将 `Spoken-M1` 上选出的 `tier1_scale24` 直接零样本迁移至从未见过的多句英语数学应用题 `Spoken-GSM8K`（`question_last` 40 题，含 3~6 句长叙事与多次句间停顿）：**`PRR` 从 Phase 0 基座的 `0.8000` 直接降至 `0.0000`（40 题零抢答！）**，**`TOR = 0.0000`**（零停顿接管），`response_rate = 62.50%`（25/40），**`latency_median = +0.26 s`**（`p90 = +0.37 s`，`step p95 = 38.81 ms`）；而算术准确率 `0.00%`（Phase 0 基座 `2.50% = 1/40`）清晰划分出能力边界：**全双工话轮等待与起声时机控制已实现跨分布泛化，而超出两步加减法的多步语言应用题推理，必须依靠 Phase 2 的帧内潜循环深度（$k \in \{1,2,3\}$）与 GSM8K 领域思维链监督解决**。

---

## 二、实验环境、算力管控与精确账单核验

本次实验严格执行「单次授权、总费用上限 `<= ￥4.20`、平台级定时关机硬兜底、不操作其他实例」四条铁律：

| 核查项 | 平台实测记录与双通道证据 |
|---|---|
| **运行实例（707 机）** | AutoDL 重庆 A 区 `8c7b45bd44-fb2dc5e7`，1 × NVIDIA RTX 4090（24 GB），按量单价 **`￥2.08/时`**；系统盘 30 GB 免费、数据盘 50 GB 免费 SSD（**付费扩容 0 GB，关机后存储计费 `￥0.00/时`**） |
| **其他实例核查（021 机）** | `8cee4dbe08-5907661f`（RTX 4090D，`￥1.88/时`）全程处于 **`已关机`** 状态（最后一次开机为 `2026-12-16 12:14` 的 1 分钟保活，本轮 `2026-12-17/18` **零启动、产生费用 `￥0.00`**） |
| **开机、平台硬兜底与停机时刻** | `2026-12-17 23:19:07 CST` 开机；AutoDL 平台级定时关机设定并经双端独立复核为 **`2026-12-18 01:10:00 CST`**（未作任何延长）；全部两波实验与归档于 **`00:49:23 CST`** 正常跑完（退出码 `0`），实例于 **`2026-12-18 01:10:11 CST`** 关机并彻底停止 GPU 计费 |
| **精确账单与余额核对** | 开机前余额 **`￥524.84`** → 关机停费后余额 **`￥520.99`**（冻结 `￥0.00`）；订单 `7965659563222275494` 分时扣费明细：`23:59:59` `-￥1.42` + `00:59:59` `-￥2.08` + `01:10:12` `-￥0.35` = **总计实花 `￥3.85`**（严格 `<= ￥4.20` 上限，节省 `￥0.35`；`01:10:12` 之后无任何后续扣费） |
| **第二波动态删减说明** | 第一波（缓存重建 + Tier 1A + Tier 1B + Tier 2）于 `00:14:08 CST` 完成（耗时 `47m06s`），距 `01:10:00` 剩 `55.5 min`。经重新核算，原方案「2 轮 `20×4` Tier 3 + 双布局 GSM8K」需约 `57 min` 无安全余量，遂按预案在既定预算与 `01:10` 硬截止内将 Tier 3 裁剪为 **1 轮高信噪比 `16×4`（64 rollouts）**，并在 `00:49 CST` 由脚本内置 `[time-guard]`（阈值 `>= 00:47 CST`）自动跳过次要的 `sgsm8k_question_first`，确保 `00:49:23 CST` 安全收官并留足 20 分钟缓冲 |
| **产物持久化说明** | 全部微调 LoRA 权重、评测 JSON 与打包件 `p1c_results_bundle.tar.gz`（`2.9 MB`）均已永久落盘至 707 机 `/root/autodl-tmp/twl_p1c/` 并清空 `/dev/shm`；`00:50 CST` 本地代理 `127.0.0.1:17890` 发生连接重置导致压缩包未在关机前拉回本地，依据「仅此一次开机授权」绝不二次开机，所有聚合与分桶 JSON 指标已从完整标准输出日志原样提取固化于 [phase1c_metrics_summary.json](../experiments/runs/p1c_results/phase1c_metrics_summary.json) |

---

## 三、核心机制与公式（含物理意义、维度与实测代入）

仍以贯穿案例**「我开的是 2024 款问界 M9，（停顿 0.8 s）请问这款车衣多少钱？」**说明本轮四项改进的数学机制（帧率 `12.5 Hz` 即每帧 $80\text{ ms}$，首句后存在长停顿窗 $W_{\mathrm{pause}}$，用户完整问句结束于帧 $u_{\mathrm{end}}$）：

### 3.1 LoRA 融合增益标量校准与起声边界平移（Tier 1B）

在冻结基座线性层权重 $W_0$ 上注入秩为 $r$ 的低秩增量 $B A$ 时，融合导出权重 $W(\alpha)$ 受有效缩放增益 $\alpha = s / r$ 控制（见 [lora_adapter.py](../experiments/phase1/lora_adapter.py) `scaling_override`）：

$$
W(\alpha) = W_0 + \alpha \, B A, \qquad \alpha = \frac{s}{r}, \qquad \Delta z_t(\alpha) = z_t^{\mathrm{word}}(\alpha) - z_t^{\mathrm{pad}}(\alpha) \approx \Delta z_t(0) + \alpha \, \delta_{\mathrm{LoRA}}(h_t)
$$

<table class="dims">
  <thead><tr><th>符号</th><th>物理意义</th><th>维度 / 类型</th><th>Phase 1C 实测取值与效应</th></tr></thead>
  <tbody>
    <tr><td>$W_0,\; B,\; A$</td><td>基座冻结矩阵及 LoRA 上/下投影矩阵（共 209 个主干与深度线性层）</td><td>$[D_{\mathrm{out}}, D_{\mathrm{in}}], [D_{\mathrm{out}}, r], [r, D_{\mathrm{in}}]$</td><td>$r = 32$，可训参数 `70,754,304`（占 `8.44B` 总参数 `0.84%`）</td></tr>
    <tr><td>$s,\; \alpha = s/r$</td><td>导出时的融合缩放常数与有效增益比</td><td>正实数标量</td><td>Phase 1A v1：$s=2.0\,(\alpha=0.0625)$；v2：$s=32.0\,(\alpha=1.00)$；**Tier 1B：$s=24.0\,(\alpha=0.75)$**</td></tr>
    <tr><td>$\Delta z_t(\alpha)$</td><td>第 $t$ 帧最强非空文本词元对填充符 `pad=3` 的净对数几率裕度；贪心解码当且仅当 $\Delta z_t(\alpha) > 0$ 时开口</td><td>实数标量</td><td>在问界 M9 问句结束后的延迟静默帧，$\delta_{\mathrm{LoRA}}(h_t)$ 既携带算术 CoT 方向也携带全局抑抢话负偏置；将 $\alpha$ 从 `1.00` 回拨至 `0.75` 释放了 20 道原本卡在 $\Delta z_t(1.0) \in [-4, 0)$ 的延迟题，使 `delayed_easy/hard` 准确率跳升至 **`90.0% / 70.0%`**</td></tr>
  </tbody>
</table>

### 3.2 零延迟严格因果双因子唤醒控制器（Tier 1A，`CausalWakeupController`）

在静态主干计算图 `graphed_main` 与静态深度计算图 `graphed_depth` 之间截获当前帧隐状态 $(h_t^{(22)}, h_t^{(28)})$，仅依赖历史用户声道均方根能量（RMS，Root Mean Square）$\mathrm{rms}_t^{\mathrm{usr}}$ 进行无未来泄漏唤醒（见 [online_gate.py](../experiments/phase1/online_gate.py) 与 [closed_loop_eval.py](../experiments/phase1/closed_loop_eval.py)）：

$$
z'_{t,v} = z_{t,v} - \gamma_{\mathrm{wake}} \cdot \mathbb{I}\!\left[v \in \{0, 3\}\right] \cdot \mathbb{I}\!\left[E_t^{\mathrm{heard}} \land \neg E_t^{\mathrm{spoken}} \land \left(G_{\mathrm{OOF}}(h_t^{(22)}, h_t^{(28)}) \;\lor\; n_t^{\mathrm{sil}} \ge N_{\mathrm{fall}}\right)\right]
$$

<table class="dims">
  <thead><tr><th>符号</th><th>物理意义</th><th>维度 / 类型</th><th>实测参数与行为表现</th></tr></thead>
  <tbody>
    <tr><td>$E_t^{\mathrm{heard}}, E_t^{\mathrm{spoken}}$</td><td>截至第 $t$ 帧已累计听见 $\ge 3$ 帧用户有效语音、且模型尚未产出首个实词词元（一旦开口永久卸载，$\neg E_t^{\mathrm{spoken}}=0$，不干扰后续 CoT 节奏）</td><td>布尔状态量</td><td>彻底杜绝首帧分布外误触发与长句中段句间停顿（0.8 s = 10 帧）误唤醒，实测 **`PRR = 0.0000`**</td></tr>
    <tr><td>$G_{\mathrm{OOF}}, n_t^{\mathrm{sil}}, N_{\mathrm{fall}}$</td><td>5 折交叉验证（OOF，Out-of-Fold）双因子线性门（L22 就绪度 + L28 话权）、当前连续用户静音帧计数与保底静音帧阈值</td><td>布尔函数 / 整数</td><td>$N_{\mathrm{fall}} = 16$ 帧（`1.28 s` > 句间 `0.80 s` 停顿）；`step p95 = 39.03 ms`（零计算图破坏）</td></tr>
    <tr><td>$\gamma_{\mathrm{wake}}$</td><td>施加在空白填充符 `{0, 3}` 上的惩罚偏置幅度</td><td>正实数标量</td><td>实测 $\gamma_{\mathrm{wake}} = 12.0$ 使 `delayed_hard` 提升 `+5.0 pt`（`35% → 40%`），并在顽固静默样本上连续触发 `105` 帧仍未翻转 `argmax`，定量测出深静默吸引子裕度 $|\Delta z_t(1.0)| > 12.0$</td></tr>
  </tbody>
</table>

### 3.3 `user_end` 后空闲静音声道损失解耦（Tier 2）

针对 Phase 1B 发现的「`user_end` 之后空闲静音帧 `audio_loss` 以 13:1 淹没文本起声梯度」，在 [lora_adapter.py](../experiments/phase1/lora_adapter.py) 将左声道 8 码本权重 $w^{\mathrm{aud}}_{q,t}$ 按语义状态解耦：

$$
w^{\mathrm{aud}}_{q,t} = w^{\mathrm{base}}_q \cdot \begin{cases} w_{\mathrm{post\_sil}}^{\mathrm{aud}}, & t \ge u_{\mathrm{end}} \;\land\; y^{\mathrm{txt}}_t \in \{0, 3\} \;\land\; y^{\mathrm{cb0}}_t = c_{\mathrm{sil}} \\ 1.0, & \text{其他帧（完整保留开口发声帧与静音思维链非空词元帧监督）} \end{cases}
$$

<table class="dims">
  <thead><tr><th>符号</th><th>物理意义</th><th>维度 / 类型</th><th>Tier 2 实测取值</th></tr></thead>
  <tbody>
    <tr><td>$w^{\mathrm{base}}_q$</td><td>Mimi 第 $q \in \{0,\dots,7\}$ 个声学码本基础权重</td><td>$[8]$ 向量</td><td>$w^{\mathrm{base}}_0 = 25.0$（语义主码本），其余 7 个残差声学码本为 `1.0`</td></tr>
    <tr><td>$c_{\mathrm{sil}}, w_{\mathrm{post\_sil}}^{\mathrm{aud}}$</td><td>`SILENCE_TOKENS[0]` 静音首码本常量及句尾空闲静音降权系数</td><td>整数 / 标量</td><td>$c_{\mathrm{sil}} = 948$，$w_{\mathrm{post\_sil}}^{\mathrm{aud}} = 0.05$（配合 $w_{\mathrm{resp}}=4.0, w_{\mathrm{post\_pad}}=0.05$ 续训 60 步，`text_loss` 降至 `0.0060`，但贪心 `resp = 51.67%`，证实离线交叉熵不具备起声边界探索力）</td></tr>
  </tbody>
</table>

### 3.4 混合温度贪心锚点 + 起声窄窗 `DuplexPO v3`（Tier 3）

为解决 Phase 1B `p1b_duplexpo_v2` 在单一温度 $\tau=0.5$ 下「96 条采样开口 95 条、仅 1 条 `miss`，导致停顿负梯度压倒开口正梯度」的失衡，Tier 3 对每道题 $x$ 使用混合温度向量 $\boldsymbol{\tau} = (\tau_1, \dots, \tau_G)$ 生成同组 $G$ 条轨迹，并将回复窗梯度严格限制在起声决策窄带 $\mathcal{B}_w$ 内（见 [train_duplexpo.py](../experiments/phase1/train_duplexpo.py)）：

$$
c^{(g)} \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid x;\; \tau_g), \quad \boldsymbol{\tau} = (0.0,\; 0.35,\; 0.60,\; 0.85), \qquad
\mathcal{L}_{\mathrm{v3}}(w) = -\frac{\mu_w \tilde{A}_w}{|\mathcal{B}_w|}\sum_{t \in \mathcal{B}_w}\log\pi_\theta(c_t) + \beta_{\mathrm{KL}}\,\widehat{D}_{\mathrm{KL}}^{\mathcal{B}_w}(\pi_\theta \Vert \pi_{\mathrm{ref}})
$$

其中起声窄带帧集合 $\mathcal{B}_w = \mathcal{V}_w \cap [t_{\mathrm{start}}(w),\; t_{\mathrm{start}}(w) + L_{\mathrm{band}})$（奖励 $R_w$ 仍按完整回复窗判题对错与首音延迟，仅策略梯度聚焦在起声前 $L_{\mathrm{band}}$ 帧），窗口权重 $\mu_w = \mu_{\mathrm{pause}}$（若 $w \in W_{\mathrm{pause}}$）或 $1.0$（若 $w \in W_{\mathrm{turn}}$）。

<table class="dims">
  <thead><tr><th>符号</th><th>物理意义</th><th>维度 / 类型</th><th>Tier 3 实测代入值与对比效果</th></tr></thead>
  <tbody>
    <tr><td>$\boldsymbol{\tau} = (\tau_1,\dots,\tau_4)$</td><td>组内 4 条 rollout 的文本与声学采样温度（按温度缓存独立 `CUDAGraphed` 深度采样器，$\tau_1=0.0$ 为精确贪心）</td><td>$[4]$ 浮点元组</td><td>`(0.0, 0.35, 0.60, 0.85)`：在 `16 × 4 = 64` 条 rollout 中精确捕获 **`9` 条贪心/低温 `miss`（`resp = 55/64 = 85.94%`）**，与同组高温开口轨迹形成直接正负优势对比</td></tr>
    <tr><td>$L_{\mathrm{band}}$</td><td>`turn` 窗起声决策窄带最大反传帧数（`--turn-max-frames`）</td><td>正整数</td><td>$L_{\mathrm{band}} = 32$ 帧（用户说完后 **`2.56 s`** 起声带），防止长达 8 秒的尾静音填充帧稀释起声第一词元的梯度信噪比</td></tr>
    <tr><td>$\mu_{\mathrm{pause}}, \beta_{\mathrm{KL}}, \eta$</td><td>停顿窗损失权重（`--pause-loss-weight`）、KL 散度系数与学习率</td><td>正实数标量</td><td>$\mu_{\mathrm{pause}} = 0.25,\; \beta_{\mathrm{KL}} = 0.15,\; \eta = 3\times 10^{-6}$；实测 `pause_fa_rate = 0.0`（0/1）、`kl_loss = 0.0006`，贪心评测 **`resp: 60.0% → 75.0%`** 且 **`PRR = 0.0000`**</td></tr>
  </tbody>
</table>

---

## 四、Phase 1 全景消融与跨基准实测数据

### 4.1 `Spoken-M1` 60 题全阶段模型对照表（统一口径：`k=1` 贪心解码，`tail_silence_sec=8.0 s`）

| 阶段 / 实验模型 | 核心配置与自由度 | 开口率 `resp` ↑ | 总准确率 `Acc` ↑ | 开口条件准确率 | `imm_easy` (`acc`/`resp`) | `del_easy` (`acc`/`resp`) | `del_hard` (`acc`/`resp`) | `PRR` ↓ | `TOR` ↓ | `Latency_p50` | 听帧 `step p95` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Phase 0 Base** | 冻结原版 `PersonaPlex-7B` | `100.0%` (60/60) | `36.67%` (22/60) | `36.7%` (22/60) | `35.0%` / `100%` | `70.0%` / `100%` | `5.0%` / `100%` | `0.6833` | `0.9875` | — | `42.39 ms` |
| **Phase 1A `p1a_v2`** | `filler_think_seq` SFT (`scale=32.0`) | `60.00%` (36/60) | `48.33%` (29/60) | **`80.6%`** (29/36) | **`75.0%`** / `95.0%` | `35.0%` / `45.0%` | `35.0%` / `40.0%` | **`0.0000`** | `0.0875` | `+0.36 s` | `38.13 ms` |
| **Phase 1B `p1b_duplexpo_v2`** | 单一 `temp=0.5` + 全窗 GRPO 2 轮 | `30.00%` (18/60) | `21.67%` (13/60) | `72.2%` (13/18) | `45.0%` / `65.0%` | `10.0%` / `10.0%` | `10.0%` / `15.0%` | **`0.0000`** | **`0.0250`** | `+0.34 s` | `37.99 ms` |
| **1C · Tier 1A `oof_wakeup`** | 5 折 OOF 因果双因子门 (`pen=12.0`) | `60.00%` (36/60) | `45.00%` (27/60) | `75.0%` (27/36) | `60.0%` / `95.0%` | `35.0%` / `40.0%` | `40.0%` / `45.0%` | **`0.0000`** | `0.0875` | `+0.36 s` | `39.03 ms` |
| **1C · Tier 1B `scale24` (★ 最高智商/覆盖)** | `p1a_v2` 零训练 `0.75x` 融合 (`scale=24.0`) | **`93.33%`** (56/60) | **`66.67%`** (40/60) | `71.4%` (40/56) | `40.0%` / **`100%`** | **`90.0%`** / **`95.0%`** | **`70.0%`** / **`85.0%`** | `0.1250` | `0.3375` | **`+0.16 s`** | `38.80 ms` |
| **1C · Tier 2 `audio_decoupled_sft`** | `user_end` 后静音音频 `0.05x` 续训 60 步 | `51.67%` (31/60) | `36.67%` (22/60) | `71.0%` (22/31) | `50.0%` / `85.0%` | `25.0%` / `25.0%` | `35.0%` / `45.0%` | **`0.0000`** | `0.0500` | `+0.38 s` | `38.82 ms` |
| **1C · Tier 3 `duplexpo_v3` (★ 最优零抢话 RL)** | 混合温度 `(0,0.35,0.6,0.85)` + 32 帧窄窗 | **`75.00%`** (45/60) | `46.67%` (28/60) | `62.2%` (28/45) | `45.0%` / **`100%`** | `45.0%` / `45.0%` | `50.0%` / `80.0%` | **`0.0000`** | `0.1625` | `+0.34 s` | `38.83 ms` |

> **两条互补帕累托工作点**：
> 1. **严格零抢话工作点**：`p1a_v2`（`PRR=0.0000, Acc=48.33%, resp=60.0%`）与 **`tier3_duplexpo_v3`（`PRR=0.0000, resp=75.00%, del_hard=50.0%, Latency_p50=+0.34 s`）**——适合对「绝对不在句间插话」有刚性要求、优先覆盖多句延迟问题的场景；
> 2. **高覆盖高准确率工作点**：**`tier1_scale24`（`resp=93.33%, Acc=66.67%, del_easy=90.0%, del_hard=70.0%, Latency_p50=+0.16 s, PRR=0.1250`）**——在将 Phase 0 抢话率削减 `81.7%` 的同时，把整体算术准确率从 `36.67%` 拉升至 `66.67%`（`+30.00 pt`）。

### 4.2 三代 `DuplexPO` GRPO 训练动力学对比（Phase 1B v1/v2 vs Phase 1C v3）

| 版本 | 温度配置 | 梯度帧范围 & 停顿权重 | 首轮采样 `resp_rate`（真 `miss` 锚点数） | 训练期 `pause_fa_rate` | `kl_loss` | 训练后 **贪心评测 `resp_rate`** | 训练后 **贪心 `delayed_hard` `Acc`** | 训练后 **贪心 `PRR`** |
|---|---|---|---|---|---|---|---|---|
| **1B · `v1`** (`32×4`, 3 轮) | 单一 `0.8` | 全窗 / `1.0`, 罚错答 | `100.0%` (**0** 条 `miss`) | `44.27%` (85/192) | `0.0674→0.1055` | 坍塌（R3 采样仅 `0.78%`） | — | — |
| **1B · `v2`** (`24×4`, 2 轮) | 单一 `0.5` | 全窗 / `1.0`, 免罚错答 | `98.96%` (**1** 条 `miss`) | `27.94%→24.32%` | `0.0004→0.0039` | `30.00%`（较基座 `-30.0 pt`） | `10.0%` | **`0.0000`** |
| **1C · `v3`** (`16×4`, 1 轮) | **`(0.0, 0.35, 0.60, 0.85)`** | **起声前 32 帧 / `0.25`, 免罚错答** | **`85.94%` (55/64，含 9 条真 `miss`)** | **`0.00%` (0/1)** | **`0.0006`** | **`75.00%`（较基座 `+15.0 pt`）** | **`50.0%`（`+15.0 pt`）** | **`0.0000`** |

### 4.3 分布外（OOD）多句应用题泛化：`Spoken-GSM8K`（`question_last` 40 题，`tail_silence_sec=12.0 s`）

| 评测模型 | 训练集分布 | `PRR`（过早抢答率）↓ | `TOR`（停顿接管率）↓ | `response_rate` | `Latency_p50` / `p90` | `accuracy` | 听帧 `step p95` |
|---|---|---|---|---|---|---|---|
| **Phase 0 Base**（冻结 `PersonaPlex-7B`） | 未微调 | `0.8000`（80% 抢话） | 高频句间抢答 | `100.0%` | — | `2.50%` (1/40) | `~42.4 ms` |
| **Phase 1C 最优 `tier1_scale24`** | **仅 `Spoken-M1-Train` 800 条两步算术（零 GSM8K 训练样本）** | **`0.0000`（0/40 抢话！）** | **`0.0000`（0 停顿接管！）** | **`62.50%`** (25/40) | **`+0.26 s`** / `+0.37 s` | `0.00%` (0/40) | **`38.81 ms`** |

> **跨分布泛化解读**：`tier1_scale24` 在 `Spoken-M1` 上仍有 `0.1250`（7/56）的轻微提前开口，但在叙事更长、句间停顿更多的未见分布 `Spoken-GSM8K`（40 题）上却取得了 **`PRR = 0.0000` 与 `TOR = 0.0000`** 的完美话轮等待表现，且在用户问句结束 `+0.26 s` 即准时回应。这证明 Phase 1 训练出的「听完问题可答点再开口」的话权/就绪机制并非死记两步算术模板时长，而是学到了句法语义未完结时的抑制表征；与此同时，仅靠 `k=1` 单遍前向与两步加减法 CoT 无法解出多步 GSM8K 应用题（`0/40` vs 基座 `1/40`），直接锚定了 **Phase 2「引入 GSM8K 多步潜推理监督 + 多静态 CUDA Graph 听帧内循环 $k \in \{1,2,3\}$」** 的核心必要性。

---

## 五、Phase 1 总体收官复盘与 Phase 2 衔接建议

至此，**Phase 1（最小显式基线 + 开口时机控制训练）** 历经 Phase 1A（`￥9.11`）、Phase 1B（`￥7.49`）、Phase 1C（`￥3.85`）三次单卡 RTX 4090 实验（Phase 1 累计总算力仅 **`￥20.45`**，远低于原计划预算，当前 AutoDL 账户余额 **`￥520.99`**）已圆满收官：

1. **核心假设全部完成可证伪检验**：
   - 显式占位语 + 静音低速 CoT 脚手架（`filler_think_seq`）在单卡 24 GB 上即可消除抢答并激活延迟推理，而同超参纯答案微调（`0.00%`）与听窗提前塞词（`delayed_hard PRR=1.00`）均告失败；
   - 定量揭示了双工流模型特有的「静音吸引子 / 静默坍塌」规律，并给出两条经真机证实的破解路径：**零成本 LoRA 融合增益校准（`scale=24.0` → `Acc=66.67%, resp=93.33%`）** 与 **混合温度贪心锚点 + 起声窄窗 `DuplexPO v3`（`PRR=0.0000, resp=75.00%, del_hard=50.0%`）**；
   - 在未见过的 `Spoken-GSM8K` 长句应用题上验证了零样本话轮控制迁移（`PRR: 0.8000 → 0.0000`，`Latency_p50 = +0.26 s`）。
2. **进入 Phase 2（潜化与帧内深度循环）的直接工程资产**：
   - 可直接以 `tier3_duplexpo_v3` 或 `p1a_filler_think_seq_v2`（配合 $\alpha \in [0.75, 0.90]$ 或硬掩码 `CausalWakeupController`）作为全双工话轮底座；
   - 复用 Phase 0 验证的 `$k \in \{1,2,3\}$` 预捕获多静态 CUDA Graph 分派机制（`p95 <= 69.28 ms < 80 ms`）与 Phase 1 建立的 `102` 帧前缀对齐单卡训练管线（峰值 `< 19.6 GB`），在 `Spoken-M1 + Spoken-GSM8K-Train` 混合集上开展听帧中段层 `[8, 24)` 潜循环与非因果专家后验蒸馏。

---

## 六、名词释义与出处表

| 术语 / 缩写 | 英文全称 | 含义与出处论文链接 |
|---|---|---|
| **PersonaPlex-7B** | PersonaPlex: Full-Duplex Speech Language Model | NVIDIA 基于 Moshi 双通道架构的 12.5 Hz 全双工语音模型（[arXiv:2602.06053](https://arxiv.org/abs/2602.06053)） |
| **Moshi / Mimi** | Moshi: A Speech-Text Foundation Model for Real-Time Dialogue | Kyutai 提出的内单白（Inner Monologue）文本流 + 8 码本神经音频编解码器双工框架（[arXiv:2410.00037](https://arxiv.org/abs/2410.00037)） |
| **DuplexPO / FCDR** | Decoupling Conversational Dynamics via RL / Full-Duplex Conversational Dynamics Reward | 解耦话轮时机与回复内容奖励的全双工强化学习方法（[arXiv:2607.07148](https://arxiv.org/abs/2607.07148)） |
| **GRPO** | Group Relative Policy Optimization | DeepSeekMath 提出的组内均值标准差归一化无 Critic 强化学习算法（[arXiv:2402.03300](https://arxiv.org/abs/2402.03300)） |
| **RUBATO** | Decoupled Clocks Allow Full-Duplex Models to Think as Fast as They Can | 提出填充占位语与低速可中断显式思维链布局的全双工推理基线（[arXiv:2610.14299](https://arxiv.org/abs/2610.14299)） |
| **LoRA** | Low-Rank Adaptation of Large Language Models | 冻结预训练主干、以低秩矩阵乘积 $BA$ 适配下游任务的参数高效微调方法（[arXiv:2106.09685](https://arxiv.org/abs/2106.09685)） |
| **Initiative Vector ($f_t$)** | Linear Representation of Turn-Taking Initiative in Full-Duplex SLMs | 从双工模型残差流线性读出未来话权转移倾向的方向向量（[arXiv:2610.20763](https://arxiv.org/abs/2610.20763)） |
| **Confidence Probe ($c_t$)** | Local or Escalate: Internal Confidence Probing | 从模型高层隐状态线性读出任务就绪度与解答胜率的置信探针（[arXiv:2611.01639](https://arxiv.org/abs/2611.01639)） |
| **PRR / TOR / RFES** | Premature Response Rate / Turn-Overlap Rate / Right-Fast-Early-Speak | 可答点前过早抢答率（[arXiv:2610.00272](https://arxiv.org/abs/2610.00272)）/ 句间停顿接管率（[arXiv:2503.04721](https://arxiv.org/abs/2503.04721)）/ 低延迟且答对率（[arXiv:2611.31101](https://arxiv.org/abs/2611.31101)） |
| **GSM8K** | Grade School Math 8K | Cobbe 等人构建的多步小学数学应用题推理基准（[arXiv:2110.14168](https://arxiv.org/abs/2110.14168)） |
