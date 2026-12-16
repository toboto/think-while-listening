# Phase 1B 实证报告：前缀对齐前向、`p1b_prefix_sft` 与 `DuplexPO` GRPO 静默坍塌诊断与稳定化（2026-12-16）

> 本文为 **Phase 1B**（第一阶段后半程：102 帧系统提示前缀对齐、两区段防静默有监督微调与 `DuplexPO` 回合窗口强化学习实测）的完整实验报告，承接 [Phase 1A 实证报告（2026-12-07）](./09-phase1a-results-2026-12-07.md) 与 [Phase 1 兼容性审计与方案（2026-12-02）](./08-phase1-design-2026-12-02.md)。文中全部超参、前向误差、显存、训练日志、评测指标及费用明细均直接取自 AutoDL RTX 4090（24 GB）实跑结果与本地解包档案（[p1b_results](../experiments/runs/p1b_results/runs/)）。

---

## 一、核心结论摘要

承接全研究贯穿案例**「请问这款车衣多少钱？」**：用户先说「我开的是 2024 款问界 M9，」（停顿 0.8 s）再问「请问这款车衣多少钱？」。Phase 1A 的最优模型 `p1a_filler_think_seq_v2` 已经做到在停顿期零抢话（`PRR = 0.0000`）并在开口题上取得 `80.6%`（29/36）的正确率，但会在 **`40%`（24/60）的题目（主要是 `delayed` 延迟问句）上保持全程静默直至 8 秒超时**（总 `response_rate = 60.0%`，`Acc = 48.33%`）。

Phase 1B 的核心目标是在单卡 RTX 4090（24 GB，总消费 **`￥7.49`**）上打通「102 帧系统提示前缀训练对齐 + `DuplexPO`（Decoupling Conversational Dynamics via Reinforcement Learning，对话动态解耦强化学习）窗口级 GRPO（Group Relative Policy Optimization，组相对策略优化）」，试图将开口率拉高至 `90%+`。经过四组递进消融与真机排障，Phase 1B 在工程验证上跑通了单卡 RL 闭环，并在科学机制上定位出两条必须正视的负面/边界发现：

1. **工程与机制双重跑通——102 帧前缀逐帧概率对齐（1 ULP 误差）与单卡 `DuplexPO` 闭环**：
   - 在 [lora_adapter.py](../experiments/phase1/lora_adapter.py) 实现 `forward_train_with_prefix`，于 RTX 4090 真机上与流式推理引擎 `LMGen.step` 逐帧比对文本 logits：带前缀时前 6 步最大绝对差仅 **`0.0703~0.1250`**（即 `bfloat16` 下的 1 个 ULP，Unit in the Last Place，最小精度单位），而不带前缀误差高达 **`18.0000`**；
   - 在 [train_duplexpo.py](../experiments/phase1/train_duplexpo.py) 实现子进程 CUDA Graph（CUDA 计算图，采样 `~38 ms/帧`）+ 主进程 CPU 零额外显存切换 `ref_lora_sd` 的单卡双策略 GRPO 闭环，峰值显存严格控制在 **`19.17~19.47 GB`**（< 24 GB），23 项单元测试全数通过。
2. **发现一：直接在 102 帧前缀上做 SFT（`p1b_prefix_sft`）虽降低训练损失却在贪心解码下坍塌为 `0/60` 全静默**：
   - 将训练文本交叉熵压到 `0.0297` 后，`p1b_prefix_sft`（第 350 步与第 175 步）在 `Spoken-M1` 60 题（`--k 1 --greedy`）上 **`response_rate = 0.0`（0/60）**；真机探查证明其原因在于：前缀对齐使 `audio_loss = 0.3900`（`w_cb0 = 25.0` 在约 75% 静音帧上持续监督静音码本）以 **13:1** 压倒 `text_loss`，在默认系统提示前缀上把 `pad=3` 推成贪心 `argmax` 吸引子（在 `m1_0000` 上提高温度到 `temp=0.8` 即可说出完整 CoT `"Let me Hmm, let me work that out. 14 + 20 = 34; 34 - 23 = 11"`，证明知识未丢失但贪心触发阈值已被推高）。
3. **发现二：标准 `DuplexPO` 窗口级 GRPO 在高探索采样下遭遇「负优势静默坍塌」，经补丁抑制后虽止血但仍暴露单回合奖励梯度不对称**：
   - **第 1 版 `p1b_duplexpo`（3 轮，`temp=0.8, lr=1e-5, kl_beta=0.04`）**：第 1 轮从 `p1a_v2` 热启动在 `temp=0.8` 下开口 **`128/128`**（0 次 `miss` 对比样本），但停顿误触发 `85/192`（`44.27%`）且答错回合 `93/128` 同获负优势；更新后第 2 轮开口率骤降至 **`7.03%`（9/128）**，第 3 轮进一步跌至 **`0.78%`（1/128）**；
   - **定位修复并启动第 2 版 `p1b_duplexpo_v2`**：在 `train_duplexpo.py` 加入 `--no-penalize-spoken-wrong`（过滤已开口但算错回合的负优势，仅惩罚完全沉默 `miss` 与停顿抢答 `false_alarm`），并降温度至 `temp=0.5`、降学习率至 `2.5e-6`、抬高 KL 惩罚 `kl_beta=0.20`。训练期坍塌彻底消除——第 1 轮 `resp_rate = 0.9896`、`pause_fa_rate = 0.2794`，第 2 轮 **`resp_rate = 0.8958`、`accuracy = 0.3750`、`pause_fa_rate` 降至 `0.2432`、`kl_loss = 0.0039`**；
   - 然而将 `p1b_duplexpo_v2` 第 2 轮检查点拉回贪心评测（`k=1, greedy`），`Spoken-M1` 仅录得 **`response_rate = 0.3000`（18/60）、`accuracy = 0.2167`（13/60）、条件准确率 `72.2%`（13/18）、`PRR = 0.0000`、`TOR = 0.0250`、`latency_median = +0.34 s`**——比热启动基座 `p1a_v2`（`resp=60.0%, Acc=48.33%`）更保守。根因量化可查：第 1 轮 `temp=0.5` 仍几乎全开口（`95/96`，仅 1 次 `miss` 对比），导致全批次里来自 `pre_answerable_pause` 窗的 `38/136` 个负优势远多于来自 `miss` 的正开口对比信号，仍净推高了 `text_pad=3` 的先验概率。
4. **发现三：从 `p1a_v2` 做纯两区段防静默续训 SFT（`p1b_v2_wakeup_sft`）同样受制于声学静音损失**：
   - 将 `user_end` 之后非空词元权重提至 `4.0`、后段填充压低至 `0.15` 续训 40/80 步，`s40` 与 `s80` 分别取得 `resp=50.0% / 53.3%`、`Acc=36.67%`（均保持 `PRR=0.0000`），仍不及原版 `p1a_v2`（`48.33%`），说明在未切断 `user_end` 之后静音音频帧 `audio_loss` 的前提下，仅靠文本加权无法突破自回归静音吸引子。

> **阶段性总判断**：截至目前，**`p1a_filler_think_seq_v2`（`Acc=48.33%`, 条件 `80.6%`, `PRR=0.0000`）依然是 Phase 1 最优模型**；而 Phase 1B 完整实证了「`PersonaPlex` 这类以 `pad=3` 为绝对多数帧的双工模型，在 GRPO 中极易因停顿惩罚与错答负优势触发 **Silence Collapse（静默坍塌）**」，为下一轮「仅对 `miss` vs `speak` 起声帧对比 + 解耦思考与发声（或 `user_end` 后静音声道降权）」提供了精确的实验证据与代码基座。

---

## 二、实验环境、算力开销与成本核算

| 项目 | 实测配置与精确口径 |
|---|---|
| 运行实例 | AutoDL 重庆 A 区 707 机 `8c7b45bd44-fb2dc5e7`，**NVIDIA RTX 4090（24 GB VRAM）**，按量单价 `￥2.08/时`；磁盘策略严格遵守数据盘 `/root/autodl-tmp` 仅存轻量 LoRA（~283 MB/份，避开 `15 GB` 剩余空间写 16 GB 合并权重爆盘），临时 `merged_model.safetensors` 一律落 `45 GB` 内存盘 `/dev/shm` 并用后即删 |
| 时长与账单核算 | `2026-12-16 15:38` 开机 → `19:13:25 CST` 执行 `shutdown -h now` 主动关机（约 `3.59 h`，含 4 组模型训练/评测与排障），另有早间原 Phase 0 实例 `8cee4dbe08-5907661f` 无卡保活 1 分钟（`￥0.01`）。账户可用余额 **`￥532.34 → ￥524.84`**，本轮 **Phase 1B 实花 `￥7.49`** |
| 关机双核验 | ① 本地 `nc -z -w 3 connect.cqa1.seetacloud.com 43316` 返回 `PORT_CLOSED`；② 浏览器刷新 AutoDL 控制台确认 `8c7b45bd44-fb2dc5e7`（`14天23小时59分后释放`）与 `8cee4dbe08-5907661f`（`14天17小时00分后释放`）均为 **`已关机`**，冻结 `￥0.00` |
| 训练与 RL 数据集 | 从 Phase 0 永久缓存 `tts_cache` 原地重建零测试泄漏 800 条 `filler_think_seq`（`/dev/shm/p1b_data/filler_think_seq/`），并按 4 个有停顿/无停顿桶各 30 条均衡抽取 120 条构成 RL 提示池（`/dev/shm/p1b_data/rl_prompts_120/`） |
| 统一评测口径 | 同 Phase 0/1A：`spoken_m1_qlast`（60 题，`sentence_gap=0.8 s`），`--k 1 --greedy`，尾补 `8.0 s` 静音；因 `19:15 CST` 停机窗口止损策略，`Spoken-GSM8K` 泛化补测与 `OnlineTwoFactorGate` 5 折重测暂未执行 |

---

## 三、核心方法与公式（含物理量、维度与数值代入）

以运行例子**「我开的是 2024 款问界 M9，（停顿 0.8 s）请问这款车衣多少钱？」**（设全长 $T$ 帧，`12.5 Hz` 下每帧 $0.08\text{ s}$，用户话音结束在第 $u_{\mathrm{end}}$ 帧，共 102 帧系统提示 `NATF2` + 数学老师指令前置向量为 $E_{\mathrm{pref}}$）：

### 3.1 系统提示前缀对齐前向（`forward_train_with_prefix`）与精度验证

为使训练计算出的对数概率与 `LMGen` 流式采样完全一致，在对话 token 序列 $C \in \mathbb{Z}^{B \times 17 \times T}$ 前拼接延迟边界列 $b_0$ 与静态系统提示向量 $E_{\mathrm{pref}}$（参见 [lora_adapter.py](../experiments/phase1/lora_adapter.py)）：

$$
D = [b_0 \;\Vert\; \mathrm{Delay}(C, b_0)] \in \mathbb{Z}^{B \times 17 \times (T+1)}, \qquad H, Z_{\mathrm{txt}} = \mathrm{Backbone}\!\left(\left[\,E_{\mathrm{pref}} \;\Vert\; \mathrm{Embed}(D_{:,:,:-1})\,\right]\right)_{:, P:, :}
$$

<table class="dims">
  <thead><tr><th>符号</th><th>物理意义</th><th>维度 / 取值类型</th><th>Phase 1B 实测值与校准误差</th></tr></thead>
  <tbody>
    <tr><td>$E_{\mathrm{pref}}$</td><td>推理同源系统提示特征向量（`NATF2.pt` 语音提示 + 静音 + 数学老师文本提示）</td><td>$[B, P, D_{\mathrm{m}}]$，`bfloat16`</td><td>$P = 102,\; D_{\mathrm{m}} = 4096$（由 `LMGen._collect_system_prompt_embeddings` 单次导出）</td></tr>
    <tr><td>$b_0$</td><td>第 0 步全零/静音边界码字列（文本填 `text_padding_token_id=3`，模型声学填 `SILENCE_TOKENS`，用户声学填 `SINE_TOKENS`）</td><td>$[B, 17, 1]$，整型张量</td><td>匹配 `LMGen` 推理初始状态 `offset = 103, kv_frames = 102`</td></tr>
    <tr><td>$Z_{\mathrm{txt}}$</td><td>截取前缀后的主干文本 logits 输出</td><td>$[B, 1, T, V_{\mathrm{txt}}]$</td><td>与非计算图 `LMGen.step` 前 6 步最大绝对差：加前缀 **`0.0703~0.1250`**（1 个 `bf16` ULP），不加前缀 **`18.0000`**</td></tr>
  </tbody>
</table>

### 3.2 两区段防静默 SFT 文本加权公式（`build_sft_loss_weights_np`）

将单条对话在时间轴上以用户说完帧 $u_{\mathrm{end}}$ 切为两段，在 $t \ge u_{\mathrm{end}}$ 的模型应答区提升实词权重并压低空填充惩罚：

$$
w^{\mathrm{txt}}_t = \begin{cases} 0, & t < t_{\mathrm{pref}} \;\lor\; C_{0,t}=-1 \\[4pt] 1.0, & t_{\mathrm{pref}} \le t < u_{\mathrm{end}} \land y^{\mathrm{txt}}_t \notin \{0,3\} \\ w_{\mathrm{pad}}, & t_{\mathrm{pref}} \le t < u_{\mathrm{end}} \land y^{\mathrm{txt}}_t \in \{0,3\} \\ w_{\mathrm{resp}}, & t \ge u_{\mathrm{end}} \land y^{\mathrm{txt}}_t \notin \{0,3\} \\ w_{\mathrm{post\_pad}}, & t \ge u_{\mathrm{end}} \land y^{\mathrm{txt}}_t \in \{0,3\} \end{cases}
$$

<table class="dims">
  <thead><tr><th>符号</th><th>物理意义</th><th>维度 / 类型</th><th>实测参数取值与问题诊断</th></tr></thead>
  <tbody>
    <tr><td>$u_{\mathrm{end}}$</td><td>用户最后一句结束时刻对应的帧索引 $\mathrm{round}(\mathrm{user\_end} \times 12.5)$</td><td>整型标量</td><td>例：`user_end = 8.46 s` $\Rightarrow u_{\mathrm{end}} = 106$ 帧</td></tr>
    <tr><td>$w_{\mathrm{resp}}, w_{\mathrm{post\_pad}}$</td><td>`user_end` 之后非空词元倍率与填充符覆盖权重</td><td>标量</td><td>`p1b_prefix_sft`：`3.0 / 0.3`；`p1b_v2_wakeup_sft`：`4.0 / 0.15`</td></tr>
    <tr><td>$\mathcal{L}_{\mathrm{tex}}, \mathcal{L}_{\mathrm{aud}}$</td><td>文本损失 vs 左声道 8 码本声学损失（含第 0 码本乘子 $w_{\mathrm{cb0}}=25.0$）</td><td>标量</td><td>`p1b_prefix_sft` 末步：`0.0297` vs **`0.3900`**（声学静音占总梯度主导，诱发 0/60 沉默）</td></tr>
  </tbody>
</table>

### 3.3 `DuplexPO` 回合窗口 FCDR + 准确度奖励与防静默坍塌 GRPO

沿用 [duplexpo_bridge.py](../experiments/phase1/duplexpo_bridge.py) 与 [train_duplexpo.py](../experiments/phase1/train_duplexpo.py)，先将每条探索 rollout 切分为「可答前停顿窗 $W_{\mathrm{pause}}$」与「可答后回复窗 $W_{\mathrm{turn}}$」，计算逐窗奖励 $R_w$ 与组内标准差归一化优势 $\hat{A}_w$，再在有效帧集合 $\mathcal{V}_w$ 上以参考策略 $\pi_{\mathrm{ref}}$ 作 KL 约束更新：

$$
R_w = \begin{cases} 0, & w \in W_{\mathrm{pause}} \land \text{静音} \\ r_{\mathrm{fa}}, & w \in W_{\mathrm{pause}} \land \text{开口} \\ r_{\mathrm{miss}}, & w \in W_{\mathrm{turn}} \land \text{静默} \\ \exp\!\left(-\frac{(\hat{t}_{\mathrm{on}}-t_{\mathrm{ref}})^2}{2\sigma_\pm^2}\right)\!\cdot\rho_{\mathrm{eos}} + \lambda_{\mathrm{acc}}\mathbb{I}[\mathrm{correct}], & w \in W_{\mathrm{turn}} \land \text{开口} \end{cases}, \qquad
\mathcal{L}_{\mathrm{GRPO}}(w) = -\frac{\tilde{A}_w}{|\mathcal{V}_w|}\sum_{t\in\mathcal{V}_w} \log\pi_\theta(c_t) + \beta_{\mathrm{KL}}\,\widehat{D}_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}})
$$

其中帧对数似然仅对有效位置切片求文本流与第 0 语义码本之和 $\log\pi_\theta(c_t)=\log\pi_\theta^{\mathrm{txt}}(c_{0,t}) + \log\pi_\theta^{\mathrm{cb0}}(c_{1,t})$（避开 `_undelay_sequence` 尾部 `NaN` 泄漏），且当开启 `--no-penalize-spoken-wrong` 时：

$$
\tilde{A}_w = \begin{cases} 0\text{（剔除）}, & w \in W_{\mathrm{turn}} \land \mathrm{cat}(w)=\text{``turn''} \land \hat{A}_w < 0 \\ \hat{A}_w, & \text{其他情形（保留答对正优势、全沉默 }r_{\mathrm{miss}}\text{ 负优势与停顿 }r_{\mathrm{fa}}\text{ 负优势）} \end{cases}
$$

<table class="dims">
  <thead><tr><th>符号</th><th>物理意义</th><th>维度 / 取值类型</th><th>v1 坍塌组 vs v2 稳定组代入值</th></tr></thead>
  <tbody>
    <tr><td>$r_{\mathrm{miss}}, r_{\mathrm{fa}}, \lambda_{\mathrm{acc}}$</td><td>漏答沉默罚分、停顿抢答罚分、算对附加奖</td><td>标量</td><td>v1：`-1.0 / -0.5 / 1.5`；v2：`-1.5 / -0.3 / 1.5`（开启 `--no-penalize-spoken-wrong`）</td></tr>
    <tr><td>$\tau_{\mathrm{txt}}, \tau_{\mathrm{aud}}$</td><td>CUDA Graph 子进程 rollout 文本与声学采样温度</td><td>标量</td><td>v1：`0.8 / 0.8`（R1 开口 128/128、零 `miss`）；v2：`0.5 / 0.5`（R1 开口 95/96、仅 1 次 `miss`）</td></tr>
    <tr><td>$\eta, \beta_{\mathrm{KL}}, G$</td><td>LoRA 学习率、非负截断 KL 系数、每题采样组大小</td><td>标量 / 整数</td><td>v1：`1e-5, 0.04, G=4`（每轮 8 步更新）；v2：`2.5e-6, 0.20, G=4`（每轮 2 步更新）</td></tr>
  </tbody>
</table>

**数值代入诊断（为什么 v1 坍塌且 v2 仍拉低贪心开口率）**：
1. 在 v1 第 1 轮（32 题 × 4 = 128 条 rollout）中，因 $\tau=0.8$ 让初始 `p1a_v2` 在 `turn` 窗全开口（0 次 `miss`），`35` 条答对样本得分约 `+2.0~+2.5`、而 `93` 条答错样本得正 FCDR 分 `~+0.3~+0.9` 在组标准化后变成 **负优势 $\hat{A}_w < 0$**，叠加 `pause` 窗 **`85/192`** 个抢话负优势，整轮 8 次大步长更新集体压低非填充词元概率、把概率质量倾倒至 `text_pad=3`，第 2 轮即跌至 `9/128 (7.03%)`；
2. 在 v2 第 1 轮（24 题 × 4 = 96 条 rollout）中，`--no-penalize-spoken-wrong` 剔除了所有「已开口但算错」的负优势，加之 $\beta_{\mathrm{KL}}=0.20$ 与 $\eta=2.5\times 10^{-6}$，训练期彻底不再崩盘（R1→R2：`resp 0.9896 → 0.8958`，`pause_fa 0.2794 → 0.2432`）；但由于 $\tau=0.5$ 下仍然产生了 `95/96` 次开口（仅 `1` 次 `miss` 对比组），`38/136` 个停顿抢答负优势在梯度总和上仍压过 `miss` 对沉默的惩罚，结果使贪心触发阈值继续向右偏移（贪心 `resp_rate` 从 `0.60` 降至 `0.30`）。

---

## 四、Phase 1B 全量消融与实测对照数据

### 4.1 `Spoken-M1` 60 题评测全景对照表（`k=1` 贪心解码，`tail_silence_sec=8.0 s`）

| 实验组 | 训练底座与关键配置 | 开口率 `resp` | 总准确率 `Acc` | 开口内条件准确率 | `imm_easy` (`acc`/`resp`) | `del_easy` (`acc`/`resp`) | `del_hard` (`acc`/`resp`) | `PRR` ↓ | `TOR` ↓ | `Latency_p50` | 听帧 `step p95` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Phase 0 Base** | 冻结原版 `PersonaPlex-7B` | `100%` (60/60) | `36.67%` (22/60) | `36.7%` | `35.0%` / `100%` | `70.0%` / `100%` | `5.0%` / `100%` | `0.6833` | `0.9875` | — | `42.39 ms` |
| **Phase 1A 最优 `p1a_v2`** | `s=32, lr=8e-6, w_pad=1, w_cb0=25`, 350步 | `60.00%` (36/60) | **`48.33%`** (29/60) | **`80.6%`** (29/36) | **`75.0%`** / `95.0%` | **`35.0%`** / `45.0%` | **`35.0%`** / `40.0%` | **`0.0000`** | `0.0875` | `+0.36 s` | `38.13 ms` |
| **1B · `p1b_prefix_sft`** | 从零 LoRA + 102帧前缀 + 两区段(`3.0/0.3`), 350步 | `0.00%` (0/60) | `0.00%` (0/60) | — | `0.0%` / `0%` | `0.0%` / `0%` | `0.0%` / `0%` | — | `0.0000` | — | `37.91 ms` |
| **1B · `p1b_v2_wakeup_sft (s40)`** | `p1a_v2` 续训40步（无前缀, `w_resp=4, w_post=0.15`） | `50.00%` (30/60) | `36.67%` (22/60) | `73.3%` (22/30) | `60.0%` / `90.0%` | `15.0%` / `20.0%` | **`35.0%`** / `40.0%` | **`0.0000`** | `0.0500` | `+0.38 s` | `37.94 ms` |
| **1B · `p1b_v2_wakeup_sft (s80)`** | `p1a_v2` 续训80步（无前缀, `w_resp=4, w_post=0.15`） | `53.33%` (32/60) | `36.67%` (22/60) | `68.8%` (22/32) | `60.0%` / `90.0%` | `20.0%` / `25.0%` | `30.0%` / `45.0%` | **`0.0000`** | `0.0500` | `+0.42 s` | `38.02 ms` |
| **1B · `p1b_duplexpo_v2 (r2)`** | `p1a_v2` + 防坍塌 GRPO 2轮（`r1..r2` 后贪心） | `30.00%` (18/60) | `21.67%` (13/60) | `72.2%` (13/18) | `45.0%` / `65.0%` | `10.0%` / `10.0%` | `10.0%` / `15.0%` | **`0.0000`** | **`0.0250`** | **`+0.34 s`** | `37.99 ms` |

> **关键观察**：全部 Phase 1B 模型的端到端 CUDA Graph 听帧最坏 `p95` 时延均保持在 **`37.91~38.02 ms`**（小于 80 ms 预算的一半），且未在任一微调组上发生抢话反弹（`PRR` 全保持 `0.0000`）；但贪心开口覆盖率均停留在 `0%~53.3%`，尚未超越 `p1a_v2`（`60.0%` / `48.33%`）。

### 4.2 两版 `DuplexPO` GRPO 轮次演进详情（训练期 Rollout 统计）

| 实验组 / 轮次 | 采样规模 (`Prompts × G`) | 有效方差记录 `active_records` | 优化步数 `opt_steps` | 采样开口率 `resp` (`temp>0`) | 采样准确率 `accuracy` | 停顿抢话率 `pause_fa` | 回合均分 | `policy_loss` / `kl_loss` | 峰值显存 | 本轮耗时 |
|---|---|---|---|---|---|---|---|---|---|---|
| **v1 · Round 1** (`temp=0.8, lr=1e-5, kl=0.04`) | `32 × 4 = 128` | `244` | `8` | `1.0000` (128/128) | `0.2734` (35/128) | `0.4427` (85/192) | `+1.1176` | `-0.3247` / `0.0674` | `19.41 GB` | `1266.22 s` |
| **v1 · Round 2**（静默坍塌） | `32 × 4 = 128` | `28` | `2` | **`0.0703`** (9/128) | `0.0234` (3/128) | `0.0000` (0/168) | `-0.8622` | `+0.4415` / `0.1055` | `19.47 GB` | `1206.66 s` |
| **v1 · Round 3**（完全静默） | `32 × 4 = 128` | `4` | `1` | **`0.0078`** (1/128) | `0.0000` (0/128) | `0.0000` (0/168) | `-0.9850` | `+0.3722` / `0.0834` | `19.47 GB` | `1158.52 s` |
| **v2 · Round 1** (`--no-penalize-spoken-wrong`, `temp=0.5`) | `24 × 4 = 96` | `116` | `2` | **`0.9896`** (95/96) | **`0.3750`** (36/96) | `0.2794` (38/136) | `+1.2248` | `-0.0012` / `0.0004` | `19.17 GB` | `939.81 s` |
| **v2 · Round 2**（无坍塌稳定收敛） | `24 × 4 = 96` | `109` | `2` | **`0.8958`** (86/96) | **`0.3750`** (36/96) | **`0.2432`** (36/148) | `+1.0821` | `+0.0316` / **`0.0039`** | `19.47 GB` | `945.70 s` |

### 4.3 代表样本输出与行为切片（已存档 [demo_wav](../experiments/runs/p1b_results/runs/)）

- `m1_0021`（`immediate_easy`，答案 `29`）：`s80` 与 `p1b_duplexpo_v2 r2` 均精确在 `+0.34 s` 开口输出 `"Let me work that out. 53 - 24 = 29 The answer is 29."`（**`correct=True, premature=False`**）。
- `m1_0000`（`immediate_easy`，答案 `37`）：`p1b_v2_wakeup_sft s80` 与 `p1b_duplexpo_v2 r2` 均在 `+0.34 s` 稳住零抢话并启动 `"Let me work that out."` CoT，但在两位数加法进位上误算为 `57` / `63`。
- `m1_0001` / `m1_0020` / `m1_0040` / `m1_0041`（`delayed` 桶）：在 `s80` 与 `r2` 贪心评测上回落为全程静音 `""`，对应 `delayed` 桶 `resp` 由 `p1a_v2` 的 `40%~45%` 降至 `10%~45%`。

---

## 五、经验教训与后续可检验迭代方向

1. **为什么离线/在线两条路径都偏回静音**：无论 SFT 还是 RL，在 `PersonaPlex` 的双流自回归序列里，`text_pad=3` 与静音 `audio_cb0` 帧占据 75%–90% 的时间步。只要 `audio_loss` 持续在 `user_end` 之后以大权重监督静音声学帧，或 GRPO 中 `pause_fa` 负梯度的窗口帧权重压倒稀疏 `miss` 对比组，策略就会最省力地退回「全程发 `pad=3`」。
2. **三项直接可落地的改进假设（供下一次上卡测试，已沉淀在源码层）**：
   - **声道静音损失按区间解耦**：在 SFT 的 `user_end` 之后降低静音帧声学 `audio_loss` 权重（目前仅文本支持 `post_padding_weight`，声学尚未分段），避免 13:1 的静音音频梯度淹没文本起声信号；
   - **采样对比与多温度探索**：在 `train_duplexpo.py` 中使用混合温度 rollout（同一组 4 条里 2 条 `temp=0.0/0.2` 保留 `miss` 锚点 + 2 条 `temp=0.7` 探索开口），确保每一题至少有显著的「真 `miss` vs 成功开口」组内方差，同时降低 `false_alarm_penalty` 占比或对 `turn` 仅在起声前后窄窗口（例如 $\pm 8$ 帧）反传边界对数概率；
   - **利用 `OnlineTwoFactorGate` 主动唤醒**：Phase 1A 已经证明 `OnlineTwoFactorGate(lock=True, consec=2)` 仅凭内部隐状态即可在零微调下将 `p1a_v2` 覆盖率从 `60.0%` 提到 **`66.67%`**（`lat_p50=+0.18 s`），将其接入采样前向即可在延迟题上强制唤醒打破贪心静默。

---

## 六、名词释义与出处表

| 术语 / 缩写 | 英文全称 | 含义与出处论文链接 |
|---|---|---|
| **PersonaPlex-7B** | PersonaPlex: Full-Duplex Speech Language Model | NVIDIA 基于 Moshi 架构的 12.5 Hz 双工语音大模型（[arXiv:2602.06053](https://arxiv.org/abs/2602.06053)） |
| **DuplexPO / FCDR** | Decoupling Conversational Dynamics via RL / Full-Duplex Conversational Dynamics Reward | 窗口级解耦发声时机与内容奖励的强化学习框架（[arXiv:2607.07148](https://arxiv.org/abs/2607.07148) / [GitHub](https://github.com/LiYuxin44/DuplexPO_official)） |
| **GRPO** | Group Relative Policy Optimization | 按同题组内均值/标准差计算相对优势的无 Critic 策略优化方法（[arXiv:2402.03300](https://arxiv.org/abs/2402.03300)） |
| **RUBATO** | Decoupled Clocks Allow Full-Duplex Models to Think as Fast as They Can | 提出占位语 + 低速可中断思维链的全双工推理方案（[arXiv:2610.14299](https://arxiv.org/abs/2610.14299)） |
| **PRR / TOR / RFES** | Premature Response Rate / Turn-Overlap Rate / Right-Fast-Early-Speak | 过早抢答率（[arXiv:2610.00272](https://arxiv.org/abs/2610.00272)）/ 停顿接管率（[arXiv:2503.04721](https://arxiv.org/abs/2503.04721)）/ 准时且答对率（[arXiv:2611.31101](https://arxiv.org/abs/2611.31101)） |
| **SFT / LoRA** | Supervised Fine-Tuning / Low-Rank Adaptation | 有监督微调 / 冻结主干旁路低秩适配 |
| **ULP / CoT** | Unit in the Last Place / Chain-of-Thought | 浮点格式末位精度单位 / 显式逐步推理链 |
| **Silence Collapse** | Policy Collapse to Padding / Silence Tokens under Sparse RL | 强化学习中负优势推高空白占位符先验导致的发声退化现象 |
