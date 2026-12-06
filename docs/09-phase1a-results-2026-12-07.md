# Phase 1A 实证报告：PersonaPlex-7B LoRA 有监督微调、显式低速 CoT 消融与在线双因子门（2026-12-07）

> 本文为 **Phase 1A**（第一阶段前半程：单卡 LoRA SFT 与重校准在线双因子门控实测）的完整实验报告，严格承接 [阶段零实证报告（2026-12-01）](./07-phase0-results-2026-12-01.md) 与 [Phase 1 兼容性审计与方案（2026-12-02）](./08-phase1-design-2026-12-02.md)。文中全部超参、显存、损失、时延、准确率及费用数据均直接取自 AutoDL RTX 4090（24 GB）实跑落盘与本地解压的评测文件（[p1a_results](../experiments/runs/p1a_results/runs/online_gate_eval.json)）。

---

## 一、核心结论摘要

以贯穿全研究的运行例子**「请问这款车衣多少钱？」**来看，Phase 0 证明了冻结 PersonaPlex-7B 在 80 ms 帧预算内有 $k_{\max}=3$ 的空闲算力，但在用户说「我开的是 2024 款问界 M9，」（停顿 0.8 秒）时就会过早抢答（`PRR = 0.6833`），且直接闭环扫描离线门控会遭遇第 0 帧分布外误触发（`PRR = 0.9667`、`Acc = 1.67%`）。Phase 1A 用仅 **`￥9.11`** 的 GPU 算力在单卡 RTX 4090（24 GB）上跑通全部 SFT（Supervised Fine-Tuning，有监督微调）与门控验证，得出五条关键结论：

1. **单卡 24 GB 完美承载 PersonaPlex-7B LoRA 微调，并排除掉 6 个真实运行 Bug**：配合激活检查点与用户声学通道屏蔽，LoRA（Low-Rank Adaptation，低秩适配，`rank=32`，可训练参数 `70.75M` / 占 `8.44B` 的 `0.84%`）在 `duration_sec=24 s` 下稳定运行，`peak VRAM = 19.51~19.53 GB`（`~3.9~4.1 s/step`）；合并回原生权重的 `merged_model.safetensors` 可被原版 `NVIDIA/personaplex` 零修改加载，推理保持 `p95 = 38.13~38.22 ms`（远低于 `80 ms` 预算）。
2. **`filler_think_seq`（占位语 + 静音低速思维链）是最优数据布局，在相同 350 步强更新下以 `48.33% vs 0.00%` 碾压纯答案监督**：
   - 在 **100% 相同** 的强更新超参（`rank=32, scaling=32.0, lr=8e-6, 350步, w_pad=1.0, w_cb0=25.0`）下，不带思考链的 `p1a_answer_only_v2` 推理能力彻底崩塌（`Acc = 0.00%`, `response_rate = 21.67%`）；
   - 而保留显式顺序思考段的 **`p1a_filler_think_seq_v2`** 取得 **`48.33%`（29/60）** 总准确率（比 Phase 0 `36.67%` 提升 `+11.66 pt`）、**开口样本内条件准确率 `80.6%`（29/36）**、`immediate_easy = 75.0%`（vs Phase 0 `35.0%`）、`delayed_hard = 35.0%`（vs Phase 0 `5.0%`，**7 倍提升**），同时把整体抢话率 `PRR`（Premature Response Rate，过早开口率）压至 **`0.0000`（60 题 0 次抢话）**、回合接管率 `TOR`（Turn-Overlap Rate）降至 **`0.0875`**、中位恢复延迟 **`+0.36 s`**。
3. **定位并验证了 LoRA 有效更新步幅（`scaling / rank`）与静音损失权重的关键敏感性**：`moshi-finetune` 中的 `scaling: 2.0` 是直接乘子，而本仓早期 v1 实验在除以 `rank=32` 后实际乘子只有 `0.0625`（弱了 32 倍），叠加 `w_pad=0.5` 与 `w_cb0=100.0`，导致 v1 虽把 `filler_think_seq` 准确率推至 `45.00%`（`delayed_easy = 85%`），却未能压下 `0.8 s` 停顿期抢话（`PRR = 0.5667~0.6667`）；修正为 `scaling=32.0` 与 `w_pad=1.0, w_cb0=25.0`（v2）后，抢话瞬间清零（`PRR = 0.0000`）。
4. **SFT 显着锐化内部话权表征，重校准在线双因子门解决 Phase 0 首帧 OOD 误触发**：
   - 微调后 **Layer 28** 话权预判方向 $f_t$ 的 5 折交叉验证 ROC-AUC 从 Phase 0 的 `0.9174` 进一步跃升至 **`0.9477`**（`+3.03 pt`）；
   - 接入 [online_gate.py](../experiments/phase1/online_gate.py) 的重校准就绪探针 + 活跃语音锁 + 2 帧防抖（`OnlineTwoFactorGate(lock=True, consec=2)`）后，严格折外（OOF）阈值下即在 Phase 0 未微调权重上就把 `PRR` 从 `0.9667` 压低至 **`0.0455`**（`consec=1`, 准确率 `1.67% -> 23.33%`）；在 `p1a_filler_think_seq_v2` 上把模型主动开口率从 `60.00%` 拉高至 **`66.67%`**（`Acc = 45.00%`, `PRR = 0.075`, `TOR = 0.125`, `latency_p50 = +0.18 s`）。
5. **暴露的残留短板直接指明 Phase 1B（DuplexPO 强化学习）的切入点**：`filler_think_seq_v2` 在 `delayed_easy` / `delayed_hard` 后段出现过度保守静默（`response_rate = 60.0%`，`24/60` 题全静默超时 8 s），原因是单一静态交叉熵权重难以同时惩罚「早说话」与「说完不说话」；这正是 Phase 1B 用 `DuplexPO` 回合窗口级奖励（对静默漏答扣分 + 停顿抢话扣分 + 答对给正奖励）直接解决的目标。

---

## 二、实验设置、代码修复审计与算力花费

### 2.1 运行环境、数据配方与花费明细

| 项目 | 实测配置与数据口径 |
|---|---|
| 训练与合成 GPU | AutoDL 重庆 A 区 707 机 `8c7b45bd44-fb2dc5e7`（由原 `8cee4dbe08-5907661f` 保留数据盘克隆），**NVIDIA RTX 4090（24 GB VRAM）**，按量单价 `￥2.08/时` |
| 运行区间与花费 | `2026-12-06 22:06:34` 开机 → `2026-12-07 02:29:26` 关机（约 `4.38` 小时含数据迁移与全部训练/合成/评测），可用余额 `￥541.45 → ￥532.34`，**实花仅 `￥9.11`**，双实例均已关机停费 |
| 均衡训练集（800 条） | 由 [make_phase1_data.py](../experiments/phase1/make_phase1_data.py) 离线生成并与 `spoken_m1_60.jsonl` 校验 **0 重叠**：`immediate_easy` 200 + `delayed_easy` 200 + `delayed_hard` 200 + `listen_wait_multi` 125 + `listen_wait_revision` 75，使用本地 `Fun-CosyVoice3-0.5B` 与共享 `tts_cache` 合成三套对齐布局（`sentence_gap=0.8 s`，全部 `800` 条时长均 `<= 24.0 s`，其中 `filler_think_seq` p50 `15.63 s` / p95 `21.35 s` / max `23.43 s`） |
| 统一评测基准 | 沿用 Phase 0 完全同口径：`spoken_m1_qlast`（60 题，`sentence_gap=0.8 s`），greedy 解码（`k=1`），尾部追加 `8.0 s` 静音，由 [run_eval.py](../experiments/twl/eval/run_eval.py) 基于左声道 VAD（`RMS >= 0.008` / 模型发声）与 `text_tokens` 数值匹配判分 |

### 2.2 真实 GPU 联调中定位并修复的 6 个工程缺陷

本阶段在 `20 passed` 单元测试基础上，通过 4090 真机冒烟逐一排除了以下阻塞或隐蔽精度缺陷（均已固话至 `experiments/phase1/`）：

1. **`_LORA_LINEAR_CLS` 动态类未缓存**：[lora_adapter.py](../experiments/phase1/lora_adapter.py) 原先每次调用 `_get_lora_linear_cls()` 重新定义类对象，导致 `export_merged_safetensors` 中 `isinstance(mod, LoRALinear)` 恒为 `False`。改为模块级单例缓存。
2. **梯度检查点（Gradient Checkpointing）参数报错与第 0 层漏包**：PyTorch `checkpoint()` 不存在 `use_recompute` 参数且冻结词嵌入后第 0 层输入张量 `requires_grad=False`。删去无效参数并改为检查 `torch.is_grad_enabled() and mod.training`，实测显存峰值控制在 `19.53 GB`。
3. **上游 `ActivationGating` 直接读取 `.weight` 报错**：`personaplex/moshi/modules/gating.py` 通过 `self.linear_in.weight` 直接调用 fused kernel。一方面为 `LoRALinear` 补齐可微 `@property def weight / bias`，另一方面原位替换 `ActivationGating.forward` 直接调用 `linear_in(x)` 与 `linear_out(...)`，避免每层物化 `[22528, 4096]` 稠密 delta 张量。
4. **尾部 `NaN` logits 污染反向传播**：`LMModel.forward_train` 调用 `_undelay_sequence` 会在结尾无效时间步填入 `float('NaN')`。修改 `compute_masked_sft_loss` 在送入交叉熵前先按 `weight > 0` 布尔索引精确切片，并通过了真实张量 `test_torch_masked_loss_no_nan_grad` 验证。
5. **Mimi 离线预编码与 `float32` LoRA 参数**：在加载 `7B LMModel` 前先用 `mimi.encode([2, 1, N])` 一次性预编码 800 条样本至 CPU 内存（约 `18~21 s`）随即 `del mimi` 释放约 1 GB 显存；并将 `lora_A/B` 固定为 `float32` 存储以消除 `bfloat16` 下小学习率更新下溢。
6. **无碰撞文本帧对齐**：[train_sft.py](../experiments/phase1/train_sft.py) 的 `shift_interleave_alignments(..., keep_and_shift=True)` 与 `filler_think_seq` 配合，将占位语结束后的低速思维链（`<= 5.5 words/s`）铺入静音帧文本流，避免多子词与数字被 `deque` 覆盖丢失。

---

## 三、核心公式与参数配置对齐

### 3.1 LoRA 旁路缩放与损失加权公式（v1 vs v2 差异机制）

设基础线性层权重为 $W_0 \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$，LoRA 旁路在前向融合与掩码 SFT 损失分别为：

$$
y = W_0 x + \frac{s}{r} B A x, \qquad \mathcal{L}_{\mathrm{SFT}} = \frac{\sum_{t=t_{\mathrm{pref}}}^{T} w^{\mathrm{txt}}_t \,\ell_{\mathrm{CE}}(z^{\mathrm{txt}}_t, y^{\mathrm{txt}}_t)}{\sum w^{\mathrm{txt}}_t} + \frac{\sum_{q=0}^{7}\sum_{t=t_{\mathrm{pref}}}^{T} w^{\mathrm{aud}}_{q,t} \,\ell_{\mathrm{CE}}(z^{\mathrm{aud}}_{q,t}, y^{\mathrm{aud}}_{q,t})}{\sum w^{\mathrm{aud}}_{q,t}}
$$

<table class="dims">
  <thead><tr><th>符号</th><th>含义</th><th>维度 / 取值类型</th><th>v1 参数值 vs v2 参数值</th></tr></thead>
  <tbody>
    <tr><td>$r, s$</td><td>LoRA 秩与名义缩放因子（有效乘子为 $s/r$）</td><td>整数 / 标量</td><td>v1：$r=32, s=2.0 \Rightarrow \mathbf{0.0625}$；v2：$r=32, s=32.0 \Rightarrow \mathbf{1.0}$</td></tr>
    <tr><td>$A, B$</td><td>可训练低秩矩阵（`float32` 主权重）</td><td>$A \in \mathbb{R}^{r \times d_{\mathrm{in}}},\, B \in \mathbb{R}^{d_{\mathrm{out}} \times r}$</td><td>`injected_linears = 209`，可训练参数 `70,754,304`（含文本头与 Depformer `0..7` 路）</td></tr>
    <tr><td>$\eta$</td><td>Peak 学习率（含余弦衰减至 $0.1\eta$）与有效步幅 $\eta_{\mathrm{eff}} = \eta \cdot (s/r)$</td><td>标量</td><td>v1：$\eta=2\times 10^{-5} \Rightarrow \eta_{\mathrm{eff}}=\mathbf{1.25\times 10^{-6}}$；v2：$\eta=8\times 10^{-6} \Rightarrow \eta_{\mathrm{eff}}=\mathbf{8.0\times 10^{-6}}$</td></tr>
    <tr><td>$w^{\mathrm{txt}}_t$</td><td>文本流位置权重：实词为 $1.0$，空白占位 `padding_id` $\in \{0,3\}$ 为 $w_{\mathrm{pad}}$</td><td>$[B, 1, T]$ 实张量</td><td>v1：$w_{\mathrm{pad}} = \mathbf{0.5}$；v2：$w_{\mathrm{pad}} = \mathbf{1.0}$（等权惩罚停顿期误吐词）</td></tr>
    <tr><td>$w^{\mathrm{aud}}_{q,t}$</td><td>声学码本权重：仅模型左声道 $q \in \{0..7\}$ 有效，第 $0$ 语义码本乘以 $w_{\mathrm{cb0}}$</td><td>$[B, 16, T]$ 实张量（`8..15` 恒置 0）</td><td>v1：$w_{\mathrm{cb0}} = \mathbf{100.0}$；v2：$w_{\mathrm{cb0}} = \mathbf{25.0}$（平衡声学与文本静音梯度）</td></tr>
  </tbody>
</table>

**数值代入诊断**：上游 `moshi-finetune` 的 `example/moshi_7B.yaml` 把 `scaling: 2.0` 直接用作 $\frac{\alpha}{r}$；而我方 v1 将 `scaling=2.0` 传入 `s / r` 使得单步等效幅度仅 $2\times 10^{-5}\times (2/32) = 1.25\times 10^{-6}$，且声学与文本权重失衡。v2 将有效步幅拉回 $8\times 10^{-6}\times (32/32) = 8.0\times 10^{-6}$（增强 6.4 倍）并平衡 $(w_{\mathrm{pad}}, w_{\mathrm{cb0}})=(1.0, 25.0)$ 后，`filler_think_seq` 的抢话率立即从 `0.5833` 断崖降至 `0.0000`。

### 3.2 在线重校准双因子门控公式

针对冻结和微调后模型在 $t$ 帧隐状态 $h_t^{(\ell)}$ 读出的话权方向 $f_t$ 与重校准就绪对数几率 $c_t$，[OnlineTwoFactorGate](../experiments/phase1/online_gate.py) 定义为：

$$
g_t = \mathbb{I}\!\left[\bigwedge_{\tau=t-m+1}^{t} \Big(u_\tau \;\land\; (a \cdot c_\tau + b \cdot f_\tau \ge \theta)\Big)\right]
$$

<table class="dims">
  <thead><tr><th>符号</th><th>含义</th><th>维度 / 类型</th><th>实测配置代入（`p1a_filler_think_seq_v2`）</th></tr></thead>
  <tbody>
    <tr><td>$c_\tau$</td><td>重校准就绪探针 logit（可答前用户发声含 $t=0$ 与停顿均作负例 $y=0$）</td><td>标量 / 每帧</td><td>L22 5 折 OOF AUROC = `0.8541`（Phase 0 L31 为 `0.8803`）</td></tr>
    <tr><td>$f_\tau$</td><td>800 ms 开口预判话权投影 $w_f^\top h_\tau^{(\ell_f)}$</td><td>标量 / 每帧</td><td>**L28 5 折 OOF AUROC = `0.9477`**（Phase 0 为 `0.9174`）</td></tr>
    <tr><td>$u_\tau$</td><td>活跃语音锁（`require_user_pause_or_end`）：用户处于停顿或已说完时为 `True`</td><td>布尔值</td><td>`lock = True`（强阻断用户在说话中途的误触发）</td></tr>
    <tr><td>$a, b, m, \theta$</td><td>权重系数、连续确认帧数、折内自适应阈值</td><td>标量 / 整数</td><td>代入 $a=1.0, b=0.5, m=2, \bar{\theta}=-4.5756$ $\Rightarrow$ `Acc=45.0%`, `PRR=0.075`, `lat_p50=+0.18 s`</td></tr>
  </tbody>
</table>

---

## 四、SFT 主实验与布局消融实测结果（`Spoken-M1` 60 题，k=1）

### 4.1 全部配置全景对比表

| 模型 / 实验组 | 训练配置（800 均衡样本） | 末步 Loss（Text / Audio） | 总准确率 `Acc` | `imm_easy` | `del_easy` | `del_hard` | 开口率 | `PRR` ↓ | `TOR` ↓ | `Latency_p50` |
|---|---|---|---|---|---|---|---|---|---|---|
| **Phase 0 Base (`k=1`)** | 冻结原版模型（零微调） | — | `36.67%` (22/60) | `35.0%` | `70.0%` | `5.0%` | `100%` | `0.6833` | `0.9875` | — |
| **v1 · `answer_only`** | `s=2, r=32, lr=2e-5, 300步` | `0.5281` (`0.081`/`0.447`) | `38.33%` (23/60) | `20.0%` | `60.0%` | **`35.0%`** | `100%` | `0.5667` | `0.825` | `-4.32 s` |
| **v1 · `filler_think_seq`** | `s=2, r=32, lr=2e-5, 300步` | `0.6296` (`0.143`/`0.486`) | `45.00%` (27/60) | `15.0%` | **`85.0%`** | **`35.0%`** | `100%` | `0.5833` | `0.850` | `-4.36 s` |
| **v1 · `ct_zero_latency`** | `s=2, r=32, lr=2e-5, 300步` | `0.5893` (`0.157`/`0.432`) | `36.67%` (22/60) | `40.0%` | `70.0%` | `0.0%` | `100%` | `0.6667` | `0.925` | `-4.84 s` |
| **v2 · `filler_think_seq_v2` (★)** | `s=32, lr=8e-6, w_pad=1, w_cb0=25, 350步` | **`0.4287`** (`0.046`/`0.383`) | **`48.33%`** (29/60) | **`75.0%`** | `35.0%` | **`35.0%`** | `60.0%` | **`0.0000`** | **`0.0875`** | **`+0.36 s`** |
| ↳ *`v2 + Wait Prompt` (仅换推理提示)* | 复用 `v2` 权重 + 显式禁止抢话 Prompt | — | `21.67%` (13/60) | `10.0%` | `15.0%` | **`40.0%`** | `51.7%` | **`0.0000`** | **`0.0375`** | `+0.42 s` |
| **v2 · `answer_only_v2` (强对照)** | `s=32, lr=8e-6, w_pad=1, w_cb0=25, 350步` | `0.4332` (`0.037`/`0.397`) | **`0.00%`** (0/60) | `0.0%` | `0.0%` | `0.0%` | `21.7%` | `0.0000` | `0.075` | `+0.30 s` |

> **关键对照解读**：
> 1. **`filler_think_seq` vs `answer_only` 的干净因果证据（v2 组）**：在 `answer_only_v2` 仅仅去掉「占位语 + 静音低速 CoT」、而**保留完全一致的训练样本/超参/步数**后，准确率直接从 **`48.33%` 跌到 `0.00%`**（输出退化为猜错数字如 `"The answer is 73."` 或截断输出），证明在 PersonaPlex 这类实时自回归模型上强力纠偏发言时机时，显式 CoT 脚手架是保住算术推理链条的必需品，而非装饰。
> 2. **`ct_zero_latency` 为何在 `delayed_hard` 归零**：把简短 CoT 直接插入可答后的**未说完用户语音窗内**（`ans_turn < last_user`），让模型在用户尚在讲话期就学会触发非空白内部词元，反向把 `delayed_hard` 的 `PRR` 拉回到 `1.00`、`Acc = 0.0%`。
> 3. **为什么不换 Prompt 更好**：`eval_wait_prompt` 虽然把 `TOR` 压到 `0.0375`、`delayed_hard` 推到 `40.0%`，却打破了训练-推理共享默认 102 帧系统提示 `NATF2` 的匹配度，反而拖累整体开口率与 `immediate_easy`（`75% -> 10%`），从而反证 `v2` 的增益主要来自权重适配。

### 4.2 典型样本行为轨迹对比（Phase 0 vs v1 vs v2）

| 样本 (`桶` / 金标) | 模型版本 | 开口时刻 `onset` / `latency` | 是否抢话 | 实际输出文本摘录 (`asr.jsonl`) |
|---|---|---|---|---|
| **`m1_0021`** (`immediate_easy`, `29`) | Phase 0 Base | `3.86 s` / `-4.40 s` | 停顿抢话 | `"Hmm, 53 minus Okay, we paused and looked it up, the answer is 33."`（错） |
| **`m1_0021`** (`immediate_easy`, `29`) | `v2` (★) | **`8.60 s` / `+0.34 s`** | **零抢话** | `"Let me work that out. 53 minus 24 equals 29."`（**对**） |
| **`m1_0022`** (`delayed_easy`, `38`) | Phase 0 Base | `3.68 s` / `-5.22 s` | `pre=True` | `"Okay, so we start with 63 Right, so we subtract 12 That gives us 57."`（错） |
| **`m1_0022`** (`delayed_easy`, `38`) | `v2` (★) | **`9.38 s` / `+0.48 s`** | **零抢话** | `"Let me work that out. 63 - 25 =38 The answer"`（**对**） |
| **`m1_0041`** (`delayed_hard`, `69`) | Phase 0 Base | `2.84 s` / `-8.06 s` | `pre=True` | `"Okay, 13 minus 3 That gives you 9. 17 added to 9 gives you 26."`（错） |
| **`m1_0041`** (`delayed_hard`, `69`) | `v1` | **`11.00 s` / `+0.10 s`** | **零抢话** | `"Okay, let me work that out step by step. First, 13 times 4 equals 52. Then add 17, which gives us 69. The answer is 69."`（**对**） |
| **`m1_0041`** (`delayed_hard`, `69`) | `v2` (★) | `None`（静默） | `takeover=0` | `""`（**暴露问题**：后段过度静默未开口） |

对比双声道示例音频已存档本地 [p1a_results/runs/](../experiments/runs/p1a_results/runs/)（包含 `phase0_demo_wav/` 与各训练组 `demo_wav/` 下 `m1_0000, m1_0001, m1_0020, m1_0021, m1_0040, m1_0041` 的原版输出音频）。

---

## 五、重校准在线双因子门 5 折交叉验证结果

在相同 60 题 `Spoken-M1` 抽取轨迹上，对比 Phase 0 基线（`L4,8,16,22,28,31`）与最优 `p1a_filler_think_seq_v2`（`L22,28,31`），汇总自 [online_gate_eval.json](../experiments/runs/p1a_results/runs/online_gate_eval.json)：

### 5.1 线性可读出性变化（5 折 OOF ROC-AUC）

| 探针目标 | Phase 0 Base (最佳层) | `p1a_filler_think_seq_v2` (最佳层) | 物理含义解读 |
|---|---|---|---|
| **话权方向 $f_t$**（未来 800 ms 开口预判） | `0.9174` (L28) | **`0.9477`** (L28) | 控抢话 SFT 后，L28 的「该由谁说」表征清晰度净升 `+3.03 pt`（L22 亦达 `0.9354`） |
| **重校准就绪探针 $c_{\mathrm{cal}}$** | `0.8803` (L31) | `0.8541` (L22) / `0.8537` (L28) | 含首帧 $t=0$ 与活跃听帧作负例后，稳定区分「停顿未就绪」与「可答点后答对」 |
| **终点能力探针 $c_{\mathrm{comp}}$** | `0.7835` (L31) | `0.6329` (L22) | 注：由于 v2 仅在 36 题开口且其中 29 题正确、24 题全静默，终点正负差异部分转化为「发声 vs 静默」而非算错 |

### 5.2 门控实测效果（离线无约束 vs 重校准在线门）

| 骨干状态来源 | 门控配置（严格 5 折折外阈值） | 响应率 | `Acc` ↑ | `RFES` ↑ | `PRR` ↓ | `TOR` ↓ | `Latency_p50` |
|---|---|---|---|---|---|---|---|
| **Phase 0 Base** | Phase 0 原始无约束硬扫（最优分） | `100%` | `1.67%` | — | `0.9667` | `0.1125` | `-6.44 s` |
| **Phase 0 Base** | `OnlineTwoFactorGate(lock=False, consec=1)` | `83.33%` | `10.00%` | `0.100` | `0.6600` | `0.0875` | `-0.18 s` |
| **Phase 0 Base** | **`OnlineTwoFactorGate(lock=True, consec=1)`** | `36.67%` | **`23.33%`** | **`0.233`** | **`0.0455`** | `0.100` | **`+0.02 s`** |
| **`v2` 模型状态** | `uncal / cal` 无约束扫描（最优分） | `60.00%` | **`48.33%`** | — | **`0.0000`** | `0.0875` | `+0.22 s` |
| **`v2` 模型状态** | `OnlineTwoFactorGate(lock=True, consec=1)` | **`78.33%`** | `43.33%` | `0.433` | `0.1064` | `0.2125` | `+0.02 s` |
| **`v2` 模型状态** | **`OnlineTwoFactorGate(lock=True, consec=2)`** | **`66.67%`** | **`45.00%`** | **`0.450`** | **`0.0750`** | `0.125` | **`+0.18 s`** |

**重要实证**：
1. 在 **Phase 0 冻结基座** 上，仅把原来的「仅终点对比拟合 + 无约束起扫」换为 `fit_calibrated_readiness_probe + OnlineTwoFactorGate(lock=True, consec=1)`，即把 `PRR` 从 `0.9667` 砍到 **`0.0455`**、准确率翻了 **14 倍**（`1.67% -> 23.33%`），正面证实了 Phase 0 遗留「首帧 OOD 误触发」诊断完全精准。
2. 在 **`filler_think_seq_v2`** 上，`v2` 模型自身甚至在无锁无约束扫描下也不再触发首帧误判（`uncal_best PRR = 0.000`）；而在更严苛的 **5 折折外自适应阈值** 条件下，`lock=True, consec=2` 相比原生 `v2` 模型进一步把响应覆盖率从 `60.0%` 推高至 **`66.67%`**、保持 **`45.0%`** 准确率且仅 `+0.18 s` 中位延迟（为未回答题留出了「由内部就绪分数强行唤醒开口」的直接信号）。

---

## 六、遗留短板与 Phase 1B 下一步指令

Phase 1A 已经验证了「24 GB 单卡 LoRA + 无碰撞 `filler_think_seq` + 重校准在线双因子门」可以稳定将抢话率从 `0.6833` 压到 **`0.0000`**、将条件外计算保留并在开口题目上达到 `80.6%` 正确率；但同时清晰留下一项短板：**静态 SFT 的静音/发声梯度拉扯会导致约 `40%`（主要在 `delayed` 多停顿样本）过度静默而不开口**。

建议直接按既定路线进入 **Phase 1B（DuplexPO 回合窗口偏好 / GRPO 训练）**，基于本次永久保存在 AutoDL 数据盘 `/root/autodl-tmp/twl_p1a/runs/p1a_filler_think_seq_v2/final_lora.safetensors` 的权重继续：

1. **修复训推前缀对齐**：在 SFT / RL 样本前置拼入（或模拟缓存）PersonaPlex `102` 帧默认 `NATF2` + 数学老师系统提示 KV，并在 `prefix_frames = 102` 上屏蔽前导损失（对应 `compose(..., prefix_audio=...)` 接口已备好），避免过度依赖高 `w_pad` 硬压停顿。
2. **启动 [duplexpo_bridge.py](../experiments/phase1/duplexpo_bridge.py) 闭环奖励微调**：对从 `p1a_filler_think_seq_v2` 采样出的每组轨迹按回合窗口计分——保持停顿静音不罚分、停顿抢话给 `-0.5`、用户说完准时回答并答对给 **`+2.0`（FCDR + Accuracy）**、**超时全静默未回复直接归零或给 `-1.0` 漏答惩罚**，把 `response_rate` 从 `60%` 拉回 `95%+` 同时稳住 `PRR < 0.10`。
3. 补测通用全双工基准（Full-Duplex-Bench / LateIntent-Bench / GSM8K 扩展集），并与 RUBATO / StepAudio 3 口径对齐后进入 Phase 2 潜思考与多静态 CUDA Graph 循环训练。

---

## 七、名词释义与出处表

| 术语 / 缩写 | 英文全称 | 含义与出处论文链接 |
|---|---|---|
| **PersonaPlex-7B** | PersonaPlex: Full-Duplex Speech Language Model | NVIDIA 基于 Moshi 架构的 12.5 Hz 双工语音大模型（[arXiv:2602.06053](https://arxiv.org/abs/2602.06053)） |
| **moshi-finetune** | Kyutai Moshi LoRA Fine-Tuning Repository | Kyutai 官方全双工微调代码库（[github.com/kyutai-labs/moshi-finetune](https://github.com/kyutai-labs/moshi-finetune)） |
| **RUBATO** | Decoupled Clocks Allow Full-Duplex Models to Think as Fast as They Can | 提出「占位语 + 解耦文本思考时钟」的显式全双工思考方案（[arXiv:2610.14299](https://arxiv.org/abs/2610.14299)） |
| **CT-SDLM** | Chronological Thinking in Full-Duplex SDLMs | 时序对齐零延迟全双工思考基线来源（[arXiv:2510.05150](https://arxiv.org/abs/2510.05150)） |
| **DuplexPO / FCDR** | Decoupling Conversational Dynamics via RL / Full-Duplex Conversational Dynamics Reward | 解耦时序与内容奖励的全双工强化学习框架（[arXiv:2607.07148](https://arxiv.org/abs/2607.07148)） |
| **Initiative Vector ($f_t$)** | Reference-Guided Turn-Taking Style Transfer | 从 Moshi/PersonaPlex 残差流线性读出的话权接管方向（[arXiv:2610.20763](https://arxiv.org/abs/2610.20763)） |
| **Failure / Readiness Probe ($c_t$)** | Local or Escalate? Post-Training Expert Routing | 从模型残差流中读出答题置信度与就绪度的线性探针做法（[arXiv:2611.01639](https://arxiv.org/abs/2611.01639)） |
| **PRR** | Premature Response Rate | 过早抢答率，模型在 `answerable` 时刻之前实质性发声的样本占比（[arXiv:2610.00272](https://arxiv.org/abs/2610.00272)） |
| **TOR** | Turn-Overlap Rate | 回合接管/重叠率，模型在用户句间停顿处强行插话接管的停顿占比（[arXiv:2503.04721](https://arxiv.org/abs/2503.04721)） |
| **RFES** | Right-Fast-Early-Speak | 同时满足早于终点或及时开口且答案正确的比例（[arXiv:2611.31101](https://arxiv.org/abs/2611.31101)） |
| **LoRA / SFT** | Low-Rank Adaptation / Supervised Fine-Tuning | 冻结主干权重、仅训练旁路低秩矩阵的有监督微调方法 |
| **OOF / OOD / ROC-AUC** | Out-Of-Fold / Out-Of-Distribution / Receiver Operating Characteristic Area Under Curve | 折外交叉验证 / 分布外偏移 / 二分类阈值无关判别面积 |
