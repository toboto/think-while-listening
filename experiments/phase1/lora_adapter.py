"""PersonaPlex-7B 轻量化 LoRA 微调适配器与掩码损失工具。

设计要点（详见 docs/08-phase1-design-2026-12-02.md §1）：
1. 全部 torch / safetensors 导入均延迟至运行时函数内，使纯 Python 路由、掩码逻辑与配置校验可在无 PyTorch 的本地环境下直接测试；
2. 针对 PersonaPlex dep_q=16 结构，精确排除用户侧声学通道（index 8..15）的 LoRA 注入与交叉熵损失计算，避免浪费容量拟合用户声音；
3. 支持屏蔽系统提示前导区（t < prefix_frames）的 loss，并在保存时支持“仅存 LoRA”或“原位合并回原生 state_dict 键名”导出，直接喂给原版 personaplex 推理脚本。
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Iterable

import numpy as np

_DEP_IDX_RE = re.compile(r"^(?:depformer_in|linears)\.(\d+)(?:\.|$)")
_DEP_GATING_RE = re.compile(r"^depformer\.layers\.\d+\.gating\.(\d+)\.")
_LORA_LINEAR_CLS = None


def should_inject_lora(module_name: str, include_depformer_model_streams: bool = True) -> bool:
    """判断给定子模块名是否应注入 LoRA。

    - 主干 Transformer（`transformer.layers.*`）及文本头 `text_linear` 一律注入；
    - 当 `include_depformer_model_streams=True` 时，仅允许 Depformer 的模型侧前 8 路（索引 `0..7`），
      严格屏蔽索引 `8..15` 的用户音频通道。
    """
    if module_name.startswith("transformer.layers.") or module_name == "text_linear":
        return True
    if not include_depformer_model_streams:
        return False

    m = _DEP_IDX_RE.match(module_name)
    if m:
        return int(m.group(1)) < 8

    mg = _DEP_GATING_RE.match(module_name)
    if mg:
        return int(mg.group(1)) < 8

    return False


def build_sft_loss_weights_np(
    text_target: np.ndarray,
    text_mask: np.ndarray,
    audio_mask: np.ndarray,
    *,
    prefix_frames: int = 0,
    text_padding_weight: float = 0.5,
    text_padding_ids: Iterable[int] = (0, 3),
    first_codebook_weight_multiplier: float = 100.0,
    active_audio_channels: int = 8,
    user_end_frames: Sequence[int] | None = None,
    response_token_weight: float = 1.0,
    post_padding_weight: float | None = None,
    audio_target: np.ndarray | None = None,
    post_silence_audio_weight: float | None = None,
    silence_cb0_token: int = 948,
) -> tuple[np.ndarray, np.ndarray]:
    """构造单样本/批处理的纯 NumPy 权重掩码（供单元测试与跨框架验证）。

    - `text_target`: `[B, 1, T]` 或 `[B, T]`
    - `text_mask`: `[B, 1, T]` 或 `[B, T]` bool
    - `audio_mask`: `[B, K_a, T]` bool（PersonaPlex 中 `K_a = 16`）
    - 若传入 `user_end_frames`：
      - 文本流在 `t >= user_end_frame` 按 `response_token_weight` 与 `post_padding_weight` 做两区段加权；
      - 声学流若同时传入 `post_silence_audio_weight`，在 `t >= user_end_frame` 的空闲纯静音帧
        （文本为空白填充且第 0 语义码本等于 `silence_cb0_token`；未传 `audio_target` 时退化为按文本空白判别）
        将模型声道权重乘以 `post_silence_audio_weight`，消除 13:1 后段静音梯度淹没起声信号，同时完整保留开口发声与静音 CoT 帧的声学监督。
    返回 `(text_weights, audio_weights)`，形状分别匹配 `text_mask`、`audio_mask`。
    """
    tm = np.asarray(text_mask, dtype=bool).copy()
    am = np.asarray(audio_mask, dtype=bool).copy()
    tt = np.asarray(text_target)

    if prefix_frames > 0:
        tm[..., :prefix_frames] = False
        am[..., :prefix_frames] = False

    if active_audio_channels < am.shape[1]:
        am[:, active_audio_channels:, :] = False

    tw = tm.astype(np.float32)
    is_pad = np.zeros_like(tm, dtype=bool)
    for pid in text_padding_ids:
        is_pad |= (tt == pid)
    tw[is_pad] *= float(text_padding_weight)

    if user_end_frames is not None and (response_token_weight != 1.0 or post_padding_weight is not None):
        T = tw.shape[-1]
        for b_idx, uef in enumerate(user_end_frames):
            uf = max(0, int(uef))
            if uf < T:
                valid_post = tm[b_idx, ..., uf:]
                pad_post = is_pad[b_idx, ..., uf:] & valid_post
                resp_post = valid_post & (~is_pad[b_idx, ..., uf:])
                if response_token_weight != 1.0:
                    tw[b_idx, ..., uf:][resp_post] *= float(response_token_weight)
                if post_padding_weight is not None:
                    tw[b_idx, ..., uf:][pad_post] = float(post_padding_weight)

    aw = am.astype(np.float32)
    if aw.shape[1] > 0:
        aw[:, 0, :] *= float(first_codebook_weight_multiplier)

    if user_end_frames is not None and post_silence_audio_weight is not None:
        at = np.asarray(audio_target) if audio_target is not None else None
        T_a = aw.shape[-1]
        act_ch = min(active_audio_channels, aw.shape[1])
        for b_idx, uef in enumerate(user_end_frames):
            uf = max(0, int(uef))
            if uf < T_a and act_ch > 0:
                pad_1d = np.asarray(is_pad[b_idx], dtype=bool).reshape(-1)[uf:T_a]
                if at is not None and at.shape[1] > 0:
                    cb0_sil = np.asarray(at[b_idx, 0, uf:T_a] == int(silence_cb0_token), dtype=bool)
                    idle_sil = pad_1d & cb0_sil
                else:
                    idle_sil = pad_1d
                if idle_sil.any():
                    aw[b_idx, :act_ch, uf:T_a][:, idle_sil] *= float(post_silence_audio_weight)
    return tw, aw


def _get_lora_linear_cls():
    global _LORA_LINEAR_CLS
    if _LORA_LINEAR_CLS is not None:
        return _LORA_LINEAR_CLS

    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LoRALinear(nn.Module):
        """包装原 nn.Linear 的旁路低秩适配层，支持零修改恢复原生 weight 导出。

        注：lora_A / lora_B 固定采用 float32 存储，避免 bfloat16 下 lr=2e-5 的微步更新下溢。
        """

        def __init__(self, base: nn.Linear, rank: int = 64, scaling: float = 2.0):
            super().__init__()
            if rank <= 0:
                raise ValueError(f"rank 必须为正整数，收到 {rank}")
            self.in_features = base.in_features
            self.out_features = base.out_features
            self.rank = int(rank)
            self.scaling = float(scaling)

            self.frozen_linear = base
            for p in self.frozen_linear.parameters():
                p.requires_grad = False

            dev = base.weight.device
            self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=dev, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.frozen_linear(x)
            delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * (self.scaling / self.rank)
            return base_out + delta.to(dtype=base_out.dtype)

        @property
        def weight(self) -> torch.Tensor:
            """兼容直接读取 `.weight` 的上游模块（按需返回可微融合权重）。"""
            scale = self.scaling / self.rank
            delta = (self.lora_B @ self.lora_A) * scale
            return self.frozen_linear.weight + delta.to(dtype=self.frozen_linear.weight.dtype)

        @property
        def bias(self):
            return self.frozen_linear.bias

        @torch.no_grad()
        def merge_weight(self, scaling_override: float | None = None) -> torch.Tensor:
            eff_scaling = self.scaling if scaling_override is None else float(scaling_override)
            scale = eff_scaling / self.rank
            delta = (self.lora_B.float() @ self.lora_A.float()) * scale
            return (self.frozen_linear.weight.float() + delta).to(dtype=self.frozen_linear.weight.dtype)

    _LORA_LINEAR_CLS = LoRALinear
    return _LORA_LINEAR_CLS


def _set_submodule(root, dotted_name: str, new_mod) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def inject_personaplex_lora(
    lm_model,
    rank: int = 64,
    scaling: float = 2.0,
    include_depformer_model_streams: bool = True,
    gradient_checkpointing: bool = True,
    ft_embed: bool = False,
) -> dict[str, int]:
    """原地为 PersonaPlex `LMModel` 注入 LoRALinear，并可选包裹主干 Transformer 梯度检查点。"""
    import torch
    import torch.nn as nn
    from torch.utils.checkpoint import checkpoint

    LoRALinear = _get_lora_linear_cls()

    for p in lm_model.parameters():
        p.requires_grad = False

    targets = [
        (name, mod)
        for name, mod in lm_model.named_modules()
        if isinstance(mod, nn.Linear) and should_inject_lora(name, include_depformer_model_streams)
    ]
    for name, linear in targets:
        _set_submodule(lm_model, name, LoRALinear(linear, rank=rank, scaling=scaling))

    # 上游 ActivationGating.forward 直接读取 linear_in.weight / linear_out.weight；
    # 替换为直接调用模块前向以复用低秩乘法、避免每层物化 [2H, D] 稠密delta张量。
    for mod in lm_model.modules():
        lin_in = getattr(mod, "linear_in", None)
        lin_out = getattr(mod, "linear_out", None)
        act = getattr(mod, "activation", None)
        if (
            act is not None
            and (isinstance(lin_in, LoRALinear) or isinstance(lin_out, LoRALinear))
            and not getattr(mod, "_twl_gating_wrapped", False)
        ):
            def _make_gating_fwd(g_mod):
                def _gating_fwd(x):
                    h = g_mod.linear_in(x)
                    h = h.view(*h.shape[:-1], 2, -1)
                    h = g_mod.activation(h[..., 0, :]) * h[..., 1, :]
                    return g_mod.linear_out(h)

                return _gating_fwd

            mod.forward = _make_gating_fwd(mod)
            mod._twl_gating_wrapped = True

    if ft_embed:
        for name, p in lm_model.named_parameters():
            if "emb" in name:
                p.requires_grad = True

    if gradient_checkpointing and hasattr(lm_model, "transformer"):
        for layer in lm_model.transformer.layers:
            if getattr(layer, "_twl_ckpt_wrapped", False):
                continue
            orig_fwd = layer.forward

            def _make_ckpt_fwd(fn, mod):
                def _ckpt_fwd(*args, **kwargs):
                    if torch.is_grad_enabled() and mod.training:
                        return checkpoint(fn, *args, use_reentrant=False, **kwargs)
                    return fn(*args, **kwargs)

                return _ckpt_fwd

            layer.forward = _make_ckpt_fwd(orig_fwd, layer)
            layer._twl_ckpt_wrapped = True

    total = sum(p.numel() for p in lm_model.parameters())
    trainable = sum(p.numel() for p in lm_model.parameters() if p.requires_grad)
    return {"injected_linears": len(targets), "total_params": total, "trainable_params": trainable}


def forward_train_with_prefix(lm_model, codes, prefix_emb=None):
    """支持在序列前端拼接系统提示 embedding (`[1, P, D]`) 的训练前向，边界 delay token 与 LMGen 逐位一致。"""
    if prefix_emb is None:
        return lm_model.forward_train(codes)

    import torch
    from moshi.models.lm import LMOutput, SILENCE_TOKENS, SINE_TOKENS, _delay_sequence, _undelay_sequence

    B, _, _ = codes.shape
    boundary = lm_model._get_initial_token().expand(B, -1, -1).clone()
    boundary[:, 0, 0] = int(lm_model.text_padding_token_id)
    sil = torch.as_tensor(SILENCE_TOKENS, dtype=boundary.dtype, device=boundary.device).view(1, 8, 1)
    sine = torch.as_tensor(SINE_TOKENS, dtype=boundary.dtype, device=boundary.device).view(1, 8, 1)
    boundary[:, 1:9, :] = sil
    boundary[:, 9:17, :] = sine

    delayed_codes = _delay_sequence(lm_model.delays, codes, boundary)
    delayed_codes = torch.cat([boundary, delayed_codes], dim=2)

    dialog_emb = lm_model.embed_codes(delayed_codes[:, :, :-1])
    P = int(prefix_emb.shape[1])
    pref = prefix_emb.to(device=dialog_emb.device, dtype=dialog_emb.dtype).expand(B, -1, -1)
    transformer_out, text_logits = lm_model.forward_embeddings(torch.cat([pref, dialog_emb], dim=1))
    transformer_out = transformer_out[:, P:, :]
    text_logits = text_logits[:, :, P:, :]

    logits = lm_model.forward_depformer_training(delayed_codes[:, :, 1:], transformer_out)
    logits, logits_mask = _undelay_sequence(
        lm_model.delays[lm_model.audio_offset : lm_model.audio_offset + lm_model.dep_q],
        logits,
        fill_value=float("NaN"),
    )
    logits_mask &= codes[:, lm_model.audio_offset : lm_model.audio_offset + lm_model.dep_q] != lm_model.zero_token_id
    text_logits, text_logits_mask = _undelay_sequence(lm_model.delays[:1], text_logits, fill_value=float("NaN"))
    text_logits_mask &= codes[:, :1] != lm_model.zero_token_id
    return LMOutput(logits, logits_mask, text_logits, text_logits_mask)


def load_lora_state(lm_model, lora_path_or_sd: str | Path | dict) -> int:
    """从 safetensors 文件或字典加载 LoRA 参数并原地拷贝进已注入 LoRA 的模型。"""
    import torch

    if isinstance(lora_path_or_sd, dict):
        sd = lora_path_or_sd
    else:
        import safetensors.torch

        sd = safetensors.torch.load_file(str(lora_path_or_sd))

    model_params = dict(lm_model.named_parameters())
    unknown = [k for k in sd if k not in model_params]
    if unknown:
        raise KeyError(f"LoRA 权重包含未知键: {unknown[:5]}")
    with torch.no_grad():
        for k, v in sd.items():
            p = model_params[k]
            p.copy_(v.to(device=p.device, dtype=p.dtype))
    return len(sd)


def extract_lora_state_cpu(lm_model) -> dict:
    """提取模型当前全量 LoRA 参数至 CPU（~270 MB，用于 RL 中零显存切换参考策略）。"""
    return {k: v.detach().cpu().clone() for k, v in lm_model.state_dict().items() if "lora_" in k}


def compute_masked_sft_loss(
    lm_model,
    codes,
    *,
    prefix_frames: int | Sequence[int] = 0,
    prefix_emb=None,
    first_codebook_weight_multiplier: float = 100.0,
    text_padding_weight: float = 0.5,
    active_audio_channels: int = 8,
    user_end_frames: Sequence[int] | None = None,
    response_token_weight: float = 1.0,
    post_padding_weight: float | None = None,
    post_silence_audio_weight: float | None = None,
    silence_cb0_token: int = 948,
):
    """在 PersonaPlex `LMModel` 上计算支持系统提示前缀、前缀遮罩、用户声道屏蔽与两区段防静默加权的损失。

    关键数值安全细节：`_undelay_sequence` 会在尾部无效位置填入 `float('NaN')`，
    本函数在送入交叉熵前先按 `weight > 0` 精确切片，彻底阻断 NaN 污染前向与梯度。
    """
    import torch
    import torch.nn.functional as F

    out = forward_train_with_prefix(lm_model, codes, prefix_emb=prefix_emb)
    text_target = codes[:, : lm_model.audio_offset]
    audio_target = codes[:, lm_model.audio_offset : lm_model.audio_offset + lm_model.dep_q]

    t_mask = out.text_mask.clone()
    a_mask = out.mask.clone()
    if isinstance(prefix_frames, (int, np.integer)):
        pf = int(prefix_frames)
        if pf > 0:
            t_mask[..., :pf] = False
            a_mask[..., :pf] = False
    else:
        for b_idx, pf in enumerate(prefix_frames):
            pf_i = int(pf)
            if pf_i > 0:
                t_mask[b_idx, ..., :pf_i] = False
                a_mask[b_idx, ..., :pf_i] = False
    if active_audio_channels < a_mask.shape[1]:
        a_mask[:, active_audio_channels:, :] = False

    # 文本 loss（仅在有效位置切片计算，避开 _undelay_sequence 尾部的 NaN）
    t_safe = torch.where(t_mask, text_target, torch.zeros_like(text_target))
    t_w = t_mask.float()
    is_pad = (t_safe == lm_model.text_padding_token_id) | (t_safe == lm_model.end_of_text_padding_id)
    t_w[is_pad] *= float(text_padding_weight)

    if user_end_frames is not None and (response_token_weight != 1.0 or post_padding_weight is not None):
        T = t_w.shape[-1]
        for b_idx, uef in enumerate(user_end_frames):
            uf = max(0, int(uef))
            if uf < T:
                valid_post = t_mask[b_idx, :, uf:]
                pad_post = is_pad[b_idx, :, uf:] & valid_post
                resp_post = valid_post & (~is_pad[b_idx, :, uf:])
                if response_token_weight != 1.0:
                    t_w[b_idx, :, uf:][resp_post] *= float(response_token_weight)
                if post_padding_weight is not None:
                    t_w[b_idx, :, uf:][pad_post] = float(post_padding_weight)

    t_w_flat = t_w.reshape(-1)
    t_valid = t_w_flat > 0
    if t_valid.any():
        t_logits_flat = out.text_logits.reshape(-1, out.text_logits.size(-1))[t_valid].float()
        t_tgt_flat = t_safe.reshape(-1)[t_valid]
        t_ce = F.cross_entropy(t_logits_flat, t_tgt_flat, reduction="none") * t_w_flat[t_valid]
        text_loss = t_ce.sum() / t_w_flat[t_valid].sum().clamp(min=1.0)
    else:
        text_loss = out.text_logits.new_zeros((), dtype=torch.float32)

    # 声学 loss（仅模型左声道 0..active_audio_channels-1，且仅在有效位置切片计算）
    a_safe = torch.where(a_mask, audio_target, torch.zeros_like(audio_target))
    a_w = a_mask.float()
    if a_w.shape[1] > 0:
        a_w[:, 0, :] *= float(first_codebook_weight_multiplier)
    if user_end_frames is not None and post_silence_audio_weight is not None:
        T_a = a_w.shape[-1]
        act_ch = min(active_audio_channels, a_w.shape[1])
        for b_idx, uef in enumerate(user_end_frames):
            uf = max(0, int(uef))
            if uf < T_a and act_ch > 0:
                pad_1d = is_pad[b_idx, 0, uf:T_a]
                cb0_sil = a_safe[b_idx, 0, uf:T_a] == int(silence_cb0_token)
                idle_sil = pad_1d & cb0_sil
                if idle_sil.any():
                    scale_vec = torch.where(
                        idle_sil,
                        a_w.new_full(idle_sil.shape, float(post_silence_audio_weight)),
                        a_w.new_ones(idle_sil.shape),
                    )
                    a_w[b_idx, :act_ch, uf:T_a] = a_w[b_idx, :act_ch, uf:T_a] * scale_vec.unsqueeze(0)
    a_w_flat = a_w.reshape(-1)
    a_valid = a_w_flat > 0
    if a_valid.any():
        a_logits_flat = out.logits.reshape(-1, out.logits.size(-1))[a_valid].float()
        a_tgt_flat = a_safe.reshape(-1)[a_valid]
        a_ce = F.cross_entropy(a_logits_flat, a_tgt_flat, reduction="none") * a_w_flat[a_valid]
        audio_loss = a_ce.sum() / a_w_flat[a_valid].sum().clamp(min=1.0)
    else:
        audio_loss = out.logits.new_zeros((), dtype=torch.float32)

    return text_loss + audio_loss, text_loss.detach(), audio_loss.detach()


def save_lora_only(lm_model, out_path: str | Path) -> Path:
    """仅保存可训练 LoRA 权重（~百 MB 级），供续训或离线合并。"""
    import safetensors.torch

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in lm_model.state_dict().items() if "lora_" in k}
    safetensors.torch.save_file(sd, str(p))
    return p


def export_merged_safetensors(
    lm_model,
    out_path: str | Path,
    *,
    scaling_override: float | None = None,
) -> Path:
    """将 LoRALinear 合并回原生 PersonaPlex nn.Linear 权重名并保存，支持按需覆盖融合缩放因子做零训练校准。"""
    import safetensors.torch

    LoRALinear = _get_lora_linear_cls()
    merged: dict[str, object] = {}

    lora_parents = {
        name: mod for name, mod in lm_model.named_modules() if isinstance(mod, LoRALinear)
    }
    raw_sd = lm_model.state_dict()

    for key, tensor in raw_sd.items():
        if key.endswith(".lora_A") or key.endswith(".lora_B"):
            continue
        if ".frozen_linear." in key:
            parent_name, attr = key.split(".frozen_linear.", 1)
            mod = lora_parents[parent_name]
            if attr == "weight":
                merged[f"{parent_name}.weight"] = (
                    mod.merge_weight(scaling_override=scaling_override).detach().cpu().contiguous()
                )
            else:
                merged[f"{parent_name}.{attr}"] = tensor.detach().cpu().contiguous()
        else:
            merged[key] = tensor.detach().cpu().contiguous()

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(merged, str(p))
    return p
