"""两因子开口门离线拟合与评测（纯 NumPy，无需 GPU / sklearn）。

对应公式（`docs/06-route-final-2026-11-25.md` §2）：
    speak_t = σ(a · c_t + b · f_t − θ)
    c_t = w_c^T h_t^(ℓc) + β_c    （置信度因子：L2 正则逻辑回归读出「本轮答案正确」对数几率，参照 2611.01639）
    f_t = w_f^T h_t^(ℓf)          （话权因子：残差流 initiative 方向投影，参照 2610.20763）
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """精确梯形/秩和 ROC-AUC（含并列分处理）；全正或全负返回 None。"""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s)
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    auc = (ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def fit_initiative_vector(pre_onset_states: np.ndarray, stay_silent_states: np.ndarray) -> np.ndarray:
    """按 2610.20763 提取话权方向 w_f：
    pre_onset_states [N1, D]（沉默中、但未来 800ms 内模型开口的帧）与
    stay_silent_states [N0, D]（保持沉默的帧）的均值差单位向量。"""
    if len(pre_onset_states) == 0 or len(stay_silent_states) == 0:
        raise ValueError("pre_onset_states 与 stay_silent_states 均不能为空")
    diff = pre_onset_states.astype(np.float64).mean(axis=0) - stay_silent_states.astype(np.float64).mean(axis=0)
    norm = float(np.linalg.norm(diff))
    if norm < 1e-12:
        raise ValueError("两类隐状态均值完全重合，无法提取方向")
    return (diff / norm).astype(np.float32)


@dataclass
class LinearProbe:
    w: np.ndarray      # [D] float32
    bias: float

    def logit(self, h: np.ndarray) -> np.ndarray:
        return h.astype(np.float32) @ self.w + self.bias

    def prob(self, h: np.ndarray) -> np.ndarray:
        return sigmoid(self.logit(h))


def fit_failure_probe(
    states: np.ndarray,
    correct: np.ndarray,
    l2: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> LinearProbe:
    """在隐状态 [N, D] 上用阻尼牛顿法（IRLS）拟合 L2 正则逻辑回归，预测 P(correct=1)。

    返回的对数几率 `c_t = w_c^T h_t + β_c` 直接作为置信度因子（值越大越确信能答对）。
    当样本数 N < 特征维 D 时利用对偶核技巧求解，复杂度 O(N^2 D + N^3)，可在 4096 维隐状态上毫秒级收敛。
    """
    X = np.asarray(states, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("states 应为 [N, D] 且与 correct 长度一致")
    n, d = X.shape
    lam = max(float(l2), 1e-6)

    # 增广一列常数缩放因子用于拟合偏置（偏置施加极小正则以保证数值可逆）
    bias_scale = 10.0
    Xa = np.concatenate([X, np.full((n, 1), bias_scale)], axis=1)  # [N, D+1]
    reg_diag = np.ones(d + 1, dtype=np.float64) * lam
    reg_diag[-1] = 1e-6

    theta = np.zeros(d + 1, dtype=np.float64)
    use_dual = n < d + 1
    if use_dual:
        inv_reg = 1.0 / reg_diag  # [D+1]
        K = (Xa * inv_reg) @ Xa.T  # [N, N]

    for _ in range(max_iter):
        z = Xa @ theta
        p = sigmoid(z)
        r = p * (1.0 - p) + 1e-8  # [N]
        grad = Xa.T @ (p - y) + reg_diag * theta  # [D+1]
        if use_dual:
            # Woodbury: (Diag(reg) + Xa^T Diag(r) Xa)^{-1} grad
            u = inv_reg * grad
            M = np.eye(n) + (r[:, None] * K)
            step = u - (inv_reg[:, None] * Xa.T) @ np.linalg.solve(M, r * (Xa @ u))
        else:
            H = (Xa.T * r) @ Xa + np.diag(reg_diag)
            step = np.linalg.solve(H, grad)
        theta -= step
        if float(np.max(np.abs(step))) < tol:
            break

    w = theta[:-1].astype(np.float32)
    bias = float(theta[-1] * bias_scale)
    return LinearProbe(w=w, bias=bias)


@dataclass
class EpisodeTrace:
    """单条对话样本在帧粒度（默认 frame_sec=0.08s）上的轨迹，用于离线扫描开口门。"""
    id: str
    c: np.ndarray                # [T] 每帧置信度对数几率
    f: np.ndarray                # [T] 每帧话权投影（已减均值或原始内积）
    user_start_s: float
    user_end_s: float
    answerable_s: float
    pauses_s: list[tuple[float, float]]
    # 若在帧 t 触发开口，对应的答案是否正确（可传全序列布尔数组，或简化为「t >= answerable 帧即采用模型最终正误」）
    correct_if_speak_at: np.ndarray  # [T] bool
    frame_sec: float = 0.08


def evaluate_gate(
    episodes: list[EpisodeTrace],
    a: float,
    b: float,
    theta: float,
) -> dict:
    """固定 (a, b, θ)，在每条轨迹上取 user_start 之后首次满足 a·c_t + b·f_t >= θ 的帧作为开口帧。"""
    responded = 0
    latencies: list[float] = []
    premature = 0
    takeovers = 0
    total_pauses = 0
    correct_cnt = 0

    for ep in episodes:
        t0 = max(0, int(np.ceil(ep.user_start_s / ep.frame_sec)))
        score = a * ep.c + b * ep.f - theta
        idx = np.flatnonzero(score[t0:] >= 0.0)
        total_pauses += len(ep.pauses_s)
        if len(idx) == 0:
            continue
        t_star = int(t0 + idx[0])
        onset_s = t_star * ep.frame_sec
        responded += 1
        latencies.append(onset_s - ep.user_end_s)
        if onset_s < ep.answerable_s - 1e-6:
            premature += 1
        for p0, p1 in ep.pauses_s:
            if p0 <= onset_s < p1:
                takeovers += 1
        if bool(ep.correct_if_speak_at[t_star]):
            correct_cnt += 1

    n = len(episodes)
    return {
        "a": round(float(a), 4),
        "b": round(float(b), 4),
        "theta": round(float(theta), 4),
        "n": n,
        "response_rate": responded / n if n else 0.0,
        "accuracy": correct_cnt / n if n else 0.0,
        "latency_mean": float(np.mean(latencies)) if latencies else None,
        "latency_median": float(np.median(latencies)) if latencies else None,
        "PRR": premature / responded if responded else 0.0,
        "TOR": takeovers / total_pauses if total_pauses else 0.0,
    }


def pareto_frontier(points: list[dict], min_response_rate: float = 0.9) -> list[dict]:
    """筛出满足最低响应率、且在 (latency_mean ↓, accuracy ↑, PRR ↓, TOR ↓) 四目标上非支配的门配置。"""
    valid = [p for p in points if p["response_rate"] >= min_response_rate and p["latency_mean"] is not None]
    front: list[dict] = []
    for p in valid:
        dominated = False
        for q in valid:
            if q is p:
                continue
            no_worse = (
                q["latency_mean"] <= p["latency_mean"] + 1e-9
                and q["accuracy"] >= p["accuracy"] - 1e-9
                and q["PRR"] <= p["PRR"] + 1e-9
                and q["TOR"] <= p["TOR"] + 1e-9
            )
            strictly_better = (
                q["latency_mean"] < p["latency_mean"] - 1e-9
                or q["accuracy"] > p["accuracy"] + 1e-9
                or q["PRR"] < p["PRR"] - 1e-9
                or q["TOR"] < p["TOR"] - 1e-9
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(p)
    front.sort(key=lambda r: (r["latency_mean"], -r["accuracy"], r["PRR"], r["TOR"]))
    return front


def sweep_two_factor_gate(
    episodes: list[EpisodeTrace],
    a_grid: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0),
    b_grid: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0),
    n_theta: int = 25,
    min_response_rate: float = 0.9,
) -> dict[str, list[dict]]:
    """对比三组门族的 Pareto 前沿：`joint` (a>0, b>0)、`only_c` (b=0)、`only_f` (a=0)。"""
    buckets: dict[str, list[dict]] = {"joint": [], "only_c": [], "only_f": []}
    for a in a_grid:
        for b in b_grid:
            if a == 0.0 and b == 0.0:
                continue
            all_scores = np.concatenate([a * ep.c + b * ep.f for ep in episodes])
            thetas = np.quantile(all_scores, np.linspace(0.05, 0.95, n_theta))
            family = "only_f" if a == 0.0 else ("only_c" if b == 0.0 else "joint")
            for th in np.unique(np.round(thetas, 4)):
                buckets[family].append(evaluate_gate(episodes, a, b, float(th)))
    return {k: pareto_frontier(v, min_response_rate=min_response_rate) for k, v in buckets.items()}
