r"""metrics.py — train/eval 共用的评估指标（单一实现，避免两处漂移）。

为什么单独一个模块
------------------
原来 train_trader.py 和 eval_trader.py 各写一份 AUC，且并列（ties）处理方式不同：
eval 的版本用了 np.unique 分桶后重新赋秩（正确），train 的版本用 argsort 后
`ranks = arange(1, n+1)` 直接赋秩（**错误**：同分样本会被赋不同秩，AUC 因此
依赖于排序的偶然性，同一批预测换一次输入顺序就会变）。

这类"两份实现、结论不一致"的问题在报告里最难解释：你无法判断指标差异是模型
变了还是度量口径变了。所以合并成一份，训练挑 checkpoint 和最终评估都用它。

AUC 的定义（Mann–Whitney U）
---------------------------
AUC = (正例的秩和 - n1(n1+1)/2) / (n1*n0)，其中秩用**平均秩**处理并列。
等价于随机取一个正例和一个负例，正例分数更高的概率（并列算 0.5）。
"""
from __future__ import annotations

import numpy as np


def auc(score, label):
    """秩 AUC，正确处理并列；任一标签缺失或只剩一类时返回 None。

    score: (N,) 预测分数（NaN/Inf 行自动剔除）
    label: (N,) 0/1 标签
    """
    s = np.asarray(score, dtype=np.float64)
    y = np.asarray(label, dtype=np.float64)
    if s.shape != y.shape:
        raise ValueError(f"score/label 形状不一致: {s.shape} vs {y.shape}")
    m = np.isfinite(s) & np.isfinite(y)
    s, y = s[m], y[m]
    if s.size == 0:
        return None
    y = (y > 0.5).astype(np.int64)
    n1 = int(y.sum())
    n0 = int(s.size - n1)
    if n1 == 0 or n0 == 0:
        return None

    # 平均秩：先排序，再把每组同值的秩取平均。
    order = np.argsort(s, kind="mergesort")  # 稳定排序，结果与输入顺序无关
    s_sorted = s[order]
    y_sorted = y[order]

    # 用差分找出每组同值的起止，赋平均秩
    n = s.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        # 位置 i..j 同值，秩为 1-based 的 (i+1 + j+1)/2
        ranks[i:j + 1] = (i + 1 + j + 1) / 2.0
        i = j + 1

    sum_ranks_pos = float(ranks[y_sorted == 1].sum())
    u = sum_ranks_pos - n1 * (n1 + 1) / 2.0
    return float(u / (n1 * n0))


def brier(prob, label):
    """Brier 分数（越小越好）。prob 视为"盈利概率"。"""
    p = np.asarray(prob, dtype=np.float64)
    y = np.asarray(label, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(y)
    if m.sum() == 0:
        return None
    y = (y[m] > 0.5).astype(np.float64)
    return float(np.mean((p[m] - y) ** 2))


def ece(prob, label, bins=10):
    """Expected Calibration Error（等宽分桶的 |acc-conf| 加权和）。

    返回 (ece, per_bin)。per_bin 供报告追溯是哪一档没校准。
    """
    p = np.asarray(prob, dtype=np.float64)
    y = np.asarray(label, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(y)
    p, y = p[m], (y[m] > 0.5).astype(np.float64)
    if p.size == 0:
        return None, []
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    rows = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        sel = (p >= lo) & ((p < hi) if i < bins - 1 else (p <= hi))
        if sel.sum() == 0:
            continue
        conf = float(p[sel].mean())
        acc = float(y[sel].mean())
        frac = float(sel.mean())
        total += frac * abs(acc - conf)
        rows.append({"range": [round(lo, 2), round(hi, 2)], "n": int(sel.sum()),
                     "conf": round(conf, 4), "acc": round(acc, 4)})
    return float(total), rows


def topk_stats(score, ret, k):
    """按 score 降序取前 k 比例，返回该子集的胜率与收益（notional 加权口径由调用方给 ret）。

    ret 是**未裁剪**的真实收益（可以是负数），胜率 = ret > 0 的比例。
    """
    s = np.asarray(score, dtype=np.float64)
    r = np.asarray(ret, dtype=np.float64)
    m = np.isfinite(s) & np.isfinite(r)
    s, r = s[m], r[m]
    if s.size == 0 or k <= 0:
        return {"k": k, "n": 0}
    n = max(1, int(round(s.size * k)))
    idx = np.argsort(-s, kind="mergesort")[:n]
    sel = r[idx]
    return {
        "k": k,
        "n": int(n),
        "win_rate": round(float((sel > 0).mean()), 4),
        "mean_ret": round(float(sel.mean()), 6),
        "sum_ret": round(float(sel.sum()), 4),
    }
