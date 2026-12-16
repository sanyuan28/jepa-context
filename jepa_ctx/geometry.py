"""SADL 供需几何 → Agent 上下文坍缩诊断。

理论映射
--------
JEPA                         Agent 上下文
---------------------------------------------------------------
编码器输出 H                 原始上下文项集合的嵌入
投影器输出 Z（带 BN）        打包后送入模型的上下文（摘要/选择会抹掉共享成分）
需求 q = √(q_reg · q_exc)    任务目标要求的「信息方向数」
供给 k = min(k_exc, k_tr)    上下文实际能供给、且能传下去的「信息方向数」
k < q                        上下文相对任务坍缩 → 触发干预
有效秩 erank                 上下文/需求的独立方向数
SIGReg 各向同性高斯正则       嵌入分布接近各向同性高斯的程度
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, asdict
from typing import List, Optional, Sequence

from .embed import embed, split_aspects, hybrid_similarity
from .linalg import (
    cosine, dot, effective_rank, effective_rank_from_eigvals, eigenvalues_of_vectors,
    norm, overlap_from_vecs, normalize,
)


@dataclass
class Geometry:
    dim: int
    n_items: int
    n_aspects: int
    # demand
    q_exc: float
    q_reg: float
    q: float
    # supply
    k_exc: float
    k_tr: float
    k: float
    # decision
    sigma: float            # k - q，负 = 坍缩
    collapsed: bool
    erank_H: float
    erank_Z: float
    iso_score: float        # SIGReg 各向同性高斯度，1 = 理想
    redundancy: float       # 近重复对占比
    near_dup_pairs: int
    mean_coverage: float    # 目标需求面被上下文覆盖的程度

    def as_dict(self) -> dict:
        return asdict(self)


def _gaussianity(vectors: Sequence[Sequence[float]], d: int, seed: int = 7) -> float:
    """SIGReg 诊断版：随机 1D 投影上的峰度 + 协方差各向同性。

    返回 [0,1]，1 = 完美各向同性高斯分布（反坍缩的目标分布）。
    """
    if len(vectors) < 3:
        return 0.0
    if len(vectors) > 400:
        step = len(vectors) / 400.0
        vectors = [vectors[int(k * step)] for k in range(400)]
    mean = [sum(v[i] for v in vectors) / len(vectors) for i in range(d)]
    centered = [[v[i] - mean[i] for i in range(d)] for v in vectors]

    rng = random.Random(seed)
    kurt_devs = []
    for _ in range(16):
        proj = [rng.gauss(0.0, 1.0) for _ in range(d)]
        proj = normalize(proj)
        vals = [dot(proj, v) for v in centered]
        m2 = sum(x * x for x in vals) / len(vals)
        if m2 < 1e-12:
            continue
        m4 = sum(x ** 4 for x in vals) / len(vals)
        kurt = m4 / (m2 * m2)
        kurt_devs.append(abs(kurt - 3.0))
    gauss = math.exp(-(sum(kurt_devs) / max(1, len(kurt_devs))) / 2.0) if kurt_devs else 0.0

    vals, _ = eigenvalues_of_vectors(centered, d)
    pos = [v for v in vals if v > 1e-12]
    if len(pos) >= 2:
        av = sum(pos) / len(pos)
        cv = math.sqrt(sum((v - av) ** 2 for v in pos) / len(pos)) / (av + 1e-12)
        isotropic = math.exp(-cv)
    else:
        isotropic = 0.0
    return max(0.0, min(1.0, 0.5 * gauss + 0.5 * isotropic))


def _near_dup_stats(H: Sequence[Sequence[float]], d: int, threshold: float) -> tuple[int, int, float]:
    """近重复对统计：小集合精确 O(n²)，大集合先按向量去重分组 + LSH 候选对。

    长任务里常见「同一段素材被重复检索很多次」：先按量化向量分组，
    同组内对数为 C(c,2)（余弦=1 必为近重复），跨组再精确/近似验证，
    避免 2000 项时 200 万次余弦。
    """
    n = len(H)
    if n < 2:
        return 0, 0, 0.0
    total_pairs = n * (n - 1) // 2
    if n <= 180:
        near = 0
        for i in range(n):
            hi = H[i]
            for j in range(i + 1, n):
                if cosine(hi, H[j]) >= threshold:
                    near += 1
        return near, total_pairs, near / total_pairs

    # 按量化向量分组
    groups: dict[tuple, list] = {}
    for v in H:
        key = tuple(round(x, 4) for x in v)
        if key in groups:
            groups[key][1] += 1
        else:
            groups[key] = [v, 1]
    reps = list(groups.values())
    u = len(reps)
    near = sum(c * (c - 1) // 2 for _, c in reps)
    rep_norms = [norm(v) for v, _ in reps]

    def _cos(a: int, b: int) -> float:
        na, nb = rep_norms[a], rep_norms[b]
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return dot(reps[a][0], reps[b][0]) / (na * nb)

    if u <= 400:
        for i in range(u):
            ci = reps[i][1]
            for j in range(i + 1, u):
                if _cos(i, j) >= threshold:
                    near += ci * reps[j][1]
        return near, total_pairs, near / total_pairs

    # 大集合：确定性均匀抽样 400 个代表估计跨组近重复比例
    sample_size = 400
    step = u / sample_size
    sample = [int(k * step) for k in range(sample_size)]
    sampled_pairs = 0
    sampled_near = 0
    for a in range(len(sample)):
        ia = sample[a]
        for b in range(a + 1, len(sample)):
            ib = sample[b]
            w = reps[ia][1] * reps[ib][1]
            sampled_pairs += w
            if _cos(ia, ib) >= threshold:
                sampled_near += w
    same_group = sum(c * (c - 1) // 2 for _, c in reps)
    cross_total = total_pairs - same_group
    near = same_group
    if sampled_pairs:
        near += int(round(cross_total * sampled_near / sampled_pairs))
    near = min(near, total_pairs)
    return near, total_pairs, near / total_pairs


def diagnose(
    item_texts: Sequence[str],
    goal: str,
    d: int = 64,
    packed_texts: Optional[Sequence[str]] = None,
    dup_threshold: float = 0.92,
    eps: float = 1e-6,
    aspects: Optional[Sequence[str]] = None,
    embed_fn=None,
) -> Geometry:
    """计算当前上下文相对任务的供需几何。

    item_texts      : 全部候选上下文项
    goal            : 当前 Agent 任务目标
    packed_texts    : 已送入模型的上下文（默认等于全部项）
    aspects         : 可选，显式需求面列表；不传则按标点切分 goal
    embed_fn        : 可选嵌入函数 fn(text, d) -> vec；不传用默认特征哈希
    """
    emb = embed_fn or embed
    H = [emb(t, d) for t in item_texts]
    Z = [emb(t, d) for t in packed_texts] if packed_texts is not None else H
    aspects = list(aspects) if aspects else split_aspects(goal)
    G = [emb(a, d) for a in aspects]

    n = len(H)
    # H / Z 各只做一次特征分解，供有效秩、子空间重叠复用
    if H:
        vals_H, vecs_H = eigenvalues_of_vectors(H, d)
    else:
        vals_H, vecs_H = [], []
    erank_H = effective_rank_from_eigvals(vals_H)
    if packed_texts is None:
        vals_Z, vecs_Z = vals_H, vecs_H
    elif Z:
        vals_Z, vecs_Z = eigenvalues_of_vectors(Z, d)
    else:
        vals_Z, vecs_Z = [], []
    erank_Z = effective_rank_from_eigvals(vals_Z)

    # ---- Demand：q = √(q_reg · q_exc) ----
    # q_exc = 目标需求面的有效秩：任务要求多少个独立信息方向
    # q_reg = 需求正则项：需求方向数按「覆盖不足」放大（覆盖越差，需求越强）
    q_exc = max(1.0, effective_rank(G, d))
    coverages = [
        max((hybrid_similarity(cosine(g, h), a, t) for h, t in zip(H, item_texts)), default=0.0)
        for g, a in zip(G, aspects)
    ]
    cov = sum(max(0.0, min(1.0, c)) for c in coverages) / len(coverages)
    q_reg = q_exc * (1.0 + 0.5 * (1.0 - cov)) + eps
    q = math.sqrt(q_reg * q_exc)

    # ---- Supply：原始供给 k_exc，能被打包输出传输的 k_tr ----
    k_exc = erank_H
    k_sel = max(1, min(d, int(round(q_exc))))
    overlap = overlap_from_vecs(vecs_H[:k_sel], vecs_Z[:k_sel]) if H and Z else 0.0
    k_tr = erank_H * overlap
    k = min(k_exc, k_tr)

    sigma = k - q

    # ---- 近重复率（大集合走分组 + LSH 近似）----
    near, pairs, redundancy = _near_dup_stats(H, d, dup_threshold)

    return Geometry(
        dim=d,
        n_items=n,
        n_aspects=len(aspects),
        q_exc=q_exc,
        q_reg=q_reg,
        q=q,
        k_exc=k_exc,
        k_tr=k_tr,
        k=k,
        sigma=sigma,
        collapsed=sigma < 0,
        erank_H=erank_H,
        erank_Z=erank_Z,
        iso_score=_gaussianity(Z, d),
        redundancy=redundancy,
        near_dup_pairs=near,
        mean_coverage=cov,
    )


def item_novelty(texts: Sequence[str], d: int = 64) -> List[float]:
    """每个上下文项相对其他项的「新意」= 1 - 与最近邻的余弦相似度。越低越冗余。"""
    H = [embed(t, d) for t in texts]
    out = []
    for i, h in enumerate(H):
        sim = max((cosine(h, H[j]) for j in range(len(H)) if j != i), default=0.0)
        out.append(1.0 - max(0.0, sim))
    return out
