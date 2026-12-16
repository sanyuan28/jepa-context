"""纯 Python 线性代数：特征分解、有效秩、子空间重叠。

不依赖 numpy —— 让整个工具能直接塞进任何 Agent 运行时。
"""

from __future__ import annotations

import math
import operator
from typing import Iterable, List, Sequence

_MUL = operator.mul


# --------------------------------------------------------------------------- #
# 向量基础
# --------------------------------------------------------------------------- #
def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(map(_MUL, a, b))


def norm(a: Sequence[float]) -> float:
    return math.sqrt(dot(a, a))


def normalize(a: Sequence[float]) -> List[float]:
    n = norm(a)
    if n < 1e-12:
        return [0.0] * len(a)
    return [x / n for x in a]


def zeros(d: int) -> List[float]:
    return [0.0] * d


def add_scaled(target: List[float], src: Sequence[float], scale: float) -> None:
    for i in range(len(target)):
        target[i] += scale * src[i]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na, nb = norm(a), norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return dot(a, b) / (na * nb)


# --------------------------------------------------------------------------- #
# Jacobi 对称矩阵特征分解（返回降序特征值 + 对应特征向量列）
# --------------------------------------------------------------------------- #
def eigen_symmetric(
    A: Sequence[Sequence[float]], tol: float = 1e-11, max_sweeps: int = 100
) -> tuple[List[float], List[List[float]]]:
    """求实对称矩阵特征值/特征向量。矩阵规模 = 嵌入维度 d（通常 <= 128）。

    采用循环 Jacobi（cyclic Jacobi）：每一轮扫描所有 (p,q) 对做平面旋转，
    直到全体非对角元素平方和低于 tol。返回 (eigvals 降序, V)，
    V[k] 是第 k 个特征向量，满足 A v_k = eigvals[k] * v_k。
    """
    n = len(A)
    M = [list(row) for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    def off_norm() -> float:
        return math.sqrt(sum(M[i][j] ** 2 for i in range(n) for j in range(i + 1, n)))

    for _ in range(max_sweeps):
        if off_norm() <= tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = M[p][q]
                if abs(apq) <= 1e-300:
                    continue
                tau = (M[q][q] - M[p][p]) / (2.0 * apq)
                if tau >= 0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c

                app, aqq = M[p][p], M[q][q]
                M[p][p] = app - t * apq
                M[q][q] = aqq + t * apq
                M[p][q] = M[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp, akq = M[k][p], M[k][q]
                    M[k][p] = M[p][k] = c * akp - s * akq
                    M[k][q] = M[q][k] = s * akp + c * akq
                for k in range(n):
                    vkp, vkq = V[k][p], V[k][q]
                    V[k][p] = c * vkp - s * vkq
                    V[k][q] = s * vkp + c * vkq

    pairs = sorted(
        ((M[i][i], [V[r][i] for r in range(n)]) for i in range(n)),
        key=lambda x: x[0],
        reverse=True,
    )
    vals = [max(0.0, v) for v, _ in pairs]
    vecs = [vec for _, vec in pairs]
    return vals, vecs


# --------------------------------------------------------------------------- #
# 有效秩 / 谱指标
# --------------------------------------------------------------------------- #
def covariance_matrix(vectors: Iterable[Sequence[float]], d: int) -> List[List[float]]:
    """二阶矩矩阵 M = Σ x xᵀ / n（不中心化，与有效秩的标准定义一致）。

    按列做点积：64×64/2 次长度为 n 的 C 级 map-sum，比 Python 双重循环快约 1.6×。
    """
    vecs = list(vectors)
    n = len(vecs)
    if n == 0:
        return [[0.0] * d for _ in range(d)]
    cols = [[v[i] for v in vecs] for i in range(d)]
    M = [[0.0] * d for _ in range(d)]
    for i in range(d):
        ci = cols[i]
        Mi = M[i]
        for j in range(i, d):
            s = sum(map(_MUL, ci, cols[j])) / n
            Mi[j] = s
            M[j][i] = s
    return M


def eigenvalues_of_vectors(vectors: Sequence[Sequence[float]], d: int):
    """返回 (特征值降序, 特征向量)。

    当 n <= d 时走 Gram 快速路径：X Xᵀ 的 n×n 分解与 XᵀX 的 d×d 分解
    非零特征值相同（有效秩只用归一化谱，尺度不变），主方向由 Xᵀu 恢复。
    小集合（pack 预算内通常 5~30 条）比 d×d Jacobi 快一个量级。
    """
    n = len(vectors)
    if n == 0:
        return zeros(d), [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    if n <= d:
        gram = [[dot(vectors[i], vectors[j]) for j in range(n)] for i in range(n)]
        vals, uvecs = eigen_symmetric(gram)
        right: List[List[float]] = []
        for i in range(n):
            lam = vals[i]
            if lam <= 1e-12:
                right.append([0.0] * d)
                continue
            u = uvecs[i]
            v = [sum(u[k] * vectors[k][j] for k in range(n)) for j in range(d)]
            nv = norm(v)
            right.append([x / nv for x in v] if nv > 1e-12 else [0.0] * d)
        return vals, right
    return eigen_symmetric(covariance_matrix(vectors, d))


def effective_rank_from_eigvals(eigvals: Sequence[float]) -> float:
    """erank = exp(H(p))，p 为归一化谱。1 = 完全坍缩，d = 满秩。"""
    total = sum(eigvals)
    if total <= 1e-15:
        return 0.0
    h = 0.0
    for lam in eigvals:
        if lam <= 1e-15:
            continue
        p = lam / total
        h -= p * math.log(p)
    return math.exp(h)


def effective_rank(vectors: Sequence[Sequence[float]], d: int) -> float:
    vals, _ = eigenvalues_of_vectors(vectors, d)
    return effective_rank_from_eigvals(vals)


def top_eigenvectors(
    vectors: Sequence[Sequence[float]], d: int, k: int
) -> List[List[float]]:
    vals, vecs = eigenvalues_of_vectors(vectors, d)
    return vecs[: min(k, len(vecs))]


def subspace_overlap(
    vectors_a: Sequence[Sequence[float]],
    vectors_b: Sequence[Sequence[float]],
    d: int,
    k: int,
) -> float:
    """A 的前 k 个主方向被 B 的前 k 个主方向覆盖的比例 ∈ [0,1]。

    用于 SADL 的「传输」k_tr：原始上下文 H 的差异有多少能传到打包输出 Z。
    """
    ua = top_eigenvectors(vectors_a, d, k)
    ub = top_eigenvectors(vectors_b, d, k)
    return overlap_from_vecs(ua, ub)


def overlap_from_vecs(ua: Sequence[Sequence[float]], ub: Sequence[Sequence[float]]) -> float:
    """用已算好的主方向向量直接算子空间重叠，避免重复特征分解。"""
    if not ua or not ub:
        return 0.0
    total = 0.0
    for u in ua:
        total += max((dot(u, v) ** 2 for v in ub), default=0.0)
    return total / len(ua)


def pca_coordinates(vectors: Sequence[Sequence[float]], d: int, k: int):
    """把向量投影到前 k 个主成分，返回 (坐标列表, 主成分)。"""
    comps = top_eigenvectors(vectors, d, k)
    return [[dot(x, c) for c in comps] for x in vectors], comps
