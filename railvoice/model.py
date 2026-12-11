"""声纹双任务网络：共享主干 + 扣件松动 / 轨枕暗裂两个分类头。

纯 numpy 手写前向与反传，所有中间量保留在 :class:`ForwardCache` 中，
使「拆批各路反传 -> 汇总 -> 全局范数裁剪 -> 一步更新」的每一步都可独立计时、
逐参数核对。所有计算默认 float64，便于把四路拆批轨迹与整批轨迹对齐到浮点极限。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-12


def sigmoid(z: np.ndarray) -> np.ndarray:
    """数值稳定的逐元素 sigmoid。"""
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def binary_bce(p: np.ndarray, y: np.ndarray) -> float:
    """一批样本上的二元交叉熵均值（p 为概率，y∈{0,1}）。"""
    p = np.clip(p, EPS, 1.0 - EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


@dataclass
class ForwardCache:
    """一次前向的激活缓存，供对应批次的反传复用。"""

    x: np.ndarray
    z1: np.ndarray
    a1: np.ndarray
    z2: np.ndarray
    a2: np.ndarray
    pf: np.ndarray  # 扣件松动概率
    ps: np.ndarray  # 轨枕暗裂概率
    y_f: np.ndarray
    y_s: np.ndarray
    batch_size: int


class TwoTaskMLP:
    """输入 -> ReLU 隐层 -> ReLU 隐层 -> 两个二分类头。"""

    def __init__(
        self,
        in_dim: int = 24,
        hidden: int = 384,
        seed: int = 0,
        dtype: np.dtype = np.float64,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.hidden = hidden
        self.dtype = dtype
        # He 初始化；两个任务头刻意用不同尺度，保证两路梯度量级有别。
        self.W1 = (rng.standard_normal((in_dim, hidden)) * np.sqrt(2.0 / in_dim)).astype(dtype)
        self.b1 = np.zeros(hidden, dtype=dtype)
        self.W2 = (rng.standard_normal((hidden, hidden)) * np.sqrt(2.0 / hidden)).astype(dtype)
        self.b2 = np.zeros(hidden, dtype=dtype)
        self.Wf = (rng.standard_normal((hidden, 1)) * np.sqrt(1.0 / hidden)).astype(dtype)
        self.bf = np.zeros(1, dtype=dtype)
        self.Ws = (rng.standard_normal((hidden, 1)) * np.sqrt(0.25 / hidden)).astype(dtype)
        self.bs = np.zeros(1, dtype=dtype)

    # ------------------------------------------------------------------ 参数
    def params(self) -> dict[str, np.ndarray]:
        """按固定名字返回全部参数引用。"""
        return {
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "Wf": self.Wf,
            "bf": self.bf,
            "Ws": self.Ws,
            "bs": self.bs,
        }

    def clone(self) -> "TwoTaskMLP":
        """深拷贝一份同构网络（用于对照训练，保证初始权重逐位相同）。"""
        other = TwoTaskMLP(self.in_dim, self.hidden, seed=1, dtype=self.dtype)
        for name, arr in self.params().items():
            getattr(other, name)[...] = arr
        return other

    def copy_from(self, other: "TwoTaskMLP") -> None:
        for name in self.params():
            getattr(self, name)[...] = getattr(other, name)

    # ------------------------------------------------------------------ 前向
    def forward(
        self, x: np.ndarray, y_f: np.ndarray, y_s: np.ndarray
    ) -> ForwardCache:
        x = x.astype(self.dtype, copy=False)
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(z2, 0.0)
        pf = sigmoid(a2 @ self.Wf + self.bf)[:, 0]
        ps = sigmoid(a2 @ self.Ws + self.bs)[:, 0]
        return ForwardCache(
            x=x,
            z1=z1,
            a1=a1,
            z2=z2,
            a2=a2,
            pf=pf,
            ps=ps,
            y_f=y_f.astype(self.dtype, copy=False),
            y_s=y_s.astype(self.dtype, copy=False),
            batch_size=x.shape[0],
        )

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """推理接口，返回 (扣件松动概率, 轨枕暗裂概率)。"""
        cache = self.forward(
            x,
            np.zeros(x.shape[0], dtype=self.dtype),
            np.zeros(x.shape[0], dtype=self.dtype),
        )
        return cache.pf, cache.ps

    # ------------------------------------------------------------------ 反传
    def backward(
        self,
        cache: ForwardCache,
        w_f: float,
        w_s: float,
        scale: float = 1.0,
        grads: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """单路（单批分片）反传。

        损失按 ``L = w_f * BCE_f + w_s * BCE_s``（BCE 为批内均值）。
        为了让「分片均值梯度按片大小 n_m 加权求和」严格等价于整批均值梯度，
        这里对每个参数再乘 ``n_m / N``（N 为整批大小）；调用方通过 *scale* 传入。
        结果累加到 *grads*（缺省则新建零容器），返回同一容器。
        """
        n = cache.batch_size
        if grads is None:
            grads = zero_grads_like(self.params())

        pf = np.clip(cache.pf, EPS, 1.0 - EPS)
        ps = np.clip(cache.ps, EPS, 1.0 - EPS)
        # dL/dz 头输入：BCE + sigmoid 的均值形式，系数 1/n。
        df = (w_f * scale / n) * (pf - cache.y_f)[:, None]          # (n,1)
        ds = (w_s * scale / n) * (ps - cache.y_s)[:, None]          # (n,1)

        gWf = cache.a2.T @ df
        gbf = df.sum(axis=0)
        gWs = cache.a2.T @ ds
        gbs = ds.sum(axis=0)

        da2 = df @ self.Wf.T + ds @ self.Ws.T
        dz2 = da2 * (cache.z2 > 0)
        gW2 = cache.a1.T @ dz2
        gb2 = dz2.sum(axis=0)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (cache.z1 > 0)
        gW1 = cache.x.T @ dz1
        gb1 = dz1.sum(axis=0)

        grads["Wf"] += gWf
        grads["bf"] += gbf
        grads["Ws"] += gWs
        grads["bs"] += gbs
        grads["W2"] += gW2
        grads["b2"] += gb2
        grads["W1"] += gW1
        grads["b1"] += gb1
        return grads

    # ------------------------------------------------------------------ 更新
    def sgd_step(self, grads: dict[str, np.ndarray], lr: float) -> None:
        """普通 SGD 更新（无动量、无权重衰减），保证轨迹可逐位复现。"""
        for name, p in self.params().items():
            p -= lr * grads[name]


# ---------------------------------------------------------------- 梯度工具
def zero_grads_like(params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: np.zeros_like(p) for name, p in params.items()}


def clone_grads(grads: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: arr.copy() for name, arr in grads.items()}


def global_norm(grads: dict[str, np.ndarray]) -> float:
    """全部参数梯度拼接后的总 L2 范数（全局范数）。"""
    total = 0.0
    for arr in grads.values():
        total += float(np.einsum("i,i->", arr.ravel(), arr.ravel()))
    return float(np.sqrt(total))


def scale_grads(grads: dict[str, np.ndarray], factor: float) -> None:
    """原地统一缩放（全局裁剪的唯一一次缩放）。"""
    if factor != 1.0:
        for arr in grads.values():
            arr *= factor


def grad_diff(
    a: dict[str, np.ndarray], b: dict[str, np.ndarray]
) -> tuple[float, float]:
    """返回两组梯度的 (最大绝对差, 最大相对差)，用于浮点极限对齐核对。"""
    max_abs = 0.0
    max_rel = 0.0
    for name in a:
        d = np.abs(a[name] - b[name])
        max_abs = max(max_abs, float(d.max()))
        denom = np.maximum(np.abs(a[name]), np.abs(b[name]))
        rel = np.where(denom > 0, d / np.maximum(denom, 1e-300), 0.0)
        max_rel = max(max_rel, float(rel.max()))
    return max_abs, max_rel
