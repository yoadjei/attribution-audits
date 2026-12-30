"""One direction per call. Rows are runs. Column zero is the intercept."""

import numpy as np

EPS = 1e-9


def bound(z, m, mode):
    a = z[:, 0]
    b = z[:, 1:]
    k = 0.99 / (1 + m)
    l = a + np.minimum(b, 0).sum(1)
    u = a + np.maximum(b, 0).sum(1)
    f = lambda x: np.log1p(k * (x - m))
    g = f(l)
    if mode == "simple":
        j = b.sum(0) < 0
        return g.sum(), f(a + b @ j).sum(), j
    delta = u - l
    w = np.divide(
        np.log1p(k * delta / (1 + k * (l - m))),
        delta,
        out=k / (1 + k * (l - m)),
        where=delta > 0,
    )
    j = w @ b < 0
    v = a + b @ j
    return (g + w * (v - l)).sum(), f(v).sum(), j


def decide(z, t, m=0.01, mode="hybrid", cap=511):
    z = np.asarray(z, float)
    if (
        z.ndim != 2
        or min(z.shape) < 1
        or not np.isfinite(z).all()
        or not 0 <= m < 1
        or mode not in ["simple", "chord", "hybrid"]
    ):
        raise ValueError
    if (
        min(z[:, 0] + np.minimum(z[:, 1:], 0).sum(1)) < -1 - 1e-10
        or max(z[:, 0] + np.maximum(z[:, 1:], 0).sum(1)) > 1 + 1e-10
    ):
        raise ValueError
    stack = [z]
    n = 0
    while stack and n < cap:
        v = stack.pop()
        n += 1
        if mode == "hybrid" and n == 1:
            if np.log1p(0.99 / (1 + m) * (v[:, 0] - m)).sum() < t - EPS:
                return -1, n
        lo, hi, j = bound(v, m, mode)
        if hi < t - EPS:
            return -1, n
        if lo > t + EPS:
            continue
        if not len(j):
            return 0, n
        h = abs(v[:, 1:]).sum(0).argmax()
        for on in [not j[h], j[h]]:
            sub = np.delete(v, h + 1, 1)
            if on:
                sub[:, 0] += v[:, h + 1]
            stack.append(sub)
    return (0 if stack else 1), n


def exhaustive(z, m=0.01):
    p = z.shape[1] - 1
    if p > 20:
        raise ValueError("enumeration limited to 20 groups")
    best = np.inf
    for i in range(0, 1 << p, 512):
        masks = (np.arange(i, min(i + 512, 1 << p))[:, None] >> np.arange(p)) & 1
        best = min(
            best,
            np.log1p(0.99 / (1 + m) * (z[:, :1] + z[:, 1:] @ masks.T - m)).sum(0).min(),
        )
    return best
