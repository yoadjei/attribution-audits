from solver import *


def reduce_box(z, m):
    k = 0.99 / (1 + m)
    while z.shape[1] > 1:
        a = z[:, 0]
        b = z[:, 1:]
        neg = b.clip(max=0)
        pos = b.clip(min=0)
        high = k / (1 + k * (a + neg.sum(1) - m))
        low = k / (1 + k * (a + pos.sum(1) - m))
        left = high @ neg + low @ pos
        right = high @ pos + low @ neg
        on = right < -EPS
        keep = ~(on | (left > EPS))
        if keep.all():
            break
        z = np.column_stack([a + b @ on, b[:, keep]])
    return z


def multi(arr, t, m=0.01):
    flags = [decide(z, t, m)[0] for z in arr]
    return -1 if -1 in flags else min(flags)


def staged(z, t, m=0.01):
    z = np.asarray(z, float)
    if z.ndim != 2 or min(z.shape) < 1 or not np.isfinite(z).all() or not 0 <= m < 1:
        raise ValueError
    b = z[:, 1:]
    if (
        min(z[:, 0] + np.minimum(b, 0).sum(1)) < -1 - 1e-10
        or max(z[:, 0] + np.maximum(b, 0).sum(1)) > 1 + 1e-10
    ):
        raise ValueError
    if np.log1p(0.99 / (1 + m) * (z[:, 0] - m)).sum() < t - EPS:
        return -1, 1
    return decide(reduce_box(z, m), t, m, "chord")
