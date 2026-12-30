"""Uniform paired audit, for normalised half-L1 comparisons."""

import numpy as np
from scipy.stats import beta


def extremes(z):
    a, b = z[..., 0], z[..., 1:]
    return a + b.clip(max=0).sum(-1), a + b.clip(min=0).sum(-1)


def decision(l, h, m):
    return "increase" if l > m else ("decrease" if h < -m else "inconclusive")


def audit(z, margin=0.01, alpha=0.05, B=1999, seed=123):
    """z[run,control,0] unsigned contrast. Following columns are sign increments.
    Joint resampling within run. Positive progress favours the target. Positive
    movement only says the target moved further. Bounds are within this audit.
    """
    z = np.asarray(z, float)
    if (
        z.ndim != 3
        or min(z.shape) < 1
        or len(z) < 2
        or not np.isfinite(z).all()
        or not 0 < alpha < 1
        or not 0 <= margin <= 1
        or B < 1
    ):
        raise ValueError("invalid audit")
    n, c, k = z.shape
    l, h = extremes(z)
    if l.min() < -1 - 1e-9 or h.max() > 1 + 1e-9:
        raise ValueError("out of range")

    def cp(m):
        return float(beta.ppf(alpha / 2, m, n - m + 1)) if m else 0.0

    plus = cp(int((l.min(1) > margin).sum()))
    minus = cp(int((h.max(1) < -margin).sum()))
    low, high = extremes(z.mean(0))
    L = low.min()
    U = high.max()
    radius = (2 * (np.log(2 * c / alpha) + (k - 1) * np.log(2)) / n) ** 0.5
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.ones(n) / n, size=B) / n - 1 / n
    a, b = extremes((w @ z.reshape(n, -1)).reshape(B, c, k))
    r = np.quantile(np.maximum(-a, b).max(1), 1 - alpha, method="higher")
    return dict(
        n=n,
        controls=c,
        groups=k - 1,
        L=float(L),
        U=float(U),
        radius=float(r),
        boot=decision(L - r, U + r, margin),
        finite=decision(L - radius, U + radius, margin),
        plus=plus,
        minus=minus,
        majority=(
            "increase" if plus > 0.5 else "decrease" if minus > 0.5 else "inconclusive"
        ),
    )


def certificate(z, margin=0.01, alpha=0.05):
    """Log lower bounds on the two directional e-values, one preselected audit."""
    z = np.asarray(z, dtype=float)
    if (
        z.ndim != 3
        or min(z.shape) < 1
        or not np.isfinite(z).all()
        or not 0 <= margin < 1
        or not 0 < alpha < 1
    ):
        raise ValueError("invalid inputs")

    def score(z):
        l, h = extremes(z)
        if l.min() < -1 - 1e-10 or h.max() > 1 + 1e-10:
            raise ValueError("contrasts must lie in [-1,1]")
        lam = 0.99 / (1 + margin)
        fl = np.log1p(lam * (l - margin))
        d = h - l
        slope = np.divide(
            np.log1p(lam * d / (1 + lam * (l - margin))),
            d,
            out=lam / (1 + lam * (l - margin)),
            where=d > 0,
        )
        w = (z * slope[..., None]).sum(0)
        w[:, 0] += (fl - slope * l).sum(0)
        return float(extremes(w)[0].min())

    plus, minus = score(z), score(-z)
    t = np.log(2 / alpha)
    return {
        "logplus": plus,
        "logminus": minus,
        "cert": (
            "increase" if plus >= t else "decrease" if minus >= t else "inconclusive"
        ),
    }
