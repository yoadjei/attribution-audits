"""Sensitivity of a mean contrast to sign retention and control choice."""

import numpy as np


def envelope(a, b):
    """a: mean unsigned contrasts (controls,); b: signed increments (controls,groups)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (
        a.ndim != 1
        or b.ndim != 2
        or len(a) != len(b)
        or not np.isfinite(b).all()
        or not np.isfinite(a).all()
    ):
        raise ValueError("expected finite aligned arrays")
    lo = a + b.clip(max=0).sum(1)
    hi = a + b.clip(min=0).sum(1)
    return lo, hi


def minimum_flip(a, b):
    """Indices to retain to reverse a strict unsigned verdict. None if impossible."""
    if a == 0:
        return None
    gain = -np.sign(a) * np.asarray(b)
    order = np.argsort(-gain, kind="stable")
    k = np.flatnonzero(np.cumsum(gain[order]) > abs(a))
    return None if not len(k) else order[: k[0] + 1]


def increments(u, v):
    return np.where(u * v < 0, np.minimum(abs(u), abs(v)), 0)


def compare(initial, target, control, groups=None, reference=None, scale=True):
    """Return mean unsigned contrast and signed increments by group.
    Input arrays have shape (paired observations, features). Passing a
    reference switches from movement to progress. Each row has equal weight.
    For unequal probe counts compute each seed separately and average before
    applying envelope or minimum_flip. Group order follows first appearance.
    """
    arrays = [np.asarray(v, float) for v in (initial, target, control)]
    if reference is not None:
        arrays.append(np.asarray(reference, float))
    if (
        arrays[0].ndim != 2
        or min(arrays[0].shape) == 0
        or any(x.shape != arrays[0].shape or not np.isfinite(x).all() for x in arrays)
    ):
        raise ValueError(
            "require paired, finite, non-empty matrices of identical shape"
        )
    if scale:
        arrays = [x / np.maximum(abs(x).sum(1, keepdims=True), 1e-14) for x in arrays]
    u, t, c = arrays[:3]
    r = u if reference is None else arrays[3]
    first, second = (t, c) if reference is None else (c, t)
    a = (abs(abs(first) - abs(r)) - abs(abs(second) - abs(r))).sum(1).mean() / 2
    b = (increments(first, r) - increments(second, r)).mean(0)
    if groups is None:
        groups = list(range(len(b)))
    if len(groups) != len(b):
        raise ValueError("one group identifier per feature required")
    labels = list(dict.fromkeys(groups))
    index = {key: i for i, key in enumerate(labels)}
    return a, np.bincount([index[key] for key in groups], weights=b), labels
