"""Reproduce the screening counts, search failures and two-slot comparison."""

import numpy as np
import pandas as pd

screen = pd.read_csv("screen.csv")
assert len(screen) == 336
threshold = np.log(840)
fails = screen.unsigned < threshold
easy = (~fails) & (screen.A >= threshold)
hard = ~(fails | easy)
assert (fails.sum(), easy.sum(), hard.sum()) == (318, 14, 4)
assert (screen.B[hard] >= threshold).all()
print(
    "Directional checks:",
    fails.sum(),
    "witnesses,",
    easy.sum(),
    "easy passes,",
    hard.sum(),
    "chord passes",
)
graph = pd.read_csv("graph.csv")
counts = graph[graph.outcome == 0].groupby("mode").size()
assert counts.chord == 6 and counts.simple == 40
print("Unresolved graph queries:", counts.to_dict())

release = pd.read_csv("releases/combined.csv", index_col=0)
a = pd.read_csv("releases/coefficients.csv", float_precision="round_trip")
z = np.zeros((7, 100, 50))
z[a.model, a.image, a.column] = a.value


def minimum(x):
    return x[..., 0] + np.minimum(0, x[..., 1:]).sum(-1)


def pair(x):
    return np.sort(np.argsort(-x, axis=-1)[..., :2], axis=-1)


fixed = minimum(z.mean(1))
simple = minimum(z).mean(1)
np.testing.assert_allclose(fixed, release.common, atol=1e-12)
np.testing.assert_allclose(simple, release.simple, atol=1e-12)
chosen = pair(fixed)
assert np.array_equal(chosen, pair(simple))
assert release.loss.iloc[chosen].sum() == 23 and release.loss.sum() == 59
print("Selected:", list(release.index[chosen]))
rng = np.random.default_rng(30261)
different = recovered = 0
for _ in range(10):
    weights = rng.multinomial(10, [0.1] * 10, size=(1000, 10)).reshape(1000, 100) / 100
    v = minimum((weights @ z.transpose(1, 0, 2).reshape(100, -1)).reshape(-1, 7, 50))
    u = weights @ minimum(z).T
    different += (pair(v) != pair(u)).any(1).sum()
    recovered += (pair(v) == chosen).all(1).sum()
assert (different, recovered) == (109, 5510)
print(
    "Of 10000 resamples:",
    different,
    "disagreements and",
    recovered,
    "original pairs recovered",
)
