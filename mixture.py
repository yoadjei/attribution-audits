import numpy as np, pandas as pd
from scipy.special import logsumexp
from pathlib import Path

d = pd.read_csv("screen.csv")
rows = []
for r in d.itertuples():
    z = r.s * np.load(Path(r.root) / (r.case + ".npz"))["values"][r.seed, 0, :, :-1]
    a = z[:, 0]
    b = z[:, 1:]
    l = a + b.clip(max=0).sum(1)
    h = a + b.clip(min=0).sum(1)
    m = r.margin
    bs = []
    for k in np.array([0.1, 0.3, 0.6, 0.99]) / (1 + m):
        f = lambda v: np.log1p(k * (v - m))
        w = np.divide(f(h) - f(l), h - l, out=k / (1 + k * (l - m)), where=h > l)
        bs.append(
            np.cumsum(f(l) + w * (a - l))
            + (w[:, None] * b).cumsum(0).clip(max=0).sum(1)
        )
    assert abs(bs[-1][-1] - r.B) < 1e-8
    mix = logsumexp(bs, axis=0) - np.log(4)
    rows.append(
        [
            mix[-1],
            mix[-1] >= np.log(840),
            np.argmax(mix >= np.log(840)) + 1 if max(mix) >= np.log(840) else 513,
        ]
    )
d[["mix", "passmix", "first"]] = rows
print(d.groupby(["root", "margin"])[["positive", "passmix"]].sum())
d.to_csv("mix.csv", index=False)
