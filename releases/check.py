import numpy as np, pandas as pd
from pathlib import Path
from results import names

d = pd.read_csv("combined.csv", index_col=0)
for n in names:
    f = np.load(n + ".npz")
    assert f["err"] < 0.001
    a, c, b = f["maps"][:, :100].astype(float).reshape(3, 100, 49)
    for v in (a, c, b):
        v /= np.abs(v).sum(1)[:, None]

    def gap(a, b, c):
        return (np.abs(a - b) - np.abs(a - c)) / 2

    u = gap(abs(a), abs(b), abs(c))
    s = gap(a, b, c)
    np.testing.assert_allclose(
        [np.minimum(s.mean(0), u.mean(0)).sum(), np.minimum(s, u).sum(1).mean()],
        [d.loc[n, "common"], d.loc[n, "simple"]],
        atol=1e-8,
    )
    assert (
        int(
            (
                (f["old"][207:].argmax(1) == f["truth"])
                & (f["new"][207:].argmax(1) != f["truth"])
            ).sum()
        )
        == d.loc[n, "loss"]
    )
print("All seven independent coordinate checks passed")
