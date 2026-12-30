import pandas as pd, numpy as np

d = pd.read_csv("graph.csv").merge(pd.read_csv("cut.csv"), on=["p", "i"])
a = d[d.status == 0]
f = lambda v: np.log1p(0.99 * (v - 0.01) / 1.01)
v = 4 * a.p * f(0.25) - a.cut * (2 * f(0.25) - f(0.65) - f(-0.15))
assert np.nanmax(abs(a.exact - v)) < 1e-8
assert ((v - a.threshold) * a.outcome >= 0).all()
print(a.groupby("mode").outcome.value_counts())
print(d.groupby("mode").outcome.value_counts())
