import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import pandas as pd, time
from stronger import *

rng = np.random.default_rng(1158)
rows = []
for p in [6, 10, 14, 18, 24, 48]:
    for i in range(6):
        edges = list(zip(*np.triu_indices(p, 1)))
        edges = [edges[j] for j in rng.choice(len(edges), 2 * p, replace=False)]
        b = np.zeros((2 * p, p))
        for j, (u, v) in enumerate(edges):
            b[j, u] = 0.4
            b[j, v] = -0.4
        z = np.column_stack([np.full(4 * p, 0.25), np.vstack([b, -b])])
        f = lambda v: np.log1p(0.99 * (v - 0.01) / 1.01)
        q = 2 * f(0.25) - f(0.65) - f(-0.15)
        exact = exhaustive(z) if p <= 18 else np.nan
        for frac in [0.65, 0.85]:
            t = len(edges) * (2 * f(0.25) - frac * q) - q * 0.25
            for mode in ["simple", "chord", "reduce"]:

                def run():
                    return decide(
                        reduce_box(z, 0.01) if mode == "reduce" else z,
                        t,
                        0.01,
                        "chord" if mode == "reduce" else mode,
                    )

                v, n = run()
                if v and p <= 18:
                    assert (exact - t) * v > 0
                times = []
                for j in range(2):
                    start = time.perf_counter_ns()
                    run()
                    times.append((time.perf_counter_ns() - start) / 1e6)
                rows.append([p, i, frac, mode, t, exact, v, n, np.median(times)])
a = pd.DataFrame(
    rows, columns="p i fraction mode threshold exact outcome nodes ms".split()
)
a.to_csv("graph.csv", index=False)
print(
    a.groupby(["p", "mode"]).agg({"nodes": "median", "outcome": lambda x: sum(x == 0)})
)
