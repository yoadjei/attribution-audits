import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from stronger import *
import pandas as pd, time

rng = np.random.default_rng(161)
d = pd.read_csv("benchmark.csv")
rows = []
for r in d[d.method == "chord"].itertuples():
    if r.set in ["inside", "observed"]:
        rng.shuffle([1, 2, 3])
    if r.set in ["observed", "inside"]:
        continue
    if r.set == "scale":
        density = float(r.case.split(",")[1][:-1])
        b = (
            rng.uniform(-0.25, 0.25, (r.n, r.p))
            / r.p
            * (rng.random((r.n, r.p)) <= density)
        )
        z = np.column_stack([rng.uniform(0.03, 0.11, r.n), b])
    rng.shuffle([1, 2, 3])
    assert abs(bound(z, 0.01, "chord")[0] - r.lower) < 1e-9

    def run():
        return decide(reduce_box(z, 0.01), r.threshold, 0.01, "chord")

    result, n = run()
    assert result == 0 or result == r.result
    times = []
    for _ in range(5):
        t = time.perf_counter_ns()
        run()
        times.append((time.perf_counter_ns() - t) / 1e3)
    rows.append([r.set, r.case, r.p, r.n, result, n, np.median(times)])
a = pd.DataFrame(rows, columns="set case p n answer nodes us".split())
a.to_csv("reduction.csv", index=False)
print(
    a.groupby("set").agg(
        {"nodes": ["max", "median"], "us": "median", "answer": lambda x: sum(x == 0)}
    )
)
