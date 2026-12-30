import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from stronger import *
import pandas as pd, time
from pathlib import Path

d = pd.read_csv("screen.csv")
rows = []
for r in d.itertuples():
    z = r.s * np.load(Path(r.root) / (r.case + ".npz"))["values"][r.seed, 0, :, :-1]
    for mode in ["hybrid", "chord", "reduce", "witness"]:

        def call():
            v = reduce_box(z, r.margin) if mode == "reduce" else z
            if mode == "witness":
                if (
                    np.log1p(0.99 / (1 + r.margin) * (z[:, 0] - r.margin)).sum()
                    < np.log(840) - EPS
                ):
                    return -1
                mode2 = "chord"
            else:
                mode2 = "chord" if mode == "reduce" else mode
            return decide(v, np.log(840), r.margin, mode2)[0]

        assert call() == (1 if r.positive else -1)
        times = []
        for _ in range(7):
            start = time.perf_counter_ns()
            call()
            times.append((time.perf_counter_ns() - start) / 1e3)
        rows.append([r.Index, mode, np.median(times)])
a = pd.DataFrame(rows, columns=["row", "method", "us"])
a.to_csv("alt.csv", index=False)
print(a.groupby("method").us.agg(["median", "sum"]))
rng = np.random.default_rng(743)
for c in (1, 3, 8):
    for p in (1, 4, 8, 12):
        for j in range(10):
            z = rng.uniform(-0.5, 0.5, (c, 24, p + 1)) / p
            exact = min(exhaustive(q) for q in z)
            assert abs(min(exhaustive(reduce_box(q, 0.01)) for q in z) - exact) < 1e-9
            for diff in [-0.001, 0.001]:
                flag = multi(z, exact + diff)
                assert flag == 0 or flag * diff < 0
print("120 reductions, 240 decisions checked")
