import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from stronger import *
import pandas as pd, time
from pathlib import Path

rng = np.random.default_rng(743)
rows = []
for row, r in pd.read_csv("screen.csv").iterrows():
    z = r.s * np.load(Path(r.root) / (r.case + ".npz"))["values"][r.seed, 0, :, :-1]
    for setting in ["standard", "inside"]:
        if setting == "inside" and (r.s < 0 or r.margin != 0.01):
            continue
        t = np.log(840) if setting == "standard" else (r.B + r.W) / 2

        def fn(mode):
            if mode == "staged":
                return staged(z, t, r.margin)
            v = z
            if mode == "reduce":
                v = reduce_box(z, r.margin)
            return decide(v, t, r.margin, "hybrid" if mode == "hybrid" else "chord")

        for mode in rng.permutation(["hybrid", "chord", "reduce", "staged"]):
            result, n = fn(mode)
            if setting == "standard":
                assert result == (1 if r.positive else -1)
            timings = []
            for _ in range(5):
                s = time.perf_counter_ns()
                fn(mode)
                timings.append((time.perf_counter_ns() - s) / 1000)
            rows.append([row, setting, mode, result, n, np.median(timings)])
d = pd.DataFrame(rows, columns="id setting mode outcome nodes us".split())
assert d[d.outcome != 0].groupby(["id", "setting"]).outcome.nunique().max() == 1
d.to_csv("final_times.csv", index=False)
print(
    d.groupby(["setting", "mode"]).agg(
        median=("us", "median"),
        sum=("us", "sum"),
        nodes=("nodes", "median"),
        max=("nodes", "max"),
        unresolved=("outcome", lambda v: sum(v == 0)),
    )
)
