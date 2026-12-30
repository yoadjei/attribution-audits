import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from solver import *
import time, tracemalloc, pandas as pd, platform
from pathlib import Path

rng = np.random.default_rng(161)
rows = []


def test(tag, name, z, m, t, enum=False):
    vals = []
    for mode in ["simple", "chord", "hybrid"]:
        lo, hi, _ = bound(z, m, mode)
        vals.append((mode, lo, hi))
    exact = np.nan
    elapsed = np.nan
    if enum:
        start = time.perf_counter_ns()
        exact = exhaustive(z, m)
        elapsed = (time.perf_counter_ns() - start) / 1000
        for _, l, h in vals:
            assert l <= exact + 1e-8 and h >= exact - 1e-8
    assert vals[0][1] <= vals[1][1] + 1e-8
    rng.shuffle(vals)
    answers = set()
    for mode, l, h in vals:
        result, n = decide(z, t, m, mode)
        if result:
            answers.add(result)
            if enum:
                assert (exact - t) * result >= -1e-9
        times = []
        for _ in range(5 if n < 16 else 2):
            start = time.perf_counter_ns()
            decide(z, t, m, mode)
            times.append((time.perf_counter_ns() - start) / 1000)
        peak = np.nan
        if tag == "scale":
            tracemalloc.start()
            decide(z, t, m, mode)
            peak = tracemalloc.get_traced_memory()[1] / 1024
            tracemalloc.stop()
        rows.append(
            [
                tag,
                name,
                len(z),
                z.shape[1] - 1,
                m,
                t,
                mode,
                l,
                h,
                exact,
                elapsed,
                result,
                n,
                np.median(times),
                peak,
            ]
        )
    assert len(answers) <= 1


def save():
    pd.DataFrame(
        rows,
        columns="set case n p margin threshold method lower upper exact enum_us result nodes us peak_kib".split(),
    ).to_csv("benchmark.csv", index=False)


for root in ["independent", "independent/reverse"]:
    for file in sorted(Path(root).glob("*.npz")):
        for j, d in enumerate(np.load(file)["values"]):
            for m in [0.01, 0.02]:
                for s in [-1, 1]:
                    z = s * d[0, :, :-1]
                    name = f"{root}/{file.stem}_{j}_{s}"
                    test("observed", name, z, m, np.log(840))
                    if m == 0.01 and s == 1:
                        l, h, _ = bound(z, m, "chord")
                        test("inside", name, z, m, (l + h) / 2)
save()
print("observed", flush=True)
for i in range(4):
    for p in [4, 8, 12, 16, 32, 128, 576]:
        for n in [32, 256]:
            for density in [0.2, 1.0]:
                b = (
                    rng.uniform(-0.25, 0.25, (n, p))
                    / p
                    * (rng.random((n, p)) <= density)
                )
                z = np.column_stack([rng.uniform(0.03, 0.11, n), b])
                test(
                    "scale",
                    str((i, density)),
                    z,
                    0.01,
                    np.log(40),
                    p <= 12 or (p == 16 and i == 0),
                )
                if p <= 32 and n == 32:
                    l, h, _ = bound(z, 0.01, "chord")
                    test("hard", str((i, density)), z, 0.01, (l + h) / 2, p <= 16)
    save()
    print(i, flush=True)
print(platform.platform(), np.__version__)
