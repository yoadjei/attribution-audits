import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from solver import *
from pathlib import Path
import pandas as pd

rows = []
for root in ["independent", "independent/reverse"]:
    for file in sorted(Path(root).glob("*.npz")):
        for j, d in enumerate(np.load(file)["values"]):
            for m in [0.01, 0.02]:
                for s in [-1, 1]:
                    z = s * d[0, :, :-1]
                    t = np.log(840)
                    score = lambda v: np.log1p(0.99 / (1 + m) * (v - m)).sum()
                    u = score(z[:, 0])
                    v = score(z.sum(1))
                    a, h, _ = bound(z, m, "simple")
                    b, w, _ = bound(z, m, "chord")
                    assert b >= t or w < t
                    rows.append(
                        [
                            root,
                            file.stem,
                            j,
                            m,
                            s,
                            u,
                            v,
                            a,
                            h,
                            b,
                            w,
                            b >= t,
                            u < t,
                            min(u, v) < t,
                            (h < t or a >= t),
                            (min(u, v) < t or a >= t),
                        ]
                    )
df = pd.DataFrame(
    rows,
    columns="root case seed margin s unsigned signed A meanmask B W positive zero_fail ends_fail simple_resolved cheap".split(),
)
print(df.iloc[:, -5:].sum())
print(df[~df.cheap].round(2).to_string(index=False))
df.to_csv("screen.csv", index=False)
