import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, sys
from pathlib import Path

sys.path.insert(0, "../..")
from inference import certificate, extremes

threshold = np.log(2 * 21 / 0.05)


def path(z, m):
    scores = []
    for sign in (1, -1):
        x = z * sign
        l, h = extremes(x)
        lam = 0.99 / (1 + m)
        fl = np.log1p(lam * (l - m))
        den = h - l
        slope = np.divide(
            np.log1p(lam * den / (1 + lam * (l - m))),
            den,
            out=lam / (1 + lam * (l - m)),
            where=den > 0,
        )
        w = x * slope[:, None]
        w[:, 0] += fl - slope * l
        a = fl.cumsum()
        b = extremes(w.cumsum(0))[0]
        assert (b >= a - 1e-9).all()
        scores.append([a, b])
    a, b = np.array(scores).transpose(1, 0, 2)
    r = certificate(z[:, None, :], m, 0.05 / 21)
    assert np.allclose(b[:, -1], [r["logplus"], r["logminus"]], atol=1e-9, rtol=0)
    return a, b


def summary():
    rows = []
    curves = {}
    for f in sorted(Path(".").glob("*.npz")):
        name = f.stem
        data = np.load(f)["values"]
        for j in range(2):
            for kind, m in [
                ("primary", 0.01),
                ("mean16", 0.01),
                ("grouped", 0.01),
                ("zero", 0),
                ("larger", 0.02),
            ]:
                d = data[j, int(kind == "mean16")]
                z = d[:, :-1]
                if kind == "grouped":
                    ids = (
                        np.arange(18) // 2
                        if name.startswith("HAR")
                        else [0] * 6 + [1] * 5 + [2] * 2
                    )
                    z = np.column_stack([z[:, 0], z[:, 1:] @ np.eye(max(ids) + 1)[ids]])
                x, y = path(z, m)
                if kind == "primary":
                    curves[name + str(j)] = np.stack([x, y])

                def verdict(a):
                    return (
                        ["up", "down"][a[:, -1].argmax()]
                        if a[:, -1].max() >= threshold
                        else "open"
                    )

                def first(a):
                    k = np.flatnonzero(a.max(0) >= threshold)
                    return int(k[0] + 1) if len(k) else 513

                rows.append(
                    [
                        name,
                        j + 1,
                        kind,
                        *extremes(z.mean(0)),
                        *x[:, -1],
                        *y[:, -1],
                        verdict(x),
                        verdict(y),
                        first(x),
                        first(y),
                        data[j, 1, :, -1].mean(),
                    ]
                )
    df = pd.DataFrame(
        rows,
        columns="case series design L U simple_up simple_down chord_up chord_down simple chord first_simple first_chord loss_gain".split(),
    )
    assert len(df) == 210
    df.to_csv("decisions_new.csv", index=False)
    for (k, j), g in df.groupby(["design", "series"]):
        print(
            k,
            j,
            len(g),
            sum(g.simple != "open"),
            sum(g.chord != "open"),
            sum(g.simple != g.chord),
            sum(g.first_chord < g.first_simple),
        )
    print(
        df.query('design=="primary"')[
            [
                "case",
                "series",
                "simple_up",
                "simple_down",
                "chord_up",
                "chord_down",
                "simple",
                "chord",
                "first_simple",
                "first_chord",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    np.savez_compressed("paths_out.tmp", **curves)
    Path("paths_out.tmp.npz").rename("paths.dat")


if __name__ == "__main__":
    summary()
