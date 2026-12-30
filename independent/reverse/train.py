import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, sys, io, zipfile
from scipy.special import expit
from pathlib import Path


def archive(name):
    with zipfile.ZipFile("../../ext/" + name + ".zip") as f:
        return zipfile.ZipFile(
            io.BytesIO(f.read(next(k for k in f.namelist() if k.endswith(".zip"))))
        )


def cases(dataset):
    f = archive(dataset)
    if dataset == "air":
        for file in sorted(f.namelist()):
            if not file.endswith(".csv") or "__MACOSX" in file:
                continue
            d = pd.read_csv(f.open(file))
            t = pd.to_datetime(d[["year", "month", "day", "hour"]])
            x = d["PM2.5 PM10 SO2 NO2 CO O3 TEMP PRES DEWP RAIN WSPM".split()].copy()
            x["sin"] = np.sin(d.hour * np.pi / 12)
            x["cos"] = np.cos(d.hour * np.pi / 12)
            y = d["PM2.5"].shift(-1)
            mask = (
                x.notna().all(axis=1)
                & y.notna()
                & (t.shift(-1) - t == pd.Timedelta("1h"))
            )
            bins = (d.year - (d.month < 3).astype(int)).clip(lower=2014)
            mask &= bins == bins.shift(-1)
            yield d.station.iloc[0], [
                (
                    x.values[mask & (bins == i)],
                    (y[mask & (bins == i)] >= 75).to_numpy(float),
                )
                for i in [2014, 2015, 2016]
            ]
    else:

        def read(part):
            def arr(path):
                return np.loadtxt(
                    f.open("UCI HAR Dataset/" + part + "/" + path + "_" + part + ".txt")
                )

            y = arr("y").astype(int)
            sub = arr("subject").astype(int)
            x = []
            for typ in ["body_acc", "body_gyro", "total_acc"]:
                for axis in "xyz":
                    a = arr("Inertial Signals/" + typ + "_" + axis)
                    x.extend([a.mean(1), a.std(1)])
            return np.stack(x, 1), y, sub

        x0, y0, s0 = read("test")
        x, y, s = read("train")
        assert not set(s0) & set(s)
        # Every other original window, with extra boundary gaps
        source = np.arange(0, len(x0), 2)
        for j in sorted(set(s)):
            u = []
            v = []
            for label in range(1, 7):
                idx = np.flatnonzero((s == j) & (y == label))
                k = len(idx) // 2
                u.extend(idx[1 : k - 1 : 2])
                v.extend(idx[k + 1 : -1 : 2])
            assert np.min(abs(np.subtract.outer(u, v))) >= 2
            binary = lambda t: np.isin(t, [2, 3]).astype(float)
            yield "HAR%02d" % j, [
                (x0[source], binary(y0[source])),
                (x[u], binary(y[u])),
                (x[v], binary(y[v])),
            ]


def fit(m, x, y, n):
    w, v, b, c = m
    for _ in range(n):
        h = np.tanh(x @ w + b)
        e = (expit(h @ v + c) - y[:, :, None]) / y.shape[1]
        g = e * v.swapaxes(1, 2) * (1 - h * h)
        w, v, b, c = (
            w - 0.12 * (x.swapaxes(1, 2) @ g),
            v - 0.12 * (h.swapaxes(1, 2) @ e),
            b - 0.12 * g.sum(1, keepdims=True),
            c - 0.12 * e.sum(1, keepdims=True),
        )
    return w, v, b, c


def explain(m, x, y):
    w, v, b, c = m
    z = x @ w
    t = np.tanh(z + b)
    z0 = np.tanh(b)
    der = np.divide(
        t - z0,
        z,
        out=np.broadcast_to(1 - z0 * z0, z.shape).copy(),
        where=abs(z) > 1e-10,
    )
    ig = x * ((der * v.swapaxes(1, 2)) @ w.swapaxes(1, 2))
    pred = t @ v + c
    assert np.max(abs(ig.sum(2, keepdims=True) - (pred - z0 @ v - c))) < 1e-8
    return ig / abs(ig).sum(2, keepdims=True).clip(1e-14), (
        np.logaddexp(0, pred[:, :, 0]) - y * pred[:, :, 0]
    )


def trial(data, seed):
    (x, y), (a, b), (p, q) = data
    mu = x.mean(0)
    std = x.std(0).clip(1e-8)
    x, a, p = [np.clip((z - mu) / std, -5, 5) for z in [x, a, p]]
    r = np.random.default_rng(seed)
    d = x.shape[1]
    N = 16
    out = []
    for batch in range(512 // N):
        source = np.array([r.choice(len(x), 288, replace=False) for _ in range(N)])
        i, k = source[:, :256], source[:, 256:]
        j = np.array([r.choice(len(a), 32, replace=False) for _ in range(N)])
        h = r.integers(len(p), size=(N, 16))
        m = (
            r.normal(size=(N, d, 16)) / np.sqrt(d),
            r.normal(size=(N, 16, 1)) / 4,
            r.normal(size=(N, 1, 16)) * 0.3,
            np.zeros((N, 1, 1)),
        )
        m = fit(m, x[i], y[i], 32)
        u, _ = explain(m, p[h], q[h])

        def arm(t):
            v, loss = explain(t, p[h], q[h])
            return np.concatenate(
                [
                    abs(abs(v) - abs(u)).sum(2, keepdims=True) / 2,
                    np.where(v * u < 0, np.minimum(abs(v), abs(u)), 0),
                    -loss[:, :, None],
                ],
                2,
            )

        out.append(arm(fit(m, a[j], b[j], 12)) - arm(fit(m, x[k], y[k], 12)))
    z = np.concatenate(out)
    return np.stack([z[:, 0], z.mean(1)])


if __name__ == "__main__":
    dataset = sys.argv[1]
    for i, (name, data) in enumerate(cases(dataset)):
        print(name, [(len(y), round(y.mean(), 3)) for x, y in data], flush=True)
        vals = [
            trial(data, seed + i + (100 if dataset == "har" else 0))
            for seed in (760000, 870000)
        ]
        np.savez_compressed(
            name + ".npz", values=vals, counts=[len(y) for x, y in data]
        )
