import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, zipfile, time
from scipy.special import expit
from inference import certificate, extremes

f = zipfile.ZipFile("pen.zip")


def read(k):
    a = np.loadtxt(f.open("pendigits." + k), delimiter=",")
    return a[:, :16] / 50 - 1, a[:, 16:] % 2


x, y = read("tra")
a, b = read("tes")
assert not set(map(tuple, x)) & set(map(tuple, a))


def forward(m, x):
    h = [x]
    for w in m[:-1]:
        h.append(np.tanh(h[-1] @ w))
    return h, h[-1] @ m[-1]


def train(m, x, y, n):
    m = [v.copy() for v in m]
    for _ in range(n):
        h, z = forward(m, x)
        e = (expit(z) - y) / len(y)
        for i in reversed(range(len(m))):
            g = h[i].T @ e
            if i:
                e = (e @ m[i].T) * (1 - h[i] ** 2)
            m[i] -= 0.3 * g
    return m


nodes, weights = np.polynomial.legendre.leggauss(16)


def grad(m, x):
    h, z = forward(m, x)
    e = np.ones_like(z)
    for i in reversed(range(len(m))):
        e = e @ m[i].T
        if i:
            e *= 1 - h[i] ** 2
    return e


def explain(m, x):
    ig = (
        x
        * (
            weights[:, None, None]
            * grad(m, ((nodes[:, None, None] + 1) * x / 2).reshape(-1, 16)).reshape(
                16, -1, 16
            )
        ).sum(0)
        / 2
    )
    z = forward(m, x)[1]
    err = abs(ig.sum(1) - z[:, 0]).max()
    v = np.stack([ig, x * grad(m, x)])
    return v / abs(v).sum(2, keepdims=True).clip(1e-14), z, err


def coeff(v, u):
    return np.column_stack(
        [
            abs(abs(v) - abs(u)).sum(2).mean(1) / 2,
            np.where(v * u < 0, np.minimum(abs(v), abs(u)), 0)
            .mean(1)
            .reshape(2, 8, 2)
            .sum(2),
        ]
    )


rows = []
t0 = time.perf_counter()
for seed in range(128):
    r = np.random.default_rng(98100 + seed)
    i = r.permutation(len(x))[:576]
    j = r.permutation(len(a))[:128]
    q = a[j[64:]]
    for typ, d in enumerate([[16, 1], [16, 32, 16, 1]]):
        m = train(
            [r.normal(size=(p, k)) / np.sqrt(p) for p, k in zip(d, d[1:])],
            x[i[:512]],
            y[i[:512]],
            80,
        )
        models = [
            m,
            train(m, x[i[512:]], y[i[512:]], 12),
            train(m, a[j[:64]], b[j[:64]], 12),
        ]
        (u, _, e), (s, g, h), (v, w, k) = map(lambda m: explain(m, q), models)
        loss = lambda z: (np.logaddexp(0, z) - z * b[j[64:]]).mean()
        rows.append((coeff(v, u) - coeff(s, u), loss(g) - loss(w), max(e, h, k)))
z = np.array([v[0] for v in rows]).reshape(128, 2, 2, 9)
risk = np.array([v[1] for v in rows]).reshape(128, 2)
print(
    "time",
    time.perf_counter() - t0,
    "risk",
    risk.mean(0),
    "error",
    max(v[2] for v in rows),
)
for j in range(2):
    for k in range(2):
        t = z[:, j, k]
        print(j, k, extremes(t.mean(0)), certificate(t[:, None, :], alpha=0.0125))
np.savez("pen.npz", z=z, risk=risk)
