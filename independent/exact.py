from compare_rules import *

rows = []
for j, x in enumerate(np.load("HAR09.npz")["values"]):
    z = x[0, :, :-1]
    d = z.shape[1] - 1
    best = np.inf
    idx = None
    for a in range(0, 2**d, 2048):
        masks = (np.arange(a, a + 2048)[:, None] >> np.arange(d)[None, :]) & 1
        v = z[:, :1] + z[:, 1:] @ masks.T
        scores = np.log1p(0.99 / 1.02 * (v - 0.02)).sum(0)
        if scores.min() < best:
            best = scores.min()
            idx = a + scores.argmin()
    sm, ch = path(z, 0.02)
    assert sm[0, -1] <= ch[0, -1] <= best + 1e-8
    rows.append([j + 1, sm[0, -1], ch[0, -1], best, idx])
    print(rows[-1], flush=True)
pd.DataFrame(rows, columns=["series", "simple", "chord", "exact", "index"]).to_csv(
    "exact.csv", index=False
)
