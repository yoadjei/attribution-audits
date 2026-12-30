from compare_rules import *

rows = []
for family in [".", "reverse"]:
    for f in sorted(Path(family).glob("*.npz")):
        for j, x in enumerate(np.load(f)["values"]):
            for m in (0.01, 0.02):
                for s in (1, -1):
                    z = s * x[0, :, :-1]
                    l, u = extremes(z)
                    bet = 0.99 / (1 + m)
                    # The chord objective's minimiser is a feasible witness.
                    den = u - l
                    gl = np.log1p(bet * (l - m))
                    slope = np.divide(
                        np.log1p(bet * den / (1 + bet * (l - m))),
                        den,
                        out=bet / (1 + bet * (l - m)),
                        where=den > 0,
                    )
                    mask = slope @ z[:, 1:] < 0
                    real = z[:, 0] + z[:, 1:] @ mask
                    low = np.sum(gl + slope * (real - l))
                    high = np.sum(np.log1p(bet * (real - m)))
                    assert abs(low - certificate(z[:, None, :], m)["logplus"]) < 1e-7
                    assert high + 1e-8 >= low
                    rows.append(
                        [
                            family,
                            f.stem,
                            j + 1,
                            m,
                            s,
                            low,
                            high,
                            high - low,
                            low < threshold <= high,
                        ]
                    )
t = pd.DataFrame(
    rows,
    columns="family case series margin direction lower witness gap ambiguous".split(),
)
assert len(t) == 336
print(
    t.groupby(["family", "margin"]).agg({"gap": ["median", "max"], "ambiguous": "sum"})
)
print(t[t.ambiguous])
print(t.query('case=="HAR09" and direction==1'))
t.to_csv("gap.csv", index=False)
