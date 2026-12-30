import numpy as np, pandas as pd, re, itertools
from pathlib import Path

names = [
    "resnet50",
    "resnet101",
    "resnet152",
    "resnext101_32x8d",
    "resnext50_32x4d",
    "wide_resnet50_2",
    "wide_resnet101_2",
]


def external():
    e = pd.DataFrame(index=names)
    for task in [
        "imagenet",
        "sketch",
        "imagenetv2-matched-frequency",
        "imagenet-r",
        "imagenet-a",
    ]:
        d = pd.read_csv(task + ".csv")
        d = d[d.img_size == 224].set_index("model")
        for version in ["tv", "tv2"]:
            e[task + version] = [
                (
                    d.loc[n + "." + version + "_in1k", "top1"]
                    if n + "." + version + "_in1k" in d.index
                    else np.nan
                )
                for n in names
            ]
        e[task] = e[task + "tv2"] - e[task + "tv"]
    e["atten"] = e.imagenet - e.sketch
    e["alt"] = e.imagenet - e["imagenetv2-matched-frequency"]
    assert e.isna().sum().sum() == 2
    e.to_csv("external.csv")
    return e


def calc(n):
    d = np.load(n + ".npz")
    a, c, b = d["maps"].astype(float).reshape(3, 207, 49)
    s = Path("upstream.py").read_text()
    for t, h in zip(["tv", "tv2"], d["hashes"]):
        u = s.split("'" + n + "." + t + "_in1k': _cfg(")[1].split("),")[0]
        assert h[:8] + ".pth" in u

    def norm(x):
        return x / np.maximum(abs(x).sum(1, keepdims=True), 1e-14)

    a, b, c = map(norm, [a, b, c])

    def coeff(x):
        return np.column_stack(
            [
                abs(abs(x) - abs(a)).sum(1) / 2,
                np.where(x * a < 0, np.minimum(abs(x), abs(a)), 0),
            ]
        )

    y = coeff(b)
    z = y - coeff(c)
    np.testing.assert_allclose(
        z.sum(1), (abs(b - a) - abs(c - a)).sum(1) / 2, atol=1e-10
    )

    def prob(l):
        r = np.exp(l - l.max(1, keepdims=True))
        return r / r.sum(1, keepdims=True)

    old, new = map(prob, [d["old"], d["new"]])
    t = d["truth"]
    i = old.argmax(1)
    j = new.argmax(1)
    f = pd.DataFrame(dict(truth=t, old=i[207:], new=j[207:]))
    f["loss"] = (f.old == t) & (f.new != t)
    f["gain"] = (f.old != t) & (f.new == t)
    f.to_csv(n + "_flips.csv", index=False)
    return (
        z,
        y,
        abs(old - new).sum(1) / 2,
        i != j,
        int(f.loss.sum()),
        int(f.gain.sum()),
        float(d["err"]),
    )


def score(data, idx):
    z, y, tv, t, l, g, e = data
    q = z[idx]
    mu = q.mean(0)
    base = lambda a: a[..., 0] + a[..., 1:].clip(max=0).sum(-1)
    return [
        base(mu),
        base(q).mean(),
        mu.sum(),
        mu[0],
        y[idx, 0].mean(),
        y[idx].sum(1).mean(),
        tv[idx].mean(),
        t[idx].mean(),
        l,
        g,
        e,
    ]


M = "common simple signed excess_abs raw_abs raw_signed tv turn".split()


def rank(v, k):
    return list(v.sort_index().sort_values(ascending=False, kind="stable")[:k].index)


if __name__ == "__main__":
    e = external()
    print(e[["imagenet", "sketch", "atten", "alt"]])
    data = {n: calc(n) for n in names}
    results = []
    sel = []
    for label, idx in [
        ("primary", np.arange(100)),
        ("resize", np.arange(100, 200)),
        ("gallery", np.arange(200, 207)),
    ] + [
        ("exclude" + str(i), np.where(np.arange(100) // 10 != i)[0]) for i in range(10)
    ]:
        d = pd.DataFrame(
            [score(data[n], idx) for n in names],
            index=names,
            columns=M + ["loss", "gain", "residual"],
        )
        d["panel"] = label
        results.append(d)
        for m in M + ["clean"]:
            for k in [1, 2, 3]:
                r = rank(d[m] if m != "clean" else e.imagenet, k)
                sel.append(
                    [
                        label,
                        m,
                        k,
                        ",".join(r),
                        *[len(set(r) & set(rank(e[a], 2))) for a in ["atten", "alt"]],
                        e.loc[r, "atten"].mean(),
                        d.loc[r, "loss"].sum(),
                    ]
                )
    pd.concat(results).to_csv("scores.csv")
    s = pd.DataFrame(
        sel, columns="panel method k referred hits v2hits mean_atten covered".split()
    )
    s.to_csv("review.csv", index=False)
    a = results[0]
    e.join(a).to_csv("combined.csv")
    print(a.round(5).to_string())
    print(s.query('panel=="primary" and k==2').to_string(index=False))
    print(s.query('method=="common" and k==2').to_string(index=False))
    print("loss, gain, best", a.loss.sum(), a.gain.sum(), a.loss.nlargest(2).sum())
