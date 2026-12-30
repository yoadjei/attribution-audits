import pandas as pd, numpy as np, itertools

r = pd.read_csv("review.csv")
x = pd.read_csv("combined.csv", index_col=0)
q = r.query('method in ["common","simple"]').pivot(
    index=["panel", "k"], columns="method", values="referred"
)
print("queue disagreement", sum(q.common != q.simple), len(q))
print(q[q.common != q.simple])
pairs = pd.DataFrame(
    [
        (
            ",".join(a),
            x.loc[list(a), "loss"].sum(),
            len(set(a) & set(x.atten.nlargest(2).index)),
        )
        for a in itertools.combinations(x.index, 2)
    ],
    columns=["members", "loss", "targets"],
)
pairs.to_csv("all_pairs.csv", index=False)
print(pairs.describe())
scores = pd.read_csv("scores.csv", index_col=0)
print("max gap", max(x.common - x.simple))
for m in ["common", "simple", "turn", "tv", "clean"]:
    print(
        m,
        r.query('panel=="primary" and method==@m')[
            ["k", "referred", "hits", "covered"]
        ].to_string(index=False),
    )
print(
    "loss events on unique images",
    sum(np.any([pd.read_csv(n + "_flips.csv").loss.values for n in x.index], axis=0)),
)
