from compare_rules import *

rows = []
for study in [".", "reverse"]:
    for file in sorted(Path(study).glob("*.npz")):
        for j, x in enumerate(np.load(file)["values"]):
            for m in [0.01, 0.02]:
                a, b = path(x[0, :, :-1], m)
                for threshold in np.log([840, 1680]):

                    def first(v):
                        t = np.flatnonzero(v.max(0) >= threshold)
                        return t[0] + 1 if t.size else 513

                    def sign(v):
                        return int(v[0, -1] >= threshold) - int(v[1, -1] >= threshold)

                    rows.append(
                        [
                            study,
                            file.stem,
                            j + 1,
                            m,
                            threshold,
                            sign(a),
                            sign(b),
                            first(a),
                            first(b),
                            min(512, first(a)) - min(512, first(b)),
                        ]
                    )
d = pd.DataFrame(
    rows, columns="study case series m cut simple chord first_s first_c saved".split()
)
assert len(d) == 336
d.to_csv("joint.csv", index=False)
for key, g in d.groupby(["study", "m", "cut"]):
    print(key)
    for j, h in g.groupby("series"):
        print(
            j,
            (h.simple != 0).sum(),
            (h.chord != 0).sum(),
            h.saved.sum(),
            h[h.simple != h.chord]["case"].tolist(),
        )
    print(
        "replicated",
        g[g.simple != g.chord]
        .groupby(["case", "chord"])
        .size()
        .loc[lambda x: x == 2]
        .to_dict(),
    )
