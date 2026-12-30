from margins import *

data = np.load("HAR09.npz")["values"]
for j, x in enumerate(data):
    z = x[0, :, :-1]
    for m in [0.01, 0.02]:
        s, c = path(z, m)

        def crossing(y):
            ix = np.flatnonzero(y[0] >= np.log(1680))
            return ix[0] + 1 if ix.size else None

        print(j, m, crossing(s), crossing(c))
    print(
        "grouped at .02",
        [
            v[0, -1]
            for v in path(
                np.column_stack([z[:, 0], z[:, 1:] @ np.eye(9)[np.arange(18) // 2]]),
                0.02,
            )
        ],
    )
    lower, upper = extremes(z)
    print(
        "run min, empirical min, delta",
        lower.mean(),
        extremes(z.mean(0))[0],
        extremes(z.mean(0))[0] - lower.mean(),
    )
    print("fraction individual lowest contrasts above margin", np.mean(lower > 0.02))
d = pd.read_csv("repeats.csv")
u = d.query("index>2 and probe==0 and margin==0.02")
print("strict", sum(u.chord >= np.log(1680)), sum(u.simple >= np.log(1680)))
