from compare_rules import *


def margin(z, rule, alpha=0.05 / 21):
    threshold = np.log(2 / alpha)

    def evalm(m):
        if rule == "simple":
            return np.log1p(0.99 / (1 + m) * (extremes(z)[0] - m)).sum()
        return certificate(z[:, None, :], m, alpha)["logplus"]

    if evalm(0) < threshold:
        return np.nan
    a, b = 0.0, 1.0
    for j in range(40):
        m = (a + b) / 2
        if evalm(m) >= threshold:
            a = m
        else:
            b = m
    return a


def main():
    out = []
    for i, array in enumerate(
        np.concatenate((np.load("HAR09.npz")["values"], np.load("repeat.npy")))
    ):
        for k in [0, 1]:
            z = array[k, :, :-1]
            maxima = [margin(z, method) for method in ["simple", "chord"]]
            for m in [0.01, 0.02]:
                sm, ch = path(z, m)

                def f(a):
                    b = np.flatnonzero(a[0] >= threshold)
                    return b[0] + 1 if b.size else 513

                out.append([i + 1, k, m, *maxima, sm[0, -1], ch[0, -1], f(sm), f(ch)])
    t = pd.DataFrame(
        out,
        columns="index probe margin simple_max chord_max simple chord first_s first_c".split(),
    )
    t.to_csv("repeats.csv", index=False)
    print(t.head(8).round(6).to_string(index=False))
    for key, g in t[t["index"] > 2].groupby(["probe", "margin"]):
        print(
            key,
            "above",
            sum(g.simple >= threshold),
            sum(g.chord >= threshold),
            "extra",
            sum((g.simple < threshold) & (g.chord >= threshold)),
            "median capped savings",
            np.median(g.first_s.clip(upper=512) - g.first_c.clip(upper=512)),
            "median margin",
            g.simple_max.median(),
            g.chord_max.median(),
        )


if __name__ == "__main__":
    main()
