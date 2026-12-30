from results import *

rng = np.random.default_rng(30261)
z = np.stack([calc(n)[0][:100] for n in names])
fixed = lambda x: x[..., 0] + x[..., 1:].clip(max=0).sum(-1)
counts = (
    np.vstack(
        [
            rng.multinomial(10, [0.1] * 10, size=(1000, 10)).reshape(1000, 100)
            for _ in range(10)
        ]
    )
    / 100
)
v = fixed((counts @ z.transpose(1, 0, 2).reshape(100, -1)).reshape(-1, 7, 50))
u = counts @ fixed(z).T


def top(a, k):
    return np.sort((-a).argsort(1)[:, :k], 1)


r = pd.DataFrame(
    {
        "fixed": np.array(names)[v.argmax(1)],
        "simple": np.array(names)[u.argmax(1)],
        "gap": v[:, 6] - v[:, 3],
    }
)
for k in [1, 2, 3]:
    r[str(k)] = (top(u, k) != top(v, k)).any(1)
    print(
        k,
        r[str(k)].sum(),
        (top(v, k) == top(fixed(z.mean(1))[None, :], k)).all(1).sum(),
    )
print(np.quantile(r.gap, [0.025, 0.5, 0.975]))
r.to_csv("bootstrap.csv", index=False)
