from stronger import *

z = np.zeros((200, 3))
assert decide(z, 1)[0] == -1 and decide(z[:, :1], 0, 0)[0] == 0
z[:, 0] = 0.2
assert decide(z, 2)[0] == 1 and decide(z, 2, cap=0)[0] == 0
r = np.random.default_rng(123)
for n in [1, 4, 32, 128]:
    for p in [1, 3, 6, 9]:
        x = r.uniform(-0.4, 0.4, (n, p + 1)) / p
        a = bound(x, 0.01, "simple")[0]
        b, w, j = bound(x, 0.01, "chord")
        e = exhaustive(x)
        assert a <= b + EPS and b <= e + EPS and e <= w + EPS
        for t in [e - 0.01, e + 0.01]:
            assert staged(x, t)[0] == np.sign(e - t)
for n in range(1, 201):
    assert decide(z[:n], 2)[0] == int(np.sign(n * np.log1p(0.99 * 0.19 / 1.01) - 2))
print("tests passed")
