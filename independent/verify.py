from compare_rules import *
from itertools import product

rng = np.random.default_rng(810)
# Compare against a direct definition across all masks on small cases.
for n in [1, 4, 32, 512]:
    for p in [1, 3, 7]:
        J = np.array(list(product([0.0, 1.0], repeat=p)))
        for _ in range(4):
            z = rng.uniform(-0.1, 0.1, (n, p + 1))
            x, y = path(z, 0.01)
            for j, s in enumerate([1, -1]):
                v = s * (z[:, :1] + z[:, 1:] @ J.T)
                logs = np.log1p(0.99 / 1.01 * (v - 0.01))
                assert np.allclose(logs.min(1).cumsum(), x[j])
                l = v.min(1, keepdims=True)
                u = v.max(1, keepdims=True)
                chord = logs.min(1, keepdims=True) + (v - l) * np.ptp(logs, axis=1)[
                    :, None
                ] / (u - l)
                assert np.allclose(chord.cumsum(0).min(1), y[j])
                assert (logs.cumsum(0).min(1) + 1e-10 >= y[j]).all()
print("96 path comparisons passed")
for f in Path(".").glob("*.npz"):
    if f.stem.startswith("paths"):
        continue
    data = np.load(f)["values"]
    assert data.shape == (2, 2, 512, 20 if f.stem.startswith("HAR") else 15)
    assert np.isfinite(data).all()
    for d in data:
        z = d[0, :, :-1]
        assert np.min(extremes(z)[0]) >= -1 and np.max(extremes(z)[1]) <= 1
print("Checked all saved arrays")
