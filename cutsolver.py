from scipy.optimize import milp, Bounds, LinearConstraint
import numpy as np, pandas as pd, time

rng = np.random.default_rng(1158)
data = []
for p in [6, 10, 14, 18, 24, 48]:
    for i in range(6):
        edges = list(zip(*np.triu_indices(p, 1)))
        edges = [edges[j] for j in rng.choice(len(edges), 2 * p, replace=False)]
        mat = np.zeros((4 * p, 3 * p))
        for j, (u, v) in enumerate(edges):
            mat[j, [u, v, p + j]] = [-1, -1, 1]
            mat[2 * p + j, [u, v, p + j]] = 1
        start = time.perf_counter()
        r = milp(
            np.r_[np.zeros(p), -np.ones(2 * p)],
            integrality=np.r_[np.ones(p), np.zeros(2 * p)],
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(mat, -np.inf, np.repeat([0.0, 2.0], 2 * p)),
            options={"time_limit": 2, "mip_rel_gap": 0},
        )
        data.append([p, i, r.status, -r.fun, time.perf_counter() - start])
a = pd.DataFrame(data, columns="p i status cut sec".split())
a.to_csv("cut.csv", index=False)
print(a.groupby("p").agg({"status": "sum", "sec": "median"}))
