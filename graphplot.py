import matplotlib.pyplot as plt, pandas as pd, numpy as np

d = pd.read_csv("graph.csv")
fig, ax = plt.subplots(1, 2, figsize=(7, 2.65), layout="constrained")
for mode, c, lab, m in [
    ("simple", "#963716", "Separate minima", "s"),
    ("chord", "#105878", "Common chord", "o"),
]:
    x = d[d["mode"] == mode].groupby("p")
    for a, y in zip(ax, [x.nodes.median(), x.outcome.apply(lambda v: sum(v == 0))]):
        a.plot(range(6), y, color=c, marker=m, label=lab)
        a.set_xticks(range(6), y.index)
        a.set_xlabel("Groups")
        a.spines[["right", "top"]].set_visible(False)
ax[0].set_yscale("log")
ax[0].set_title("Median nodes visited", fontsize=11)
ax[1].set_title("Unresolved out of 12", fontsize=11)
ax[1].legend(frameon=False, fontsize=8, loc="upper left")
for k in ["pdf", "png"]:
    fig.savefig("cutplot." + k, dpi=450)
