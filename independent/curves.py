from compare_rules import *
import matplotlib.pyplot as plt

d = pd.read_csv("repeats.csv")
f, axes = plt.subplots(1, 2, figsize=(7.4, 3.15), layout="constrained")
colors = ["#915327", "#136467"]
ax = axes[0]
for j, method in enumerate(["Simple", "Chord"]):
    for k, x in enumerate(np.load("HAR09.npz")["values"]):
        line = path(x[0, :, :-1], 0.02)[j][0]
        ax.plot(
            np.arange(1, 513),
            line,
            color=colors[j],
            lw=1.2,
            ls="-" if k == 0 else "--",
            label=method if not k else None,
        )
ax.axhline(threshold, color=".25", lw=1, ls=":")
ax.set(
    xlim=(0, 520),
    ylim=(-1, 8),
    xlabel="Paired training runs",
    ylabel="Lower bound on log evidence",
    title="A   Two initial series",
)
ax.legend(frameon=False, loc="lower right", fontsize=9)
ax = axes[1]
g = d[(d["index"] > 2) & (d.probe == 0) & (d.margin == 0.02)].sort_values("chord_max")
for j, (_, v) in enumerate(g.iterrows()):
    ax.plot([v.simple_max, v.chord_max], [j] * 2, color="#9da4a9", lw=0.9)
    for k, val in enumerate([v.simple_max, v.chord_max]):
        ax.scatter(val, j, color=colors[k], s=13, marker="o" if k else "s", zorder=3)
ax.axvline(0.02, c=".25", ls=":", lw=1)
ax.set(yticks=[], xlabel="Largest supported margin", title="B   Twenty further series")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.title.set_fontsize(10)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(9)
    ax.yaxis.label.set_fontsize(9)
for e in ["png", "pdf"]:
    f.savefig("../independent_test." + e, dpi=450)
