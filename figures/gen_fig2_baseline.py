"""Fig. 2: rank probe of the baseline (ELAM 3-run mean, LeCaRDv2) and LeCaRDv2 top-20 share by exposure."""
from paper_plot_style import *
PR, FA = load("order_probe.json"), load("data_facts.json")
fig, ax = plt.subplots(1, 2, figsize=(TW, 1.95), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.3})
keys = [(K_CONFLICT, "conflict\npopular first"), (K_EQGRADE, "equal grade\npopular first"),
        (K_EQEXP, "equal popularity\nrelevant first")]
w = 0.36
for j, ds in enumerate(["ELAM", "LeCaRDv2"]):
    v = [probe(PR, ds, "base")[k] for k, _ in keys]
    xs = [i + (j - 0.5) * w for i in range(3)]
    ax[0].bar(xs, v, w * 0.94, color=DS[ds], label=ds)
    labels(ax[0], xs, v)
ax[0].axhline(0.5, ls=(0, (3, 2)), lw=0.7, color="#333333")
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([l for _, l in keys], fontsize=7)
ax[0].set_ylim(0, 0.9); ax[0].set_ylabel("share of pairs"); ax[0].set_xlim(-0.55, 2.55)
ax[0].legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.13), fontsize=7)
panel(ax[0], "a", "rank probe")
b = FA["LeCaRDv2"]["baseline_R20_by_exposure"]["bins"]
order = ["0", "1-2", "3-5", ">=6"]
vals = [b[k]["rate"] for k in order]
ax[1].bar(range(4), vals, 0.6, color=DS["LeCaRDv2"])
labels(ax[1], range(4), vals, dy=0.02)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([f"0\n$n$={b['0']['n']}", f"1-2\n$n$={b['1-2']['n']}",
                                                     f"3-5\n$n$={b['3-5']['n']}", f"$\\geq$6\n$n$={b['>=6']['n']}"], fontsize=7)
ax[1].set_ylim(0, 1.12); ax[1].set_xlabel("popularity of the\nrelevant case"); ax[1].set_ylabel("share in the top 20")
panel(ax[1], "b", "LeCaRDv2 top 20")
save(fig, "fig4_baseline_v2")
