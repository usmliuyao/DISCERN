"""Fig. 5: rank probe for the three models (ELAM 3-run mean, LeCaRDv2) and ELAM gains by query group."""
from paper_plot_style import *
PR, EF = load("order_probe.json"), load("exposure_facts.json")
fig, ax = plt.subplots(1, 3, figsize=(TW, 2.05), gridspec_kw={"width_ratios": [1, 1, 1.2], "wspace": 0.5})
arms = [("base", "base"), ("ID-only", "idonly"), ("DISCERN", "discern")]
w = 0.26
for p, (k, ylab, title) in enumerate([(K_CONFLICT, "share with the more popular case first", "conflict pairs"),
                                      (K_EQEXP, "share with the more relevant case first", "equal-popularity pairs")]):
    for j, (arm, c) in enumerate(arms):
        v = [probe(PR, ds, arm)[k] for ds in ("ELAM", "LeCaRDv2")]
        xs = [i + (j - 1) * w for i in range(2)]
        ax[p].bar(xs, v, w * 0.94, color=C[c], label=LAB[c] if p == 0 else None)
        labels(ax[p], xs, v, fs=5.8)
    ax[p].axhline(0.5, ls=(0, (3, 2)), lw=0.7, color="#333333")
    ax[p].set_xticks(range(2)); ax[p].set_xticklabels(["ELAM", "LeCaRDv2"]); ax[p].set_ylim(0, 0.92)
    ax[p].set_ylabel(ylab, fontsize=7)
    panel(ax[p], "ab"[p], title)
bins = EF["bins"]["DISCERN - base"]; order = ["2-4", "5-9", ">=10"]
xs = list(range(3))
d1 = [bins[b]["dR20"] for b in order]; d2 = [bins[b]["dMRR"] for b in order]
ax[2].bar([x - 0.19 for x in xs], d1, 0.36, color=C["discern"], label=r"$\Delta$R@20")
ax[2].bar([x + 0.19 for x in xs], d2, 0.36, color=LIGHT["discern"], label=r"$\Delta$MRR$_{\mathrm{mls}}$")
ax[2].axhline(0, lw=0.6, color="#333333")
lab = {"2-4": "2-4", "5-9": "5-9", ">=10": r"$\geq$10"}
ax[2].set_xticks(xs); ax[2].set_xticklabels([f"{lab[b]}\n$n$={bins[b]['n_queries']}" for b in order], fontsize=7)
ax[2].set_xlabel("largest popularity of the\nrelevant cases of a query", fontsize=7)
ax[2].set_ylabel(r"change against GEAR$^{*}$", fontsize=7)
ax[2].legend(loc="upper right", fontsize=7)
panel(ax[2], "c", "ELAM query groups")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.06), fontsize=7.5)
save(fig, "fig6_order_v2")
