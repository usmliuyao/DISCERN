"""Shared style for every data figure of the DISCERN paper (paper-figure skill, 2026-10-01).
Matches the paper body (Computer Modern, sn-jnl \\textwidth = 372pt = 5.15in). Colour = model, fixed across figures."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "mathtext.fontset": "custom", "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica:italic", "mathtext.bf": "Helvetica:bold",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "legend.handlelength": 1.2, "legend.columnspacing": 1.2,
    "pdf.fonttype": 42, "patch.linewidth": 0, "patch.edgecolor": "none", "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
TW = 5.15                       # \textwidth in inches
D = "../data/"
OUT = "../"
# colour = model, identical in every figure; luminance differs so the three survive grey-scale printing
C = {"base": "#8c96a3", "idonly": "#e07a5f", "discern": "#24528c"}   # unified paper palette 2026-10-02: slate / coral / blue (same as Fig. 1 and Fig. 3)
LAB = {"base": r"GEAR$^{*}$", "idonly": "DISCERN w/o similarity", "discern": "DISCERN"}
EDGE = "#4d4d4d"
DS = {"ELAM": "#2f7a72", "LeCaRDv2": "#8cc5bd"}   # one teal hue, two shades: datasets never clash with model colours   # dataset colours, used only where one model is shown (Fig. 2)
GREEN = "#2e7d4f"
EXPO = "#c9a227"                # exposure (training frequency): ochre, the same in Fig. 1 and Fig. 5               # relevant case
RED = "#b03a2e"                 # violated requirement
EXP_NORM = colors.Normalize(vmin=0, vmax=14)
_greys = matplotlib.colormaps["Greys"]
EXP_CMAP = colors.LinearSegmentedColormap.from_list("exp", [_greys(0.03), _greys(0.45)])   # exposure: light greys, black text stays readable

def load(name):
    return json.load(open(D + name))

def panel(ax, letter, title="", x=-0.02, y=1.04):
    """panel label in one form for every figure: (a) title"""
    ax.text(x, y, f"({letter}) {title}".strip(), transform=ax.transAxes, fontsize=8, va="bottom", ha="left")

def labels(ax, xs, vals, dy=0.012, fs=6.5, fmt=None):
    for x, y in zip(xs, vals):
        ax.text(x, y + (dy if y >= 0 else -dy), (fmt or v2)(y), ha="center", va="bottom" if y >= 0 else "top", fontsize=fs, color="#333333")

LIGHT = {"discern": "#9fb4d3"}  # light tint of DISCERN blue for a second series of the same model
GREEN_BG = "#e4f1e8"

def save(fig, name):
    fig.savefig(OUT + name + ".pdf"); plt.close(fig); print("saved", name)

def probe(PR, dataset, arm):
    """arm in base / ID-only / DISCERN; ELAM = mean of three runs."""
    if dataset == "ELAM":
        return PR[f"ELAM_mean_3_seeds_{arm}"]
    return [x for x in PR["arms"] if x["dataset"] == "LeCaRDv2" and x["arm"].startswith(arm)][0]

K_CONFLICT = "conflict_exposure_first_same_judgment"
K_EQGRADE = "exposure_equal_relevance_same_judgment"
K_EQEXP = "relevance_equal_exposure_same_judgment"

def v2(x):
    """value label without the leading zero, as in many IR papers: 0.73 -> .73"""
    s = f"{x:.2f}"
    return s[1:] if s.startswith("0.") else ("-" + s[2:] if s.startswith("-0.") else s)
