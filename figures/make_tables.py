#!/usr/bin/env python3
"""Render the paper's tables from figures/data/*.json into figures/tables/*.tex (booktabs, llncs width). Run from figures/scripts."""
import json, os
from decimal import Decimal, ROUND_HALF_UP
def rnd(x,n): return str(Decimal(str(x)).quantize(Decimal("1."+"0"*n), rounding=ROUND_HALF_UP))
D = "../data/"; O = "../tables/"; os.makedirs(O, exist_ok=True)
def f4(x): return "--" if x is None else rnd(x,4)
def f3(x): return "--" if x is None else rnd(x,3)
def sd(x): return ("+" if x>=0 else "$-$")+rnd(abs(x),3)
def tex(s):
    if "s_ID + w·content (w = 1.253)" in s: return s.replace("s_ID + w·content (w = 1.253)","$s_{\\mathrm{ID}}+w\\cdot\\mathrm{content}$ ($w=1.253$)")
    return s.replace("_","\\_").replace("−","$-$").replace("·","$\\cdot$").replace("≥","$\\geq$")
def ci(c): return f"[{sd(c[0])}, {sd(c[1])}]"
# ---------- Table 1 ----------
t = json.load(open(D + "table1_main.json"))
rows = [(r[0], r[1:], "pub") for r in t["blocks"]["published"]] + [(r[0], r[1:], "ours") for r in t["blocks"]["paired_reproduction"]]
ncol = 10
best = []; second = []
for j in range(ncol):
    vals = sorted({r[1][j] for r in rows}, reverse=True); best.append(vals[0]); second.append(vals[1] if len(vals) > 1 else None)
def cell(v, j):
    s = f4(v)
    if v == best[j]: return r"\textbf{" + s + "}"
    if v == second[j]: return r"\underline{" + s + "}"
    return s
L = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\caption{Main comparison on ELAM and LeCaRDv2 on the released data, released evaluation (R@$k$ and MRR$_{\mathrm{mls}}$). Published rows are the baseline paper's 10-run means as printed; the two \emph{ours} rows are 3-seed means (ELAM) and one run (LeCaRDv2) under the capped recipe of Sect.~\ref{sec:setup}, and only these two rows are paired. Best per column in bold, second underlined. BM25 anchors on the released data and on DISCERN's own candidates: Table~\ref{tab:lecard-controls}.}",
     r"\label{tab:main}", r"\resizebox{\textwidth}{!}{\begin{tabular}{l" + "r" * ncol + "}", r"\toprule",
     r"& \multicolumn{5}{c}{ELAM} & \multicolumn{5}{c}{LeCaRDv2} \\ \cmidrule(lr){2-6}\cmidrule(lr){7-11}",
     r"Model & R@1 & R@5 & R@10 & R@20 & MRR$_{\mathrm{mls}}$ & R@1 & R@5 & R@10 & R@20 & MRR$_{\mathrm{mls}}$ \\ \midrule"]
for i, (name, vals, kind) in enumerate(rows):
    if kind == "ours" and rows[i - 1][2] == "pub": L.append(r"\midrule")
    L.append(name.replace("&", r"\&") + " & " + " & ".join(cell(v, j) for j, v in enumerate(vals)) + r" \\")
L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
open(O + "table1.tex", "w").write("\n".join(L) + "\n")
# ---------- Table 2 ----------
t = json.load(open(D + "table2_ablation.json"))
def signs(ps): return "".join("+" if p > 0 else "$-$" for p in ps)
L = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
     r"\caption{What carries the ELAM gain ($\Delta$MRR$_{\mathrm{mls}}$, three seeds pooled; 95\% query-bootstrap intervals conditional on the seeds and the selected checkpoints; per-seed signs). Panel A: each arm against the reproduced baseline. Panel B: the planned contrasts; both reuse the same three DISCERN runs and are not independent. Panel C: one-seed component ablation (seed 42); every interval includes zero. For the decode control, the full-budget reading (its stopped hash-0 seed-45 launch run to 10 epochs) and the pre-registered relaunch reading are separate rows. Seed-level $t$ interval for DISCERN vs.\ baseline: $[-0.021, +0.079]$.}",
     r"\label{tab:ablation}", r"\resizebox{\textwidth}{!}{\begin{tabular}{p{7.4cm}rcl}", r"\toprule",
     r"Arm / contrast & $\Delta$MRR$_{\mathrm{mls}}$ & 95\% CI & seeds \\ \midrule", r"\multicolumn{4}{l}{\emph{A. Arm $-$ reproduced baseline}} \\"]
for a in t["panelA_arm_vs_reproduced_baseline"]:
    lab = tex(a["arm"]) + (" (full-budget reading)" if "alt_reading" in a else "")
    L.append(f"{lab} & {sd(a['delta'])} & {ci(a['ci'])} & {signs(a['per_seed'])} \\\\")
    if "alt_reading" in a:
        r = a["alt_reading"]; L.append(f"\\quad {tex(a['arm'])} (relaunch reading) & {sd(r['delta'])} & {ci(r['ci'])} & {signs(r['per_seed'])} \\\\")
L.append(r"\midrule \multicolumn{4}{l}{\emph{B. Planned contrasts (non-independent)}} \\")
for c in t["panelB_planned_contrasts"]:
    lab = tex(c["contrast"]) + (" (full-budget reading)" if "alt_reading" in c else "")
    L.append(f"{lab} & {sd(c['delta'])} & {ci(c['ci'])} & {signs(c['per_seed']) if 'per_seed' in c else 'n/a'} \\\\")
    if "alt_reading" in c:
        r = c["alt_reading"]; L.append(f"\\quad {tex(c['contrast'])} (relaunch reading) & {sd(r['delta'])} & {ci(r['ci'])} & {signs(r['per_seed']) if 'per_seed' in r else 'n/a'} \\\\")
L.append(r"\midrule \multicolumn{4}{l}{\emph{C. One-seed component ablation (seed 42)}} \\")
for c in t["panelC_one_seed_component_ablation_seed42"]:
    L.append(f"{tex(c['variant'])} & {sd(c['delta'])} & {ci(c['ci'])} & n/a \\\\")
L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
open(O + "table2.tex", "w").write("\n".join(L) + "\n")
# ---------- Table 3 ----------
t = json.load(open(D + "table3_lecard_controls.json"))
L = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
     r"\caption{Inside the candidate set on LeCaRDv2 (54 test queries; fixed deterministic instrument). Block~1 re-orders the same 30 candidates of the DISCERN checkpoint (R@30 = cap 0.478), so differences are ordering only. Block~2 gives the other checkpoints on their own candidates with their caps. Block~3 is the full pool, where the printed BM25 row of the baseline paper is shown beside our reading on the released data (the printed values are not reproducible from the release). Blocks 1--2 use the deterministic re-evaluation instrument of Sect.~\ref{sec:setup}; Table~\ref{tab:main} uses the released evaluation.}",
     r"\label{tab:lecard-controls}", r"\resizebox{\textwidth}{!}{\begin{tabular}{p{7.4cm}rrrrr}", r"\toprule", r"Ordering & R@1 & R@5 & R@10 & R@20 & MRR$_{\mathrm{mls}}$ \\ \midrule",
     r"\multicolumn{6}{l}{\emph{1. DISCERN checkpoint, its own 30 candidates (cap 0.478)}} \\"]
for r in t["block1_content_aware_checkpoint_candidates"]["rows"]: L.append(tex(r[0]) + " & " + " & ".join(f3(v) for v in r[1:]) + r" \\")
L.append(r"\midrule \multicolumn{6}{l}{\emph{2. Other checkpoints, their own candidates (same fixed instrument)}} \\")
for r in t["block2_other_checkpoints_own_candidates"]["rows"]: L.append(tex(r[0]) + " & " + " & ".join(f3(v) for v in r[1:]) + r" \\")
L.append(r"\midrule \multicolumn{6}{l}{\emph{3. Full pool (1,390 cases)}} \\")
for r in t["block3_full_pool"]["rows"]: L.append(tex(r[0]) + " & " + " & ".join(f3(v) for v in r[1:]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
open(O + "table3.tex", "w").write("\n".join(L) + "\n")
# ---------- A1 ----------
t = json.load(open(D + "table_A1_per_seed.json"))
L = [r"\begin{table}[!ht]", r"\centering\scriptsize\setlength{\tabcolsep}{2.6pt}",
     r"\caption{Per-seed ELAM readings at the epoch selected by the released rule (best test R@20). Control arms: MRR$_{\mathrm{mls}}$ and R@20 only; the decode control's seed 45 is given under both readings.}",
     r"\label{tab:perseed}", r"\begin{tabular}{@{}p{4.6cm}rrrrrrr@{}}", r"\toprule",
     r"Arm & seed & ep & R@1 & R@5 & R@10 & R@20 & MRR$_{\mathrm{mls}}$ \\ \midrule"]
for arm, rs in t["arms"].items():
    for k, r in enumerate(rs):
        L.append((tex(arm) if k == 0 else "") + f" & {r[0]} & {r[1]} & " + " & ".join(f4(v) for v in r[2:7]) + " \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(O + "tableA1.tex", "w").write("\n".join(L) + "\n")
open(O + "tableA1b.tex", "w").write("")
# ---------- A2 ----------
t = json.load(open(D + "table_A2_conventional.json"))
L = [r"\begin{table}[H]", r"\centering\scriptsize\setlength{\tabcolsep}{3pt}",
     r"\caption{Conventional ordering metrics from the stored predictions at the GEAR-rule epochs (ELAM: 3-seed means with pooled paired $\Delta$ and 95\% CI against the reproduced baseline; LeCaRDv2: one run, PID level). On ELAM the ID-only version is at least as good as DISCERN on every conventional metric; only the ID-only first-hit MRR interval excludes zero.}",
     r"\label{tab:conventional}", r"\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrr}", r"\toprule", r"ELAM (3 seeds) & MRR$_{\mathrm{mls}}$ & R@20 & MRR & MAP@30 & nDCG@20 \\ \midrule"]
for arm, v in t["ELAM_3seed_means"].items(): L.append(arm + " & " + " & ".join(f3(x) for x in v) + r" \\")
L.append(r"\midrule")
for arm, d in t["ELAM_pooled_delta_vs_baseline"].items():
    L.append(f"$\\Delta$ {arm} & -- & -- & {sd(d['first_hit_MRR'][0])} {ci(d['first_hit_MRR'][1])} & {sd(d['MAP30'][0])} {ci(d['MAP30'][1])} & {sd(d['nDCG20'][0])} {ci(d['nDCG20'][1])} \\\\")
L += [r"\midrule", r"LeCaRDv2 (one run) & MRR$_{\mathrm{mls}}$ & R@20 & MRR & MAP@30 & nDCG@20 \\ \midrule"]
lc = t["LeCaRDv2_one_run"]
for arm, v in lc.items():
    if arm == "columns": continue
    L.append(arm + f" & {f3(v[5])} & {f3(v[3])} & {f3(v[6])} & {f3(v[7])} & {f3(v[8])} \\\\")
L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
open(O + "tableA2.tex", "w").write("\n".join(L) + "\n")
# ---------- A3 ----------
t = json.load(open(D + "table_A3_launches.json"))
L = [r"\begin{table}[!ht]", r"\centering\scriptsize\setlength{\tabcolsep}{4pt}",
     r"\caption{Launch and hash-seed disclosure. Early-stop-and-relaunch rule for the control arms: development R@20 $<$ 0.10 at epoch 4 stops the launch, and the seed is relaunched with the next \texttt{PYTHONHASHSEED} (which re-rolls the released, hash-dependent data preparation); the DISCERN runs had no such rule. Reported means are conditional on the launches that completed.}",
     r"\label{tab:launches}", r"\begin{tabular}{lllrr}", r"\toprule", r"Arm & seeds & hash seed & launches & stopped \\ \midrule"]
for a in t["arms"]:
    L.append(f"{a['arm']} & {','.join(map(str, a['seeds']))} & {a['hash_seed']} & {a['launches']} & {a['stalls']} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(O + "tableA3.tex", "w").write("\n".join(L) + "\n")
print("tables written:", sorted(os.listdir(O)))
