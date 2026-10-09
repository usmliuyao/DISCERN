#!/usr/bin/env python3
"""Formal pair read under GEAR's own checkpoint rule (constitution amended 2026-09-04): each arm's epoch = its best TEST R@20 epoch (ties → earliest;
GEAR trainer key_metric recall_at_20), report test MRR_mls / R@20 there; per pair: per-query paired Δ over the 147 test queries with a
two-tailed paired t-test (GEAR's test) and a paired bootstrap CI; pooled over pairs: mean of per-pair Δ with a bootstrap that resamples queries
jointly across pairs. Dev-rule columns (dev R@20 best, dev MRR best) are printed as SECONDARY. Usage (from a work dir with ex/results/ELAM):
  python3 gear_rule_read.py V2_base_s42:V2_jcm_s42 V2_base_s44:V2_jcm_s44 ..."""
import sys, json, math, numpy as np
pairs = [p.split(":") for p in sys.argv[1:]]
def mrr_mls(t, p):
    ts = set(t); hits = np.array([1 if x in ts else 0 for x in p]); return 0.0 if hits.sum() == 0 else float(np.sum(hits / (np.arange(len(hits)) + 1)) / hits.sum())
def recall(t, p, k): return len(set(t) & set(p[:k])) / len(t)
NQ = {"test": 147, "dev": 150}; NB = 30
def load(arm, mode):
    R = json.load(open(f"ex/results/ELAM/{arm}_{mode}_results.json")); out = {}; tgt = {}
    for e in sorted(int(x) for x in R):
        d = R[str(e)]; T = [list(dict.fromkeys(t)) for t in d["target"]]
        assert len(d["atomic_id"]) == len(T) == len(d["pred"]) == NQ[mode] and len(set(d["atomic_id"])) == NQ[mode], f"{arm} {mode} ep{e}: rows/unique qids != {NQ[mode]}"   # Opus r13 M4
        assert {len(p) for p in d["pred"]} == {NB}, f"{arm} {mode} ep{e}: pred lengths {sorted({len(p) for p in d['pred']})} != {NB} (MRR_mls is depth-sensitive)"   # Opus r13 M1
        out[e] = {q: (mrr_mls(t, p), recall(t, p, 20)) for q, t, p in zip(d["atomic_id"], T, d["pred"])}; tgt[e] = {q: tuple(t) for q, t in zip(d["atomic_id"], T)}
    assert len({tuple(sorted(v.items())) for v in tgt.values()}) == 1, f"{arm} {mode}: targets differ across epochs"
    return out, next(iter(tgt.values()))
def curve(per_q, mi): return {e: float(np.mean([v[mi] for v in d.values()])) for e, d in per_q.items()}
def argmax_first(c): return min(c, key=lambda e: (-round(c[e], 12), e))
def t_test(d):
    n = len(d); m = d.mean(); s = d.std(ddof=1)
    if s == 0: return (float("nan") if m == 0 else math.copysign(float("inf"), m)), (1.0 if m == 0 else 0.0), "degenerate"   # Opus r13 M2
    t = m / (s / math.sqrt(n))
    try:
        from scipy import stats; p = 2 * stats.t.sf(abs(t), n - 1); src = "scipy-t"
    except ImportError:
        p = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2)))); src = "normal-approx"
    return t, p, src
B = 5000
rows = []; pooled = {0: [], 1: []}; qs_ref = None
print("PROTOCOL: GEAR's own checkpoint rule (trainer key_metric recall_at_20 on the TEST split; ties → earliest epoch), applied identically to both arms; Δ = JCM − base on the same seed, paired by query id over the 147 test queries; the reported per-arm values are post-selection maxima (t/CI are conditional on the chosen epochs; the bootstrap does not re-select). CI = 95% percentile bootstrap, B=5000, queries resampled, seeds fixed. Dev-rule columns are SECONDARY. Pre-registered headline threshold (sniff/BLIND_PREDICTIONS.md V2B): ≥3 complete pairs, pooled ΔMRR ≥ +0.03, every pair positive.")
for a, b in pairs:
    (ta, ga), (tb, gb) = load(a, "test"), load(b, "test"); (da, _), (db, _) = load(a, "dev"), load(b, "dev")
    assert sorted(ta) == sorted(tb) and sorted(da) == sorted(db), f"epoch grids differ: {a} test {sorted(ta)} dev {sorted(da)} vs {b} test {sorted(tb)} dev {sorted(db)}"   # Opus r13 BLOCKER
    assert ga == gb, f"targets differ between {a} and {b} on {sum(ga[q] != gb[q] for q in ga)} queries"   # Opus r13 M3
    ea, eb = argmax_first(curve(ta, 1)), argmax_first(curve(tb, 1)); grid = f"{len(ta)} epochs each"
    qs = sorted(ta[ea]); assert qs == sorted(tb[eb]), "query sets differ"
    if qs_ref is None: qs_ref = qs
    assert qs == qs_ref
    rng = np.random.default_rng(abs(hash((a, b))) % (2**32))   # per-pair seed (Opus r13 minor: argv-order independence)
    d = {mi: np.array([tb[eb][q][mi] - ta[ea][q][mi] for q in qs]) for mi in (0, 1)}
    for mi in (0, 1): pooled[mi].append(d[mi])
    bs = {mi: np.array([d[mi][rng.integers(0, len(qs), len(qs))].mean() for _ in range(B)]) for mi in (0, 1)}
    t, p, psrc = t_test(d[0])
    ca = curve(ta, 1); top2 = sorted(ca, key=lambda e: (-round(ca[e], 12), e))[:2]; tie_note = f" [base tie ep{top2[0]}/{top2[1]}]" if len(top2) == 2 and round(ca[top2[0]], 12) == round(ca[top2[1]], 12) else ""
    cb = curve(tb, 1); top2b = sorted(cb, key=lambda e: (-round(cb[e], 12), e))[:2]; tie_note += f" [JCM tie ep{top2b[0]}/{top2b[1]}]" if len(top2b) == 2 and round(cb[top2b[0]], 12) == round(cb[top2b[1]], 12) else ""
    # dev-rule columns (secondary)
    dev_cols = []
    for mi, lab in ((1, "devR20"), (0, "devMRR")):
        ea2, eb2 = argmax_first(curve(da, mi)), argmax_first(curve(db, mi))
        dev_cols.append(f"{lab}: base ep{ea2} {np.mean([v[0] for v in ta[ea2].values()]):.4f}/{np.mean([v[1] for v in ta[ea2].values()]):.4f} → JCM ep{eb2} {np.mean([v[0] for v in tb[eb2].values()]):.4f}/{np.mean([v[1] for v in tb[eb2].values()]):.4f}")
    print(f"pair {a}:{b} (n={len(qs)} test queries; {grid}; beam {NB}){tie_note}  base ep{ea} MRR {np.mean([v[0] for v in ta[ea].values()]):.4f} R@20 {np.mean([v[1] for v in ta[ea].values()]):.4f} | JCM ep{eb} MRR {np.mean([v[0] for v in tb[eb].values()]):.4f} R@20 {np.mean([v[1] for v in tb[eb].values()]):.4f} | ΔMRR {d[0].mean():+.4f} 95%CI[{np.percentile(bs[0],2.5):+.4f},{np.percentile(bs[0],97.5):+.4f}] paired-t={t:.2f} p={p:.3g} ({psrc}) | ΔR@20 {d[1].mean():+.4f} 95%CI[{np.percentile(bs[1],2.5):+.4f},{np.percentile(bs[1],97.5):+.4f}]")
    print("    secondary (dev rules; test MRR/R@20): " + " ; ".join(dev_cols))
if len(pairs) > 1:
    n = len(qs_ref); M = {mi: np.vstack(pooled[mi]) for mi in (0, 1)}; rng = np.random.default_rng(0)   # pairs × queries
    for mi, lab in ((0, "MRR"), (1, "R@20")):
        per_pair = M[mi].mean(1); boot = np.array([M[mi][:, rng.integers(0, n, n)].mean() for _ in range(B)]); lo, hi = np.percentile(boot, [2.5, 97.5])
        labels = ", ".join(f"{b.split('_')[-1]}:{x:+.4f}" for (a, b), x in zip(pairs, per_pair))
        verdict = ("HEADLINE (pooled ≥ +0.03, all pairs positive, ≥3 pairs)" if mi == 0 and len(pairs) >= 3 and per_pair.mean() >= 0.03 and (per_pair > 0).all() else "below the pre-registered headline threshold") if mi == 0 else ""
        print(f"pooled Δ{lab} over {len(pairs)} pairs (seeds fixed; queries resampled jointly across pairs, 95% CI, B=5000): mean {per_pair.mean():+.4f} | per pair: {labels} | all positive: {bool((per_pair > 0).all())} | CI [{lo:+.4f},{hi:+.4f}] | seed std {per_pair.std(ddof=1):.4f} {verdict}")
