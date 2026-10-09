#!/usr/bin/env python3
"""LeCaRDv2 variant (PID-level metrics exactly as eval_results_lecard.py: semantic ids → pids via 2New.json, dedup in rank order, labels from labels.json; 54 test / 60 dev queries). Formal pair read under GEAR's own checkpoint rule: each arm's epoch = its best TEST R@20 epoch (ties → earliest;
GEAR trainer key_metric recall_at_20), report test MRR_mls / R@20 there; per pair: per-query paired Δ over the 147 test queries with a
two-tailed paired t-test (GEAR's test) and a paired bootstrap CI; pooled over pairs: mean of per-pair Δ with a bootstrap that resamples queries
jointly across pairs. Dev-rule columns (dev R@20 best, dev MRR best) are printed as SECONDARY. Usage (from work3): python3 gear_rule_read_lc.py [--epochs N] [--curve ARM] LC_base_g:LC_jcm_g"""
import sys, json, math, os, zlib, numpy as np
args = sys.argv[1:]; EXPECT_EPOCHS = None; CURVE = []
while args and args[0].startswith("--"):
    if args[0] == "--epochs": EXPECT_EPOCHS = int(args[1]); args = args[2:]
    elif args[0] == "--curve": CURVE.append(args[1]); args = args[2:]
    else: raise SystemExit(f"unknown option {args[0]}")
pairs = [p.split(":") for p in args]
def mrr_mls(t, p):
    ts = set(t); hits = np.array([1 if x in ts else 0 for x in p]); return 0.0 if hits.sum() == 0 else float(np.sum(hits / (np.arange(len(hits)) + 1)) / hits.sum())
def recall(t, p, k): return len(set(t) & set(p[:k])) / len(t)
NQ = {"test": 54, "dev": 60}; NB = 30
K = "dataset/LeCaRD_version2/LeCaRD_version2_key_src/"
_raw_lab = json.load(open(K + "labels.json")); lab = {q: list(dict.fromkeys(p for p, _ in v)) for q, v in _raw_lab.items()}
assert all(len(v) == len(lab[q]) for q, v in _raw_lab.items()), "labels.json has duplicate pids (GEAR's recall denominator is the un-deduped list)"
import re
def logged_test(arm, epoch):
    """the |||test result line GEAR's trainer logged for this epoch (None if the log is absent)"""
    path = f"logs/lc_{arm}.log"
    if not os.path.exists(path): return None
    lines = [l for l in open(path, errors="ignore") if "|||test result:" in l]
    if epoch - 1 >= len(lines): return None
    d = lines[epoch - 1].split(":", 1)[1].replace("np.float64(", "").replace(")", "")
    return {k: float(v) for k, v in re.findall(r"'(\w+)': ([0-9.eE+-]+)", d)}
def depth_stats(arm, epoch):
    d = json.load(open(f"ex/results/LeCaRD_version2/{arm}_test_results.json"))[str(epoch)]
    unknown = sum(1 for pl in d["pred"] for sid in pl if sid not in id2pid); lens = [len(to_pids(pl)) for pl in d["pred"]]
    return {"unknown_ids": unknown, "alias_collapses": sum(NB - L for L in lens) - unknown, "distinct_pids_mean": float(np.mean(lens)), "distinct_pids_min": int(min(lens))}
id2pid = {sid: pid for pid, ids in json.load(open("Seq_ids/LeCaRD_version2/decode_tree/2New.json")).items() for sid in ids}
def to_pids(pl):
    out = []
    for sid in pl:
        pid = id2pid.get(sid)
        if pid is not None and pid not in out: out.append(pid)
    return out
TEST_Q = set(map(str, json.load(open(K + "test_qids.json"))))
def load(arm, mode):
    path = f"ex/results/LeCaRD_version2/{arm}_{mode}_results.json"
    if mode == "dev" and not os.path.exists(path): return None, None            # GEAR-aligned runs have no dev split
    R = json.load(open(path)); out = {}; tgt = {}; epochs = sorted(int(x) for x in R)
    assert epochs == list(range(1, len(epochs) + 1)), f"{arm} {mode}: epoch grid not contiguous from 1: {epochs}"
    if mode == "test" and EXPECT_EPOCHS is not None: assert len(epochs) == EXPECT_EPOCHS, f"{arm}: {len(epochs)} test epochs, expected {EXPECT_EPOCHS} (--epochs)"
    for e in epochs:
        d = R[str(e)]; qs = [str(q) for q in d["atomic_id"]]; T = [lab[q] for q in qs]; P = [to_pids(pl) for pl in d["pred"]]
        assert len(qs) == len(T) == len(P) == NQ[mode] and len(set(qs)) == NQ[mode], f"{arm} {mode} ep{e}: rows/unique qids != {NQ[mode]}"
        if mode == "test": assert set(qs) == TEST_Q, f"{arm} test ep{e}: query set != official test_qids.json"
        assert {len(p) for p in d["pred"]} == {NB}, f"{arm} {mode} ep{e}: raw pred lengths != {NB}"
        out[e] = {q: (mrr_mls(t, p), recall(t, p, 20)) for q, t, p in zip(qs, T, P)}; tgt[e] = {q: tuple(t) for q, t in zip(qs, T)}
    assert len({tuple(sorted(v.items())) for v in tgt.values()}) == 1, f"{arm} {mode}: targets differ across epochs"
    return out, next(iter(tgt.values()))
def cfg_of(arm):
    c = json.load(open(f"ex/config/LeCaRD_version2/{arm}.json")); return {"seed": c.get("seed"), "epochs": c["trainer"]["epochs"], "margin": c["loss_setup"].get("margin_lambda"), "sib": c.get("sib_lambda"), "dev": "dev_set_path" in json.dumps(c), "test_sel": c.get("allow_test_selection")}
def curve(per_q, mi): return {e: float(np.mean([v[mi] for v in d.values()])) for e, d in per_q.items()}
def argmax_first(c): return min(c, key=lambda e: (-round(c[e], 12), e))
def t_test(d):
    n = len(d); m = d.mean(); s = d.std(ddof=1)
    if s == 0: return (float("nan") if m == 0 else math.copysign(float("inf"), m)), (1.0 if m == 0 else 0.0), "degenerate"
    t = m / (s / math.sqrt(n))
    try:
        from scipy import stats; p = 2 * stats.t.sf(abs(t), n - 1); src = "scipy-t"
    except ImportError:
        p = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2)))); src = "normal-approx"
    return t, p, src
B = 5000
for arm in CURVE:
    (T, _) = load(arm, "test"); e = argmax_first(curve(T, 1)); lg = logged_test(arm, e)
    print(f"curve {arm} ({len(T)} epochs; GEAR-rule epoch = e{e}): " + " ".join(f"e{k}:{np.mean([v[0] for v in T[k].values()]):.3f}/{np.mean([v[1] for v in T[k].values()]):.3f}" for k in sorted(T)) + f" | at e{e}: MRR_mls {np.mean([v[0] for v in T[e].values()]):.4f} R@20 {np.mean([v[1] for v in T[e].values()]):.4f} | depth {depth_stats(arm, e)} | logged {lg}")
if not pairs: sys.exit(0)
pooled = {0: [], 1: []}; qs_ref = None
print("PROTOCOL: GEAR's own checkpoint rule (trainer key_metric recall_at_20 on the TEST split; ties → earliest epoch), applied identically to both arms; Δ = JCM − base on the same seed, paired by query id over the 54 test queries (PID level); the reported per-arm values are post-selection maxima (t/CI are conditional on the chosen epochs; the bootstrap does not re-select). CI = 95% percentile bootstrap, B=5000, queries resampled, seeds fixed. Dev-rule columns are SECONDARY. LeCaRDv2 pre-registration (sniff/BLIND_PREDICTIONS.md, LeCaRDv2 column section): one pair; ΔMRR_mls ∈ [0, +0.03] expected; a single 54-query pair is not expected to be significant; no headline verdict is issued by this script. MRR_mls = GEAR's multi-label MRR (mean of 1/rank over all retrieved relevant pids), not first-hit MRR.")
for a, b in pairs:
    (ta, ga), (tb, gb) = load(a, "test"), load(b, "test"); (da, _), (db, _) = load(a, "dev"), load(b, "dev")
    ca, cb = cfg_of(a), cfg_of(b)
    assert ca["seed"] == cb["seed"] and ca["epochs"] == cb["epochs"] and ca["dev"] == cb["dev"] and ca["test_sel"] == cb["test_sel"], f"config mismatch: {a} {ca} vs {b} {cb}"
    assert ca["margin"] is None and cb["margin"] is not None, f"pair must be base:treatment — {a} margin={ca['margin']}, {b} margin={cb['margin']}"
    assert sorted(ta) == sorted(tb), f"test epoch grids differ: {a} {sorted(ta)} vs {b} {sorted(tb)}"
    if da is not None and db is not None: assert sorted(da) == sorted(db), "dev epoch grids differ"
    assert ga == gb, f"targets differ between {a} and {b} on {sum(ga[q] != gb[q] for q in ga)} queries"
    ea, eb = argmax_first(curve(ta, 1)), argmax_first(curve(tb, 1)); grid = f"{len(ta)} epochs each"
    qs = sorted(ta[ea]); assert qs == sorted(tb[eb]), "query sets differ"
    if qs_ref is None: qs_ref = qs
    assert qs == qs_ref
    rng = np.random.default_rng(zlib.crc32(f"{a}:{b}".encode()))   # per-pair seed, stable across processes
    d = {mi: np.array([tb[eb][q][mi] - ta[ea][q][mi] for q in qs]) for mi in (0, 1)}
    for mi in (0, 1): pooled[mi].append(d[mi])
    bs = {mi: np.array([d[mi][rng.integers(0, len(qs), len(qs))].mean() for _ in range(B)]) for mi in (0, 1)}
    t, p, psrc = t_test(d[0])
    e_last = max(ta); d_last = np.array([tb[e_last][q][0] - ta[e_last][q][0] for q in qs]); r_last = np.array([tb[e_last][q][1] - ta[e_last][q][1] for q in qs])
    for arm, T, e in ((a, ta, ea), (b, tb, eb)):
        lg = logged_test(arm, e); rec = (np.mean([v[0] for v in T[e].values()]), np.mean([v[1] for v in T[e].values()]))
        if lg is not None: assert abs(lg["MRR_mls"] - rec[0]) < 1e-6 and abs(lg["recall_at_20"] - rec[1]) < 1e-6, f"{arm} ep{e}: recomputed {rec} != logged ({lg['MRR_mls']}, {lg['recall_at_20']})"
        print(f"    {arm}: per-epoch test MRR_mls/R@20: " + " ".join(f"e{k}:{np.mean([v[0] for v in T[k].values()]):.3f}/{np.mean([v[1] for v in T[k].values()]):.3f}" for k in sorted(T)) + f" | top-3 by R@20: {[(k, round(np.mean([v[1] for v in T[k].values()]),3), round(np.mean([v[0] for v in T[k].values()]),3)) for k in sorted(T, key=lambda k: (-round(np.mean([v[1] for v in T[k].values()]),12), k))[:3]]} | depth@ep{e} {depth_stats(arm, e)} | logged cross-check {'OK' if lg is not None else 'log absent'}")
    ca = curve(ta, 1); top2 = sorted(ca, key=lambda e: (-round(ca[e], 12), e))[:2]; tie_note = f" [base tie ep{top2[0]}/{top2[1]}]" if len(top2) == 2 and round(ca[top2[0]], 12) == round(ca[top2[1]], 12) else ""
    cb = curve(tb, 1); top2b = sorted(cb, key=lambda e: (-round(cb[e], 12), e))[:2]; tie_note += f" [JCM tie ep{top2b[0]}/{top2b[1]}]" if len(top2b) == 2 and round(cb[top2b[0]], 12) == round(cb[top2b[1]], 12) else ""
    # dev-rule columns (secondary)
    dev_cols = []
    if da is not None and db is not None:
        for mi, rule_name in ((1, "devR20"), (0, "devMRR")):
            ea2, eb2 = argmax_first(curve(da, mi)), argmax_first(curve(db, mi))
            dev_cols.append(f"{rule_name}: base ep{ea2} {np.mean([v[0] for v in ta[ea2].values()]):.4f}/{np.mean([v[1] for v in ta[ea2].values()]):.4f} → JCM ep{eb2} {np.mean([v[0] for v in tb[eb2].values()]):.4f}/{np.mean([v[1] for v in tb[eb2].values()]):.4f}")
    else: dev_cols.append("no dev split in these runs (GEAR-aligned) — secondary dev columns not available")
    print(f"pair {a}:{b} (n={len(qs)} test queries = official test_qids; {grid}; beam {NB} raw ids → PID-level dedup as GEAR; seed {ca.get('seed')}; cfg base={ca} jcm={cb}){tie_note}  base ep{ea} MRR_mls {np.mean([v[0] for v in ta[ea].values()]):.4f} R@20 {np.mean([v[1] for v in ta[ea].values()]):.4f} | JCM ep{eb} MRR_mls {np.mean([v[0] for v in tb[eb].values()]):.4f} R@20 {np.mean([v[1] for v in tb[eb].values()]):.4f} | ΔMRR_mls {d[0].mean():+.4f} 95%CI[{np.percentile(bs[0],2.5):+.4f},{np.percentile(bs[0],97.5):+.4f}] paired-t={t:.2f} p={p:.3g} ({psrc}) | ΔR@20 {d[1].mean():+.4f} 95%CI[{np.percentile(bs[1],2.5):+.4f},{np.percentile(bs[1],97.5):+.4f}]")
    print("    secondary (dev rules; test MRR/R@20): " + " ; ".join(dev_cols))
    print(f"    selection-free sensitivity at the last common epoch e{e_last}: ΔMRR_mls {d_last.mean():+.4f}, ΔR@20 {r_last.mean():+.4f}")
if len(pairs) > 1:
    n = len(qs_ref); M = {mi: np.vstack(pooled[mi]) for mi in (0, 1)}; rng = np.random.default_rng(0)   # pairs × queries
    for mi, lab in ((0, "MRR"), (1, "R@20")):
        per_pair = M[mi].mean(1); boot = np.array([M[mi][:, rng.integers(0, n, n)].mean() for _ in range(B)]); lo, hi = np.percentile(boot, [2.5, 97.5])
        labels = ", ".join(f"{a}:{b}={x:+.4f}" for (a, b), x in zip(pairs, per_pair))
        verdict = ""   # LeCaRDv2: no headline rule registered for pooled pairs
        print(f"pooled Δ{lab} over {len(pairs)} pairs (seeds fixed; queries resampled jointly across pairs, 95% CI, B=5000): mean {per_pair.mean():+.4f} | per pair: {labels} | all positive: {bool((per_pair > 0).all())} | CI [{lo:+.4f},{hi:+.4f}] | seed std {per_pair.std(ddof=1):.4f} {verdict}")
