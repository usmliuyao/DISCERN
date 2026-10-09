#!/usr/bin/env python3
"""Per-query MRR_mls from the archived test predictions, and a paired randomization (sign-flip) test
DISCERN vs reproduced GEAR for the main table. Writes paper1_jcm/paper_journal/figures/data/sig_test.json.

MRR_mls follows GEAR/model/metric.py _MRR(mode='multi_labels'): decoded identifiers are mapped to cases
(release map decode_tree/2New.json), duplicates dropped in order (the released evaluation deduplicates to
cases), and for each query the reciprocal ranks of the retrieved relevant cases are averaged; a query with
none contributes 0. Targets: ELAM = the gold identifiers stored with each row, mapped to cases; LeCaRDv2 = every labelled case in labels.json (as the released evaluation does).
Gate: the per-arm mean must reproduce the main-table value to 4 decimals, else abort.
ELAM: the per-query values are averaged over the three seeds, then tested (147 queries).
LeCaRDv2: one run (54 queries). Sign-flip test, 100,000 permutations, two-sided, seed 0."""
import json, sys, random, statistics
sys.path.insert(0, "sniff")
from order_probe import ELAM, LECARD, id_map, qids_of, golds_of

def per_query(path, ep, i2c, labels=None):
    rec = json.load(open(path))[str(ep)]
    out = {}
    for plist, tlist, q in zip(rec["pred"], rec["target"], qids_of(rec)):
        if labels is None:
            gold = {i2c[i] for i in golds_of(tlist) if i in i2c}
        else:                                      # LeCaRDv2: the released evaluation uses every labelled case of the query (GEAR/utils/util.py:262)
            gold = {str(c) for c, _ in labels[str(q)]}
        seen, ranks = [], []
        for ident in [x for x in plist if isinstance(x, str)]:
            c = i2c.get(ident)
            if c is None or c in seen:
                continue
            seen.append(c)
            if c in gold:
                ranks.append(len(seen))
        v = sum(1 / r for r in ranks) / len(ranks) if ranks else 0.0
        out.setdefault(q, []).append(v)           # LeCaRDv2 stores one row per (query, label row); average them
    return {q: statistics.mean(v) for q, v in out.items()}

def signflip(d, n=100000, seed=0):
    rng = random.Random(seed); obs = abs(sum(d)); hit = 0
    for _ in range(n):
        if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12:
            hit += 1
    return (hit + 1) / (n + 1)

res = {}
EXPECT = {"ELAM": (0.2189, 0.2477), "LeCaRDv2": (0.1844, 0.2345)}
for name, cfg in (("ELAM", ELAM), ("LeCaRDv2", LECARD)):
    i2c = id_map(cfg["tree"])
    labels = json.load(open(cfg["key"] + "labels.json")) if name == "LeCaRDv2" else None
    arms = {a: per_query(p, e, i2c, labels) for a, p, e in cfg["arms"]}
    if name == "ELAM":
        base = [arms[f"base s{s}"] for s in (42, 44, 45)]; disc = [arms[f"DISCERN s{s}"] for s in (42, 44, 45)]
        qs = sorted(base[0])
        b = {q: statistics.mean(x[q] for x in base) for q in qs}; t = {q: statistics.mean(x[q] for x in disc) for q in qs}
    else:
        b, t = arms["base e17"], arms["DISCERN e19"]; qs = sorted(b)
    mb, mt = statistics.mean(b[q] for q in qs), statistics.mean(t[q] for q in qs)
    print(f"{name}: n={len(qs)} base {mb:.4f} DISCERN {mt:.4f} (expected {EXPECT[name]})")
    if (round(mb, 4), round(mt, 4)) != EXPECT[name]:
        print("  GATE: means do not reproduce the main table; not writing"); res[name] = {"gate": "FAILED", "base": mb, "discern": mt}; continue
    p = signflip([t[q] - b[q] for q in qs])
    res[name] = {"n_queries": len(qs), "base": mb, "discern": mt, "delta": mt - mb, "p_signflip": p}
    print(f"  delta {mt-mb:+.4f}  p = {p:.4f}")
json.dump(res, open("paper1_jcm/paper_journal/figures/data/sig_test.json", "w"), indent=1)
