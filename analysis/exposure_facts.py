#!/usr/bin/env python3
"""ELAM exposure readings recomputed with the exposure the training actually used (claim audit / plan review 09-30).
Exposure e(c) = number of training queries whose relevance labels contain c. With SANITIZED=1, cases held out of
training (test + dev queries, which heldout_label_sanitize removed from every training label list) get 0.
Outputs (paper1_jcm/paper_journal/figures/data/exposure_facts[_raw].json):
 - bins: test queries binned by the largest exposure among their relevant cases; per bin, DISCERN - base and
   ID-only - base in MRR_mls and R@20, pooled over the three seeds, 95% bootstrap over queries (paired, seeds kept), B=3000.
 - example: exposure of each case of the running example; exposure profile of the seed-42 baseline list.
Gate: with SANITIZED=1 the bins reproduce exposure_elam.json exactly (bins 39/49/59; dR20 of bin 2-4 = 0.1652)."""
import json, os, sys, random, statistics
sys.path.insert(0, "sniff")
from order_probe import ELAM, id_map, labels_elam, qids_of, golds_of
SAN = os.environ.get("SANITIZED", "0") == "1"
grade, held = labels_elam(ELAM["key"])
e = {}
for q, g in grade.items():
    if q in held:
        continue
    for c in g:
        if SAN and c in held:
            continue
        e[c] = e.get(c, 0) + 1
i2c = id_map(ELAM["tree"])
arms = {n: (p, ep) for n, p, ep in ELAM["arms"]}

def rows(name):
    p, ep = arms[name]; rec = json.load(open(p))[str(ep)]; out = {}
    for plist, tlist, q in zip(rec["pred"], rec["target"], qids_of(rec)):
        gold = {i2c[i] for i in golds_of(tlist) if i in i2c}
        seen, ranks = [], []
        for x in plist:
            c = i2c.get(x) if isinstance(x, str) else None
            if c is None or c in seen: continue
            seen.append(c)
            if c in gold: ranks.append(len(seen))
        mrr = sum(1 / r for r in ranks) / len(ranks) if ranks else 0.0
        r20 = len(gold & set(seen[:20])) / len(gold)
        out[q] = (mrr, r20, gold, seen)
    return out

S = (42, 44, 45)
R = {f"{a} s{s}": rows(f"{a} s{s}") for a in ("base", "DISCERN", "ID-only") for s in S}
qs = sorted(R["base s42"])
def binof(q):
    m = max(e.get(c, 0) for c in grade[q])          # relevant cases from the label file (2&1 labels)
    return "0-1" if m <= 1 else "2-4" if m <= 4 else "5-9" if m <= 9 else ">=10"
rng = random.Random(0)
out = {"sanitized": SAN, "bins": {}}
for arm in ("DISCERN", "ID-only"):
    res = {}
    for b in ("0-1", "2-4", "5-9", ">=10"):
        bq = [q for q in qs if binof(q) == b]
        if not bq: continue
        d = lambda qq, k: statistics.mean(R[f"{arm} s{s}"][q][k] - R[f"base s{s}"][q][k] for s in S for q in qq)
        boots = {k: sorted(d([rng.choice(bq) for _ in bq], k) for _ in range(3000)) for k in (0, 1)}
        ci = lambda k: [round(boots[k][int(0.025 * 3000)], 4), round(boots[k][int(0.975 * 3000) - 1], 4)]
        res[b] = {"n_queries": len(bq), "dMRR": round(d(bq, 0), 4), "dMRR_CI": ci(0), "dR20": round(d(bq, 1), 4), "dR20_CI": ci(1)}
    out["bins"][f"{arm} - base"] = res
ex = json.load(open("paper1_jcm/paper_journal/figures/data/running_example_elam.json"))
out["example"] = {"query": ex["query_id"], "exposure": {c: e.get(c, 0) for c in ex["cases"]},
                  "relevant": ex["relevant"], "held_out": [c for c in ex["cases"] if c in held]}
lst = R["base s42"][ex["query_id"]][3] if ex["query_id"] in R["base s42"] else []
out["example"]["baseline_s42_list_exposure"] = [e.get(c, 0) for c in lst]
print(json.dumps(out["bins"], indent=1)); print(json.dumps(out["example"], indent=0)[:800])
if SAN:   # exposure_elam.json (09-06) was already computed with this exposure; this run reproduces it exactly
    assert out["bins"]["DISCERN - base"]["2-4"]["n_queries"] == 39 and abs(out["bins"]["DISCERN - base"]["2-4"]["dR20"] - 0.1652) < 1e-4
json.dump(out, open("paper1_jcm/paper_journal/figures/data/exposure_facts%s.json" % ("" if SAN else "_raw"), "w"), indent=1, ensure_ascii=False)
