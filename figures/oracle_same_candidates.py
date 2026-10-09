#!/usr/bin/env python3
"""Relevance-label-oracle upper bound of MRR_mls on the SAME decoded candidate lists (stored predictions, selected epochs; LeCaRDv2 at PID level
via 2New.json exactly as the released metric). Writes ../data/oracle.json. Run from figures/; expects GEAR/ and results/ in the package root."""
import json, numpy as np, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")) + "/"
def mrr_mls(t, p):
    ts = set(t); h = np.array([1 if x in ts else 0 for x in p]); return 0.0 if h.sum() == 0 else float(np.sum(h / (np.arange(len(h)) + 1)) / h.sum())
def oracle_order(t, p): ts = set(t); return [x for x in p if x in ts] + [x for x in p if x not in ts]
out = {"definition": "oracle = the relevant candidates of the SAME decoded list moved to the top in their original order; MRR_mls (multi-label MRR) and R@20 of the decoded order and of the oracle order; selected epochs; from the stored trainer predictions"}
LAB = ROOT + "GEAR/dataset/LeCaRD_version2/LeCaRD_version2_key_src/labels.json"; NEW = ROOT + "GEAR/Seq_ids/LeCaRD_version2/decode_tree/2New.json"
lab = {q: list(dict.fromkeys(p for p, _ in v)) for q, v in json.load(open(LAB)).items()}
id2pid = {}
for pid, ids in json.load(open(NEW)).items():
    for sid in ids: id2pid[sid] = pid
def to_pids(pl):
    o = []
    for sid in pl:
        pid = id2pid.get(sid)
        if pid is not None and pid not in o: o.append(pid)
    return o
D = ROOT + "results/LeCaRDv2/"
for arm, ep in (("LC_base_g", 17), ("LC_jcmc_g", 19)):
    d = json.load(open(D + f"{arm}_test_results.json"))[str(ep)]
    dec, orc, dec20, orc20 = [], [], [], []
    for q, p in zip(d["atomic_id"], d["pred"]):
        t = lab[str(q)]; pp = to_pids(p); oo = oracle_order(t, pp)
        dec.append(mrr_mls(t, pp)); orc.append(mrr_mls(t, oo)); dec20.append(len(set(t) & set(pp[:20])) / len(t)); orc20.append(len(set(t) & set(oo[:20])) / len(t))
    out[f"LeCaRDv2 {arm} e{ep}"] = {"n": len(dec), "MRR_mls_decoded": round(float(np.mean(dec)), 4), "MRR_mls_oracle_same_candidates": round(float(np.mean(orc)), 4), "R20_decoded": round(float(np.mean(dec20)), 4), "R20_oracle_same_candidates": round(float(np.mean(orc20)), 4)}
E = ROOT + "results/ELAM/"
for arm, ep in (("V2_base_s42", 5), ("V2_base_s44", 5), ("V2_base_s45", 8), ("V2_jcmc_s42", 3), ("V2_jcmc_s44", 10), ("V2_jcmc_s45", 6)):
    d = json.load(open(E + f"{arm}_test_results.json"))[str(ep)]
    dec, orc = [], []
    for t, p in zip(d["target"], d["pred"]):
        t = list(dict.fromkeys(t)); dec.append(mrr_mls(t, p)); orc.append(mrr_mls(t, oracle_order(t, p)))
    out[f"ELAM {arm} e{ep}"] = {"n": len(dec), "MRR_mls_decoded": round(float(np.mean(dec)), 4), "MRR_mls_oracle_same_candidates": round(float(np.mean(orc)), 4)}
b = [out[k]["MRR_mls_oracle_same_candidates"] for k in out if k.startswith("ELAM V2_base")]; j = [out[k]["MRR_mls_oracle_same_candidates"] for k in out if k.startswith("ELAM V2_jcmc")]
out["ELAM 3-seed means"] = {"baseline oracle": round(float(np.mean(b)), 4), "DISCERN oracle": round(float(np.mean(j)), 4)}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/oracle.json"), "w"), indent=1); print(json.dumps(out, indent=1))
