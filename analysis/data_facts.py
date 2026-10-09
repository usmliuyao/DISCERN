#!/usr/bin/env python3
"""Evidence for the data facts the paper states (claim audit 2026-09-30).
Reads only the released GEAR files and the saved LeCaRDv2 baseline test predictions; writes
paper1_jcm/paper_journal/figures/data/data_facts.json.
 - input window: GEAR joins a text's sentences and keeps the first max_input_len = 512 characters
   (GEAR/data_loader/data_loaders.py:79-144, ex/config/*/GO.json); ELAM uses atomicId_sentences_dict_noh.json.
   "reaches the reasoning" = the court's reasoning marker 本院认为 lies inside the window.
 - charges per case: pid_charges.json.
 - LeCaRDv2 exposure bins: exposure of a relevant case = number of training queries whose labels contain it;
   unit = (test query, relevant case); hit = case among the first 20 distinct decoded cases of the baseline."""
import json, collections, statistics, sys, os
R = os.environ.get("REPO_ROOT", ".") + "/"  # repository root
EK, LK = R + "GEAR/dataset/ELAM/ELAM_key_src/", R + "GEAR/dataset/LeCaRD_version2/LeCaRD_version2_key_src/"
W, MARK = 512, "本院认为"
ld = lambda p: json.load(open(p))
out = {"window_chars": W, "reasoning_marker": MARK}

def window_share(texts):
    ws = ["".join(s)[:W] for s in texts]
    return {"n": len(ws), "reaches_reasoning": sum(MARK in w for w in ws) / len(ws),
            "full_text_has_marker": sum(MARK in "".join(s) for s in texts) / len(texts)}

# ELAM
es = ld(EK + "atomicId_sentences_dict_noh.json"); test = ld(EK + "test_set.json"); dev = ld(EK + "dev_set.json")
out["ELAM"] = {"corpus": window_share(list(es.values())),
               "test_queries": window_share([es[q] for q in test]),
               "test_queries_in_corpus": sum(q in es for q in test) / len(test),
               "distinct_texts": len({"".join(s) for s in es.values()}), "cases": len(es)}
epc = ld(EK + "pid_charges.json"); n = [len(v) for v in epc.values()]
out["ELAM"]["charges_per_case"] = {"min": min(n), "max": max(n), "median": statistics.median(n), "hist": dict(collections.Counter(n))}

# LeCaRDv2
ps, qs = ld(LK + "pid_sentences.json"), ld(LK + "qid_sentences.json")
lp = ld(LK + "pid_charges.json"); n = [len(v) for v in lp.values()]
out["LeCaRDv2"] = {"corpus": window_share(list(ps.values())),
                   "charges_per_case": {"min": min(n), "max": max(n), "median": statistics.median(n),
                                        "hist": dict(sorted(collections.Counter(n).items()))}}
tq = set(ld(LK + "test_qids.json"))
out["LeCaRDv2"]["test_queries"] = window_share([qs[q] for q in tq if q in qs])
# identifiers are 0_<charge>_<leaf>_1 and the LeCaRDv2 leaf is one number per case, so a case = its leaf;
# exposure = Eq. (5): number of training queries whose benchmark labels mark the case relevant (labels.json, test queries held out),
# the same definition as sniff/order_probe.py; the saved train targets are cut to 30 identifiers and would drop labels
leaf = lambda i: i.split("_")[2]
RD = R + "results_A_20260905/work3/ex/results/LeCaRD_version2/"
ep = sys.argv[1] if len(sys.argv) > 1 else "17"
tr = ld(RD + "LC_base_g_train_results.json"); tr = tr[sorted(tr, key=int)[-1]]   # targets do not depend on the epoch
tq_targets = collections.defaultdict(set)                                             # one row per (query, sample); dedupe by query
for q, t in zip(tr["atomic_id"], tr["target"]): tq_targets[q] |= {leaf(i) for i in t}
lab = ld(LK + "labels.json")
new = ld(R + "GEAR/Seq_ids/LeCaRD_version2/decode_tree/2New.json")             # case id -> identifiers
c2leaf = {str(c): {leaf(i) for i in (v if isinstance(v, list) else [v])} for c, v in new.items()}
assert all(len(v) == 1 for v in c2leaf.values())                                 # one leaf per case
c2leaf = {c: next(iter(v)) for c, v in c2leaf.items()}
exp = collections.Counter(c2leaf[str(c)] for q, rows in lab.items() if str(q) not in tq for c, _ in rows)
assert set(map(str, tq_targets)) <= {str(q) for q in lab} and not (set(map(str, tq_targets)) & tq)
d = ld(RD + "LC_base_g_test_results.json")[ep]; bins = collections.defaultdict(lambda: [0, 0])
for q, t, p in zip(d["atomic_id"], d["target"], d["pred"]):
    top = list(dict.fromkeys(leaf(i) for i in p))[:20]
    for g in dict.fromkeys(leaf(i) for i in t):
        e = exp[g]; b = "0" if e == 0 else "1-2" if e <= 2 else "3-5" if e <= 5 else ">=6"
        bins[b][0] += g in top; bins[b][1] += 1
out["LeCaRDv2"]["baseline_R20_by_exposure"] = {"epoch": ep, "train_queries": len(tq_targets), "test_queries": len(d["atomic_id"]),
    "bins": {b: {"hit": h, "n": m, "rate": h / m} for b, (h, m) in sorted(bins.items())}}
json.dump(out, open(R + "paper1_jcm/paper_journal/figures/data/data_facts.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
