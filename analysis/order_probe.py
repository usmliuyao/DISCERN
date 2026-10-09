#!/usr/bin/env python3
"""What does the decoded order of a judgment-constrained generative retriever track?

For every test query it takes the baseline's decoded candidate list, whose order
is the decoding log-likelihood order, and asks over all pairs of candidates in
that list how often the earlier-ranked candidate is
  (a) the one seen more often as a training target  -> exposure concordance
  (b) the one with the higher relevance grade       -> relevance concordance
  (c) among pairs where the two disagree (one candidate more exposed but less
      relevant), how often the more exposed one comes first -> conflict share
Ties are dropped. Both are also reported stratified: (a) among pairs of equal
relevance, (b) among pairs of equal exposure. The stratified figures separate
the two, since a case relevant to many queries also has a high in-degree.
0.5 is chance. Intervals are 95% query bootstrap, B=2000.

Only baseline checkpoints are read: their list order is the decoder's own.

Gates, asserted before any statistic is printed:
  G1 the query ids stored with the predictions are exactly the evaluated test
     set, and each row's gold identifiers are labelled relevant for that query;
  G2 every decoded identifier is registered in the release identifier map;
  G3 exposure counts training queries only (evaluated test and dev held out).

Usage: python3 sniff/order_probe.py [--json OUT] [--boot 2000]
"""
import argparse, collections, itertools, json, random, statistics, os
SANITIZED = os.environ.get('SANITIZED', '1') == '1'   # default since 09-30: exposure = training labels after held-out removal

ELAM = dict(
    key="GEAR/dataset/ELAM/ELAM_key_src/", tree="GEAR/Seq_ids/ELAM/decode_tree/",
    arms=[("base s42", "paper1_jcm/results_G_elam_jcmc_20260905/ex_results_ELAM/V2_base_s42_test_results.json", 5),
          ("base s44", "paper1_jcm/results_G_elam_jcmc_20260905/ex_results_ELAM/V2_base_s44_test_results.json", 5),
          ("base s45", "paper1_jcm/results_G_elam_jcmc_20260905/ex_results_ELAM/V2_base_s45_test_results.json", 8),
          ("DISCERN s42", "paper1_jcm/results_G_elam_jcmc_20260905/ex_results_ELAM/V2_jcmc_s42_test_results.json", 3),
          ("DISCERN s44", "paper1_jcm/results_G_elam_jcmc_20260905/ex_results_ELAM/V2_jcmc_s44_test_results.json", 10),
          ("DISCERN s45", "paper1_jcm/results_G_elam_jcmc_20260905/ex_results_ELAM/V2_jcmc_s45_test_results.json", 6),
          ("ID-only s42", "paper1_jcm/results_G_elam_jcmc_20260905/ex_results_ELAM/V2_jcm_s42_test_results.json", 7),
          ("ID-only s44", "paper1_jcm/results_G_elam_jcmc_20260905/ex_results_ELAM/V2_jcm_s44_test_results.json", 6),
          ("ID-only s45", "paper1_jcm/results_G_elam_jcmc_20260905/ex_results_ELAM/V2_jcm_s45_test_results.json", 10)])
LECARD = dict(
    key="GEAR/dataset/LeCaRD_version2/LeCaRD_version2_key_src/",
    tree="GEAR/Seq_ids/LeCaRD_version2/decode_tree/",
    arms=[("base e17", "results_A_20260905/work3/ex/results/LeCaRD_version2/LC_base_g_test_results.json", 17),
          ("DISCERN e19", "results_A_20260905/work3/ex/results/LeCaRD_version2/LC_jcmc_g_test_results.json", 19),
          ("ID-only e20", "results_A_20260905/work3/ex/results/LeCaRD_version2/LC_jcm_g_test_results.json", 20)])


def id_map(tree):
    new = json.load(open(tree + "2New.json"))
    m = {}
    for case, ids in new.items():
        for i in (ids if isinstance(ids, list) else [ids]):
            m[i] = case
    return m


def labels_elam(key):
    l21 = json.load(open(key + "atomicId_labels_2&1_dict.json"))
    l2 = json.load(open(key + "atomicId_labels_dict.json"))
    grade = {}
    for q, cases in l21.items():
        g = {c: 1 for c in cases}
        for c in l2.get(q, []):
            g[c] = 2
        grade[q] = g
    held = set(json.load(open(key + "test_set.json"))) | set(json.load(open(key + "dev_set.json")))
    return grade, held


def labels_lecard(key, evaluated):
    raw = json.load(open(key + "labels.json"))
    grade = {str(q): {str(c): int(r) for c, r in rows} for q, rows in raw.items()}
    return grade, set(evaluated)


def qids_of(rec):
    return [x[0] if isinstance(x, list) else x for x in rec["atomic_id"]]


def golds_of(row):
    flat = row if (row and isinstance(row[0], str)) else [y for r in row for y in r]
    return {x for x in flat if isinstance(x, str)}


def run(cfg, which, boot, rng):
    i2c = id_map(cfg["tree"])
    rows = []
    for name, path, ep in cfg["arms"]:
        rec = json.load(open(path))[str(ep)]
        qids = qids_of(rec)
        if which == "ELAM":
            grade, held = labels_elam(cfg["key"])
            assert set(qids) == set(json.load(open(cfg["key"] + "test_set.json"))), \
                f"G1 FAILED {name}: stored query ids are not the test set"
        else:
            grade, held = labels_lecard(cfg["key"], qids)
        indeg = collections.Counter()
        for q, g in grade.items():
            if q in held:
                continue                                                        # G3
            for c in g:
                if SANITIZED and which == "ELAM" and c in held:
                    continue                                                    # G3b: training removed held-out cases from the relevance lists
                indeg[c] += 1
        per_q = []
        for plist, tlist, q in zip(rec["pred"], rec["target"], qids):
            gold_cases = {i2c[i] for i in golds_of(tlist) if i in i2c}
            assert gold_cases and gold_cases <= set(grade.get(q, {})), \
                f"G1 FAILED {name}: golds of query {q} are not labelled relevant"   # G1
            cand, seen = [], set()
            for ident in [x for x in plist if isinstance(x, str)]:
                assert ident in i2c, f"G2 FAILED {name}: {ident} not registered"     # G2
                c = i2c[ident]
                if c not in seen:
                    seen.add(c)
                    cand.append((indeg[c], grade.get(q, {}).get(c, 0), ident.split("_")[1]))
            counts = collections.Counter()
            for (e1, r1, y1), (e2, r2, y2) in itertools.combinations(cand, 2):
                same = y1 == y2                       # the pair sits under one judgment
                if e1 != e2:
                    counts["exp_n"] += 1; counts["exp_h"] += e1 > e2
                    if r1 == r2:
                        counts["exps_n"] += 1; counts["exps_h"] += e1 > e2
                        if same:
                            counts["exps_j_n"] += 1; counts["exps_j_h"] += e1 > e2
                if r1 != r2:
                    counts["rel_n"] += 1; counts["rel_h"] += r1 > r2
                    if e1 == e2:
                        counts["rels_n"] += 1; counts["rels_h"] += r1 > r2
                        if same:
                            counts["rels_j_n"] += 1; counts["rels_j_h"] += r1 > r2
                if (e1 > e2 and r1 < r2) or (e1 < e2 and r1 > r2):
                    # exposure and relevance disagree: does the more exposed, less
                    # relevant candidate come first?
                    counts["con_n"] += 1; counts["con_h"] += e1 > e2
                    if same:
                        counts["con_j_n"] += 1; counts["con_j_h"] += e1 > e2
            per_q.append(counts)

        def agg(sample, h, n):
            H = sum(c[h] for c in sample); N = sum(c[n] for c in sample)
            return H / N if N else float("nan")

        row = {"dataset": which, "arm": name, "epoch": ep, "queries": len(per_q)}
        for key, h, n in [("exposure", "exp_h", "exp_n"), ("relevance", "rel_h", "rel_n"),
                          ("exposure_equal_relevance", "exps_h", "exps_n"),
                          ("relevance_equal_exposure", "rels_h", "rels_n"),
                          ("exposure_equal_relevance_same_judgment", "exps_j_h", "exps_j_n"),
                          ("relevance_equal_exposure_same_judgment", "rels_j_h", "rels_j_n"),
                          ("conflict_exposure_first", "con_h", "con_n"),
                          ("conflict_exposure_first_same_judgment", "con_j_h", "con_j_n")]:
            point = agg(per_q, h, n)
            bs = sorted(agg([per_q[rng.randrange(len(per_q))] for _ in per_q], h, n) for _ in range(boot))
            lo, hi = bs[int(0.025 * boot)], bs[int(0.975 * boot) - 1]
            row[key] = round(point, 4); row[key + "_ci"] = [round(lo, 4), round(hi, 4)]
            row[key + "_pairs"] = sum(c[n] for c in per_q)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="paper1_jcm/paper_journal/figures/data/order_probe.json")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = random.Random(0)
    out = {"source": "baseline checkpoints, archived test predictions; the decoded list order is "
                     "the decoder's own log-likelihood order; exposure = number of training queries "
                     "(evaluated test and, on ELAM, dev held out) for which a case is labelled "
                     "relevant; 0.5 is chance; 95 per cent query bootstrap, B=" + str(a.boot), "arms": []}
    for cfg, which in [(ELAM, "ELAM"), (LECARD, "LeCaRDv2")]:
        out["arms"] += run(cfg, which, a.boot, rng)
    for r in out["arms"]:
        print(f"  {r['dataset']:9s} {r['arm']:12s} e{r['epoch']:<3d} "
              f"exposure {r['exposure']:.3f} {r['exposure_ci']}  "
              f"relevance {r['relevance']:.3f} {r['relevance_ci']}")
        print(f"      all pairs      : exposure|same rel {r['exposure_equal_relevance']:.3f} "
              f"{r['exposure_equal_relevance_ci']} (n={r['exposure_equal_relevance_pairs']}) | "
              f"relevance|same exp {r['relevance_equal_exposure']:.3f} "
              f"{r['relevance_equal_exposure_ci']} (n={r['relevance_equal_exposure_pairs']})")
        print(f"      within judgment: exposure|same rel {r['exposure_equal_relevance_same_judgment']:.3f} "
              f"{r['exposure_equal_relevance_same_judgment_ci']} (n={r['exposure_equal_relevance_same_judgment_pairs']}) | "
              f"relevance|same exp {r['relevance_equal_exposure_same_judgment']:.3f} "
              f"{r['relevance_equal_exposure_same_judgment_ci']} (n={r['relevance_equal_exposure_same_judgment_pairs']})")
        print(f"      conflict pairs (exposure and relevance disagree), more exposed first: "
              f"all {r['conflict_exposure_first']:.3f} {r['conflict_exposure_first_ci']} (n={r['conflict_exposure_first_pairs']}) | "
              f"within judgment {r['conflict_exposure_first_same_judgment']:.3f} "
              f"{r['conflict_exposure_first_same_judgment_ci']} (n={r['conflict_exposure_first_same_judgment_pairs']})")
    keys = ("exposure", "relevance", "exposure_equal_relevance", "relevance_equal_exposure",
            "exposure_equal_relevance_same_judgment", "relevance_equal_exposure_same_judgment",
            "conflict_exposure_first", "conflict_exposure_first_same_judgment")
    for tag in ("base", "DISCERN", "ID-only"):
        el = [r for r in out["arms"] if r["dataset"] == "ELAM" and r["arm"].startswith(tag)]
        out["ELAM_mean_3_seeds_" + tag] = {k: round(statistics.mean(r[k] for r in el), 4) for k in keys}
    el = [r for r in out["arms"] if r["dataset"] == "ELAM" and r["arm"].startswith("base")]
    out["ELAM_mean_3_seeds"] = {k: round(statistics.mean(r[k] for r in el), 4)
                                for k in ("exposure", "relevance",
                                          "exposure_equal_relevance", "relevance_equal_exposure",
                                          "exposure_equal_relevance_same_judgment",
                                          "relevance_equal_exposure_same_judgment")}
    json.dump(out, open(a.json, "w"), indent=2, ensure_ascii=False)
    print("\n  ELAM 3-seed means, base   :", out["ELAM_mean_3_seeds_base"])
    print("  ELAM 3-seed means, DISCERN:", out["ELAM_mean_3_seeds_DISCERN"])
    print("  ELAM 3-seed means, ID-only:", out["ELAM_mean_3_seeds_ID-only"])
    print("  wrote", a.json)


if __name__ == "__main__":
    main()
