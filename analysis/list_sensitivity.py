#!/usr/bin/env python3
"""How far does the returned list depend on the pending case rather than on its charge?

For every pair of test queries whose decoded candidate set is dominated by the
same charge, it reports how much the two candidate sets overlap (Jaccard over
cases, after identifiers are mapped to cases and duplicates dropped) and how
far the two orders agree on the cases they share (Kendall tau). High values
mean two different pending cases under one charge receive much the same list in
much the same order.

Reads archived test predictions only. Gates: every decoded identifier is
registered in the release identifier map, and a pair enters the tau average
only when the two lists share at least four cases.

Usage: python3 sniff/list_sensitivity.py [--json OUT]
"""
import argparse, collections, itertools, json, statistics

E = "GEAR/Seq_ids/ELAM/decode_tree/"
L = "GEAR/Seq_ids/LeCaRD_version2/decode_tree/"
R = "paper1_jcm/results_G_elam_jcmc_20260905/ex_results_ELAM"
C = "results_A_20260905/work3/ex/results/LeCaRD_version2"
ARMS = [("ELAM", "base",    "s42", E, f"{R}/V2_base_s42_test_results.json",  5),
        ("ELAM", "base",    "s44", E, f"{R}/V2_base_s44_test_results.json",  5),
        ("ELAM", "base",    "s45", E, f"{R}/V2_base_s45_test_results.json",  8),
        ("ELAM", "DISCERN", "s42", E, f"{R}/V2_jcmc_s42_test_results.json",  3),
        ("ELAM", "DISCERN", "s44", E, f"{R}/V2_jcmc_s44_test_results.json", 10),
        ("ELAM", "DISCERN", "s45", E, f"{R}/V2_jcmc_s45_test_results.json",  6),
        ("LeCaRDv2", "base",    "e17", L, f"{C}/LC_base_g_test_results.json", 17),
        ("LeCaRDv2", "DISCERN", "e19", L, f"{C}/LC_jcmc_g_test_results.json", 19)]
MIN_SHARED = 4


def id_map(tree):
    new = json.load(open(tree + "2New.json"))
    m = {}
    for case, ids in new.items():
        for i in (ids if isinstance(ids, list) else [ids]):
            m[i] = case
    return m


def case_lists(path, ep, i2c):
    rec = json.load(open(path))[str(ep)]
    out = []
    for p in rec["pred"]:
        ids = [x for x in p if isinstance(x, str)]
        for x in ids:
            assert x in i2c, f"unregistered identifier {x}"
        dominant = collections.Counter(x.split("_")[1] for x in ids).most_common(1)[0][0]
        seen, cases = set(), []
        for x in ids:
            c = i2c[x]
            if c not in seen:
                seen.add(c); cases.append(c)
        out.append((dominant, cases))
    return out


def tau(a, b, shared):
    ra = {c: i for i, c in enumerate(a)}
    rb = {c: i for i, c in enumerate(b)}
    con = dis = 0
    for x, y in itertools.combinations(shared, 2):
        s = (ra[x] - ra[y]) * (rb[x] - rb[y])
        con += s > 0; dis += s < 0
    return (con - dis) / (con + dis) if con + dis else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="paper1_jcm/paper_journal/figures/data/list_sensitivity.json")
    a = ap.parse_args()
    out = {"source": "archived test predictions; pairs of test queries whose decoded candidate set "
                     "is dominated by the same charge; Jaccard over the deduplicated case lists and "
                     "Kendall tau over the cases the two lists share (at least %d)" % MIN_SHARED,
           "arms": []}
    for ds, arm, seed, tree, path, ep in ARMS:
        i2c = id_map(tree)
        L2 = case_lists(path, ep, i2c)
        by = collections.defaultdict(list)
        for i, (dom, _) in enumerate(L2):
            by[dom].append(i)
        jac, taus = [], []
        for idx in by.values():
            for x, y in itertools.combinations(idx, 2):
                A, B = L2[x][1], L2[y][1]
                shared = set(A) & set(B)
                jac.append(len(shared) / len(set(A) | set(B)))
                if len(shared) >= MIN_SHARED:
                    v = tau(A, B, shared)
                    if v is not None:
                        taus.append(v)
        row = {"dataset": ds, "arm": arm, "seed": seed, "epoch": ep, "query_pairs": len(jac),
               "jaccard": round(statistics.mean(jac), 4) if jac else None,
               "kendall_tau": round(statistics.mean(taus), 4) if taus else None,
               "tau_pairs": len(taus)}
        out["arms"].append(row)
        print(f"  {ds:9s} {arm:8s} {seed:4s} pairs={row['query_pairs']:4d}  "
              f"Jaccard {row['jaccard']}  tau {row['kendall_tau']} (n={row['tau_pairs']})")
    for tag in ("base", "DISCERN"):
        rows = [r for r in out["arms"] if r["dataset"] == "ELAM" and r["arm"] == tag]
        out["ELAM_mean_3_seeds_" + tag] = {
            "jaccard": round(statistics.mean(r["jaccard"] for r in rows), 4),
            "kendall_tau": round(statistics.mean(r["kendall_tau"] for r in rows), 4)}
    json.dump(out, open(a.json, "w"), indent=2, ensure_ascii=False)
    print("\n  ELAM 3-seed base   :", out["ELAM_mean_3_seeds_base"])
    print("  ELAM 3-seed DISCERN:", out["ELAM_mean_3_seeds_DISCERN"])
    print("  wrote", a.json)


if __name__ == "__main__":
    main()
