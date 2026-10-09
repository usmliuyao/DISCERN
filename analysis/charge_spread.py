#!/usr/bin/env python3
"""How much of the decoded candidate set of a generative legal case retriever's decoded candidate set sits inside one charge.

Descriptive statistics only: reads archived *test* prediction files (no model,
no training, no metric) and, for every query, reports (a) how many distinct
charges the 30 decoded identifiers contain and what share of them the largest
charge block holds, and (b) the share of relevant cases for which a charge the
case carries appears among the decoded charges (charge coverage).

Both quantities are computed from one file per arm: the decoded identifiers come
from its `pred` field and the relevant cases from its `target` field, so the run
needs no query-id list and no qrels. A relevant case whose identifier list is
crowded out of the 30 target slots is invisible to this basis, which is why the
coverage universe here is n=425 against the n=430 of the qrels basis used on
2026-09-07; the coverage values agree to three decimals.

Identifier form in the release is `0_<charge>_<case>_1`. Three gates validate
that reading against the release's own files before any statistic is printed:
  G1  the charge ids carried by the identifier map (Seq_ids/<ds>/decode_tree/
      2New.json) are exactly the charge ids of the charge index
      (index.json, the entries whose path is [0, charge_id]);
  G2  within one case, every identifier shares field 2 and carries a distinct
      field 1, i.e. one identifier per charge the case carries;
  G3  every decoded identifier in the predictions is a registered identifier.

Usage:  python3 sniff/charge_spread.py [--json OUT]
"""
import argparse, collections, json, os, statistics, sys

ELAM_RES = "paper1_jcm/results_G_elam_jcmc_20260905/ex_results_ELAM"
LC_RES   = "results_A_20260905/work3/ex/results/LeCaRD_version2"
TREE     = "GEAR/Seq_ids/{ds}/decode_tree"

# GEAR-rule checkpoints, as recorded in sniff/MAIN_TABLE.md and the manuscript
ARMS = [
    ("ELAM",             "base",    f"{ELAM_RES}/V2_base_s42_test_results.json",  5),
    ("ELAM",             "base",    f"{ELAM_RES}/V2_base_s44_test_results.json",  5),
    ("ELAM",             "base",    f"{ELAM_RES}/V2_base_s45_test_results.json",  8),
    ("ELAM",             "DISCERN", f"{ELAM_RES}/V2_jcmc_s42_test_results.json",  3),
    ("ELAM",             "DISCERN", f"{ELAM_RES}/V2_jcmc_s44_test_results.json", 10),
    ("ELAM",             "DISCERN", f"{ELAM_RES}/V2_jcmc_s45_test_results.json",  6),
    ("LeCaRD_version2",  "base",    f"{LC_RES}/LC_base_g_test_results.json",     17),
    ("LeCaRD_version2",  "DISCERN", f"{LC_RES}/LC_jcmc_g_test_results.json",     19),
    ("LeCaRD_version2",  "ID-only", f"{LC_RES}/LC_jcm_g_test_results.json",      20),
]
NAME = {"ELAM": "ELAM", "LeCaRD_version2": "LeCaRDv2"}


def load_tree(ds):
    base = TREE.format(ds=ds)
    with open(os.path.join(base, "index.json")) as fh:
        index = json.load(fh)
    with open(os.path.join(base, "2New.json")) as fh:
        new = json.load(fh)

    charges = {str(v[1]): k for k, v in index.items()
               if isinstance(v, list) and len(v) == 2 and v[0] == 0}
    registered, carried = set(), set()
    for case, v in new.items():
        ids = v if isinstance(v, list) else [v]
        f1 = [i.split("_")[1] for i in ids]
        f2 = {i.split("_")[2] for i in ids}
        assert len(f2) == 1 and len(set(f1)) == len(f1), \
            f"G2 FAILED {ds}: case {case!r} -> {ids}"
        registered |= set(ids)
        carried |= set(f1)
    assert carried == set(charges), \
        f"G1 FAILED {ds}: {len(carried)} charge ids in the identifier map vs {len(charges)} in the charge index"
    return charges, registered


def parse(ident, ds, charges, registered):
    f = ident.split("_")
    assert len(f) == 4 and f[0] == "0" and f[3] == "1", f"{ds}: unexpected identifier {ident!r}"
    assert ident in registered, f"G3 FAILED {ds}: {ident!r} is not a registered identifier"
    return f[1]


def coverage(pred, target, ds, charges, registered):
    """share of relevant cases with a carried charge among the decoded charges"""
    decoded = {parse(x, ds, charges, registered) for x in pred if isinstance(x, str)}
    by_case = collections.defaultdict(set)
    for row in target:
        ids = [row] if isinstance(row, str) else [x for x in row if isinstance(x, str)]
        for x in ids:
            f = x.split("_")
            by_case[f[2]].add(parse(x, ds, charges, registered))
    hit = sum(1 for ch in by_case.values() if ch & decoded)
    return hit, len(by_case)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="paper1_jcm/paper_journal/figures/data/charge_spread.json")
    a = ap.parse_args()

    trees = {ds: load_tree(ds) for ds in {d for d, _, _, _ in ARMS}}
    for ds, (ci, reg) in trees.items():
        print(f"gates OK: {NAME[ds]:9s} {len(ci):3d} charges, {len(reg):5d} registered identifiers")

    out = {"source": "archived test predictions at the GEAR-rule checkpoints; charge = field 1 of the "
                     "release identifier 0_<charge>_<case>_1, validated by gates G1-G3 against "
                     "Seq_ids/<ds>/decode_tree/{index.json,2New.json}",
           "gates": {NAME[ds]: {"charges_in_index": len(ci), "registered_identifiers": len(reg)}
                     for ds, (ci, reg) in trees.items()},
           "arms": [], "by_dataset": {}}
    per_ds = collections.defaultdict(list)

    for ds, arm, path, ep in ARMS:
        if not os.path.exists(path):
            print(f"MISSING {path}", file=sys.stderr)
            continue
        charges, registered = trees[ds]
        with open(path) as fh:
            d = json.load(fh)
        assert str(ep) in d, f"{os.path.basename(path)}: epoch {ep} absent"
        rec = d[str(ep)]
        cov_hit = cov_n = 0
        for p, t in zip(rec["pred"], rec["target"]):
            h, m = coverage(p, t, ds, charges, registered)
            cov_hit += h; cov_n += m
        n, share, ncand, allch = [], [], [], set()
        for p in rec["pred"]:
            ids = [x for x in p if isinstance(x, str)]
            if not ids:
                continue
            c = collections.Counter(parse(x, ds, charges, registered) for x in ids)
            allch |= set(c)
            n.append(len(c))
            share.append(c.most_common(1)[0][1] / len(ids))
            ncand.append(len(ids))
        row = {"dataset": NAME[ds], "arm": arm, "file": os.path.basename(path), "epoch": ep,
               "queries": len(n), "candidates_per_query": sorted(set(ncand)),
               "charges_mean": round(statistics.mean(n), 3),
               "charges_median": statistics.median(n),
               "charges_min": min(n), "charges_max": max(n),
               "largest_block_share_mean": round(statistics.mean(share), 4),
               "distinct_charges_over_all_queries": len(allch),
               "charge_coverage": round(cov_hit / cov_n, 4), "coverage_n": cov_n}
        out["arms"].append(row)
        per_ds[NAME[ds]].append(row)

    for ds, rows in per_ds.items():
        out["by_dataset"][ds] = {
            "arms": len(rows),
            "charges_mean": round(statistics.mean([r["charges_mean"] for r in rows]), 2),
            "charges_median": statistics.median([r["charges_median"] for r in rows]),
            "largest_block_share_mean": round(statistics.mean([r["largest_block_share_mean"] for r in rows]), 3),
            "charges_max": max(r["charges_max"] for r in rows),
        }

    with open(a.json, "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {a.json}\n")
    print(f"{'dataset':9s} {'arm':8s} {'ep':>3s} {'q':>4s} {'cand':>5s} {'charges mean':>13s} {'med':>4s} {'range':>7s} {'largest block':>14s} {'coverage':>9s} {'n':>5s}")
    for r in out["arms"]:
        print(f"{r['dataset']:9s} {r['arm']:8s} {r['epoch']:3d} {r['queries']:4d} "
              f"{str(r['candidates_per_query']):>5s} {r['charges_mean']:13.2f} {r['charges_median']:4.0f} "
              f"{str(r['charges_min'])+'-'+str(r['charges_max']):>7s} {r['largest_block_share_mean']*100:13.0f}% {r['charge_coverage']:9.4f} {r['coverage_n']:5d}")
    print()
    for ds, v in out["by_dataset"].items():
        print(f"  {ds}: {v['arms']} arms | mean {v['charges_mean']} charges per candidate set, "
              f"median {v['charges_median']:.0f}, max {v['charges_max']} | largest charge block "
              f"{v['largest_block_share_mean']*100:.0f}% of the set")


if __name__ == "__main__":
    main()
