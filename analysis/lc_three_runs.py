#!/usr/bin/env python3
"""LeCaRDv2 with three training runs per model (seeds 42, 44, 45): the main-table columns (R@1, R@5, R@10, R@20, MRR_mls),
the conventional metrics (first-hit MRR, MAP@30, nDCG@20) and the paired sign-flip test of MRR_mls, DISCERN vs GEAR (retrained).
v0.2 2026-11-30 (v0.1 + the fixes of the cold review: target gate, log cross-check, row-count gate, distinct-run and
config gates, strict flags, input hashes, full-precision output).

Metrics are case-level as in GEAR's released LeCaRDv2 evaluation (same definitions as scripts/read_results_lc.py and the
conventional-metric reader behind data/table_conventional.json): predicted identifiers -> cases via
Seq_ids/LeCaRD_version2/decode_tree/2New.json, duplicates dropped in rank order; the relevant cases of a query = its labels.json
case list deduplicated in order; the 54 test queries = the distinct ids of test_qids.json (the release lists 92 entries).
R@k = |relevant in top k| / |relevant|.
Checkpoint of each run = its epoch with the highest test R@20, ties -> earliest (the selection rule of the released trainer).
Test: per-query MRR_mls averaged over the three runs of each model, then a two-sided paired sign-flip test over the 54 queries,
100,000 permutations, random.Random(0), queries in sorted order (the procedure of analysis/sig_test.py for ELAM).
Gates (abort on failure):
  G1 seed-42 runs reproduce the stored paper values (data/table1_main.json retrained LeCaRDv2 columns,
     data/table_conventional.json LeCaRDv2, data/sig_test.json LeCaRDv2 p) at rule epochs 17 (GEAR) and 19 (DISCERN);
  G2 every run and epoch: 54 rows = test queries, as many pred / target rows as query rows, 30 raw identifiers per row,
     no identifier outside the tree;
  G3 every row's stored target equals the stored target of the same query in the seed-42 GEAR file (ties each run to the
     identifier assignment and labels it was trained with);
  G4 every epoch's recomputed R@20 and MRR_mls equal the values the trainer logged (|diff| < 1e-6), and the trainer's own
     choice on its logged R@20 (strict >, first maximum) equals the rule epoch;
  G5 each run's config: seed as claimed, and identical to the seed-42 config of its model apart from name and seed;
  G6 no two runs have identical predictions at any epoch.
Usage: python3 lc_three_runs.py <results_dir> <key_src_dir> <2New.json> <repo_data_dir> <log_dirs, comma-separated> <config_dir>
       [--seed42-only]
Writes <repo_data_dir>/lc_three_runs.json (not with --seed42-only)."""
import hashlib, json, math, os, random, re, statistics, sys
from decimal import Decimal, ROUND_HALF_UP

flags = [a for a in sys.argv[1:] if a.startswith("--")]
if any(f != "--seed42-only" for f in flags):
    raise SystemExit(f"unknown option(s): {[f for f in flags if f != '--seed42-only']}")
SEED42_ONLY = "--seed42-only" in flags
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if len(args) != 6:
    raise SystemExit(__doc__)
RES, KEY, NEW, DATA, LOGS, CFG = args
LOG_DIRS = LOGS.split(",")
RUNS = {"GEAR": ["LC_base_g", "P1F_LC_base_s44", "P1F_LC_base_s45"],
        "DISCERN": ["LC_jcmc_g", "P1F_LC_jcmc_s44", "P1F_LC_jcmc_s45"]}
SEEDS = [42, 44, 45]
METRICS = ["R@1", "R@5", "R@10", "R@20", "MRR_mls", "MRR", "MAP@30", "nDCG@20"]
NPERM = 100000
INPUTS = {}


def fail(msg):
    raise SystemExit("GATE FAILED: " + msg)


def md5(path):
    h = hashlib.md5(open(path, "rb").read()).hexdigest()
    INPUTS[path] = h
    return h


def load(path):
    md5(path)
    return json.load(open(path))


raw = load(os.path.join(KEY, "labels.json"))
lab = {q: list(dict.fromkeys(str(p) for p, _ in v)) for q, v in raw.items()}
TEST_Q = sorted(set(map(str, load(os.path.join(KEY, "test_qids.json")))))
if len(TEST_Q) != 54:
    fail(f"test_qids.json has {len(TEST_Q)} distinct queries, expected 54")
id2pid = {}
for pid, ids in load(NEW).items():
    for sid in (ids if isinstance(ids, list) else [ids]):
        if sid in id2pid:
            fail(f"identifier {sid} maps to two cases")
        id2pid[sid] = str(pid)


def to_pids(pl):
    out = []
    for sid in pl:
        pid = id2pid.get(sid)
        if pid is not None and pid not in out:
            out.append(pid)
    return out


def rec(t, p, k): return len(set(t) & set(p[:k])) / len(t)


def mrr_mls(t, p):
    ts = set(t); ranks = [i + 1 for i, x in enumerate(p) if x in ts]
    return sum(1 / r for r in ranks) / len(ranks) if ranks else 0.0


def rr(t, p):
    ts = set(t)
    for i, x in enumerate(p):
        if x in ts:
            return 1 / (i + 1)
    return 0.0


def ap(t, p):
    ts = set(t); h = 0; s = 0.0
    for i, x in enumerate(p):
        if x in ts:
            h += 1; s += h / (i + 1)
    return s / len(ts)


def ndcg(t, p, k=20):
    ts = set(t)
    d = sum(1 / math.log2(i + 2) for i, x in enumerate(p[:k]) if x in ts)
    return d / sum(1 / math.log2(i + 2) for i in range(min(len(ts), k)))


def per_query(t, p):
    return {"R@1": rec(t, p, 1), "R@5": rec(t, p, 5), "R@10": rec(t, p, 10), "R@20": rec(t, p, 20),
            "MRR_mls": mrr_mls(t, p), "MRR": rr(t, p), "MAP@30": ap(t, p), "nDCG@20": ndcg(t, p)}


def logged(arm, n_epochs):
    """the trainer's |||test result lines of this run (one per epoch), from the first log file that has n_epochs of them"""
    for d in LOG_DIRS:
        for name in (f"lc_{arm}.log", f"{arm}.log", f"{arm}.a2.log", f"{arm}.a1.log"):
            p = os.path.join(d, name)
            if not os.path.exists(p):
                continue
            lines = [l for l in open(p, errors="ignore") if "|||test result:" in l]
            if len(lines) != n_epochs:
                continue
            md5(p)
            out = []
            for l in lines:
                s = l.split(":", 1)[1].replace("np.float64(", "").replace(")", "")
                out.append({k: float(v) for k, v in re.findall(r"'(\w+)': ([0-9.eE+-]+)", s)})
            return p, out
    fail(f"{arm}: no log with {n_epochs} '|||test result' lines in {LOG_DIRS}")


REF_TARGET = None   # query -> stored target of the seed-42 GEAR file


def read_run(arm):
    global REF_TARGET
    R = load(os.path.join(RES, f"{arm}_test_results.json"))
    epochs = sorted(int(e) for e in R)
    if epochs != list(range(1, len(epochs) + 1)):
        fail(f"{arm}: epochs not contiguous from 1: {epochs}")
    per_ep, preds = {}, {}
    for e in epochs:
        d = R[str(e)]; qs = [str(q) for q in d["atomic_id"]]
        if sorted(qs) != TEST_Q:
            fail(f"{arm} e{e}: query rows != test queries")
        if not (len(d["pred"]) == len(d["target"]) == len(qs)):
            fail(f"{arm} e{e}: {len(qs)} query rows, {len(d['pred'])} pred rows, {len(d['target'])} target rows")
        if {len(pl) for pl in d["pred"]} != {30}:
            fail(f"{arm} e{e}: raw prediction depth != 30")
        unknown = sum(1 for pl in d["pred"] for s in pl if s not in id2pid)
        if unknown:
            fail(f"{arm} e{e}: {unknown} predicted identifiers not in the tree")
        tg = {q: json.dumps(t) for q, t in zip(qs, d["target"])}
        if REF_TARGET is None:
            REF_TARGET = tg
        bad = [q for q in TEST_Q if tg[q] != REF_TARGET[q]]
        if bad:
            fail(f"{arm} e{e}: stored targets differ from the seed-42 GEAR file on {len(bad)} queries (e.g. {bad[:3]})")
        per_ep[e] = {q: per_query(lab[q], to_pids(pl)) for q, pl in zip(qs, d["pred"])}
        preds[e] = json.dumps(sorted(zip(qs, d["pred"])))
    r20 = {e: statistics.mean(v["R@20"] for v in per_ep[e].values()) for e in epochs}
    mls = {e: statistics.mean(v["MRR_mls"] for v in per_ep[e].values()) for e in epochs}
    best = min(epochs, key=lambda e: (-round(r20[e], 12), e))
    log_path, lg = logged(arm, len(epochs))
    for e in epochs:
        if abs(lg[e - 1]["recall_at_20"] - r20[e]) > 1e-6 or abs(lg[e - 1]["MRR_mls"] - mls[e]) > 1e-6:
            fail(f"{arm} e{e}: recomputed R@20 {r20[e]:.6f} / MRR_mls {mls[e]:.6f} != logged "
                 f"{lg[e - 1]['recall_at_20']:.6f} / {lg[e - 1]['MRR_mls']:.6f} ({log_path})")
    trainer_best, top = None, -1.0
    for e in epochs:
        if lg[e - 1]["recall_at_20"] > top:
            top, trainer_best = lg[e - 1]["recall_at_20"], e
    if trainer_best != best:
        fail(f"{arm}: trainer's choice on its log e{trainer_best} != rule epoch e{best}")
    return {"arm": arm, "epochs": len(epochs), "rule_epoch": best, "per_query": per_ep[best], "preds": preds, "log": log_path,
            "means": {m: statistics.mean(v[m] for v in per_ep[best].values()) for m in METRICS}}


def check_config(model, i):
    c = load(os.path.join(CFG, f"{RUNS[model][i]}.json")); c0 = load(os.path.join(CFG, f"{RUNS[model][0]}.json"))
    if c.get("seed") != SEEDS[i]:
        fail(f"{RUNS[model][i]}: config seed {c.get('seed')} != {SEEDS[i]}")
    strip = lambda x: {k: v for k, v in x.items() if k not in ("name", "seed")}
    if strip(c) != strip(c0):
        fail(f"{RUNS[model][i]}: config differs from {RUNS[model][0]} beyond name / seed")
    if ("margin_lambda" in c["loss_setup"]) != (model == "DISCERN"):
        fail(f"{RUNS[model][i]}: margin_lambda presence does not match model {model}")


def signflip(d, n=NPERM, seed=0):
    rng = random.Random(seed); obs = abs(sum(d)); hit = 0
    for _ in range(n):
        if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12:
            hit += 1
    return (hit + 1) / (n + 1)


def r3(x): return str(Decimal(repr(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


# ---- G1: seed-42 runs against the stored paper values ----
t1 = {row[0]: row[1:] for row in load(os.path.join(DATA, "table1_main.json"))["retrained"]}   # [name, ELAM x5, LeCaRDv2 x5]
conv = load(os.path.join(DATA, "table_conventional.json"))["LeCaRDv2"]
sig = load(os.path.join(DATA, "sig_test.json"))["LeCaRDv2"]
stored = {"GEAR": t1["GEAR"][5:], "DISCERN": t1["DISCERN"][5:]}
runs = {"GEAR": [read_run(RUNS["GEAR"][0])], "DISCERN": [read_run(RUNS["DISCERN"][0])]}
for model, want_ep in (("GEAR", 17), ("DISCERN", 19)):
    check_config(model, 0)
    r = runs[model][0]
    if r["rule_epoch"] != want_ep:
        fail(f"{r['arm']}: rule epoch {r['rule_epoch']} != {want_ep}")
    for m, v in zip(METRICS[:5], stored[model]):
        if abs(r["means"][m] - v) > 5e-7:
            fail(f"{r['arm']} {m}: {r['means'][m]:.6f} != stored {v}")
    for m, v in zip(METRICS[5:], conv[model]):
        if abs(r["means"][m] - v) > 5e-5:
            fail(f"{r['arm']} {m}: {r['means'][m]:.6f} != stored {v}")
d42 = [runs["DISCERN"][0]["per_query"][q]["MRR_mls"] - runs["GEAR"][0]["per_query"][q]["MRR_mls"] for q in TEST_Q]
p42 = signflip(d42)
if abs(p42 - sig["p_signflip"]) > 1e-12:
    fail(f"seed-42 sign-flip p {p42} != stored {sig['p_signflip']}")
print(f"gates passed for seed 42: G1 (Table 1, conventional table, p = {p42:.6f}), G2, G3, G4 (logs "
      f"{runs['GEAR'][0]['log']}, {runs['DISCERN'][0]['log']}), G5")
if SEED42_ONLY:
    sys.exit(0)

# ---- seeds 44 and 45 ----
for model in RUNS:
    for i, arm in enumerate(RUNS[model][1:], start=1):
        check_config(model, i)
        runs[model].append(read_run(arm))
allruns = [r for m in RUNS for r in runs[m]]
for a in range(len(allruns)):
    for b in range(a + 1, len(allruns)):
        same = [e for e in allruns[a]["preds"] if allruns[a]["preds"][e] == allruns[b]["preds"].get(e)]
        if same:
            fail(f"G6: {allruns[a]['arm']} and {allruns[b]['arm']} have identical predictions at epochs {same}")
if len({r["epochs"] for r in allruns}) != 1:
    fail("runs differ in their number of epochs")
print("gates passed for all six runs: G2-G6")
print("| model | seed | file | epochs | rule epoch | " + " | ".join(METRICS) + " |")
print("|---|---|---|---|---|" + "---|" * len(METRICS))
for model in RUNS:
    for s, r in zip(SEEDS, runs[model]):
        print(f"| {model} | {s} | {r['arm']} | {r['epochs']} | {r['rule_epoch']} | " + " | ".join(f"{r['means'][m]:.4f}" for m in METRICS) + " |")
mean = {model: {m: statistics.mean(r["means"][m] for r in runs[model]) for m in METRICS} for model in RUNS}
avg = {model: {q: statistics.mean(r["per_query"][q]["MRR_mls"] for r in runs[model]) for q in TEST_Q} for model in RUNS}
d = [avg["DISCERN"][q] - avg["GEAR"][q] for q in TEST_Q]
p = signflip(d)
pair = {s: statistics.mean(runs["DISCERN"][i]["per_query"][q]["MRR_mls"] - runs["GEAR"][i]["per_query"][q]["MRR_mls"] for q in TEST_Q)
        for i, s in enumerate(SEEDS)}
gain = mean["DISCERN"]["MRR_mls"] / mean["GEAR"]["MRR_mls"] - 1
gain_pub = mean["DISCERN"]["MRR_mls"] / 0.2162 - 1
gain_sailer = mean["DISCERN"]["MRR_mls"] / 0.2018 - 1
print("means of three runs (printed half-up to 3 decimals):")
for model in RUNS:
    print(f"  {model}: " + "  ".join(f"{m} {mean[model][m]:.6f} ({r3(mean[model][m])})" for m in METRICS))
print(f"MRR_mls DISCERN - GEAR per seed pair: " + ", ".join(f"s{s} {v:+.4f}" for s, v in pair.items()) +
      f" | all positive: {all(v > 0 for v in pair.values())}")
print(f"three-run means: DISCERN {mean['DISCERN']['MRR_mls']:.4f} vs GEAR {mean['GEAR']['MRR_mls']:.4f}, "
      f"delta {statistics.mean(d):+.4f}, relative {gain:+.1%}; sign-flip p = {p:.4f} (54 queries, {NPERM} permutations, seed 0)")
print(f"vs published GEAR MRR_mls 0.2162: {gain_pub:+.1%}; vs published SAILER 0.2018: {gain_sailer:+.1%}; "
      f"R@20 DISCERN {mean['DISCERN']['R@20']:.4f} vs published GEAR 0.4625")
out = {"source": "analysis/lc_three_runs.py v0.2; test predictions of three training runs per model (seeds 42, 44, 45) at the "
                 "epoch with the highest test R@20; case-level metrics of the released LeCaRDv2 evaluation. Values at full "
                 "precision; *_printed = half-up to three decimals from full precision.",
       "inputs_md5": INPUTS,
       "runs": {model: [{"seed": s, "file": r["arm"] + "_test_results.json", "log": r["log"], "epochs": r["epochs"],
                         "rule_epoch": r["rule_epoch"], **{m: r["means"][m] for m in METRICS}}
                        for s, r in zip(SEEDS, runs[model])] for model in RUNS},
       "mean_of_three": {model: {m: mean[model][m] for m in METRICS} for model in RUNS},
       "mean_of_three_printed": {model: {m: r3(mean[model][m]) for m in METRICS} for model in RUNS},
       "signflip_MRR_mls": {"n_queries": 54, "permutations": NPERM, "seed": 0, "delta": statistics.mean(d), "p": p},
       "per_seed_pair_delta_MRR_mls": {f"s{s}": v for s, v in pair.items()},
       "relative_gain_MRR_mls": {"vs_GEAR_retrained": gain, "vs_GEAR_published_0.2162": gain_pub,
                                 "vs_SAILER_published_0.2018": gain_sailer}}
json.dump(out, open(os.path.join(DATA, "lc_three_runs.json"), "w"), indent=1)
print("wrote", os.path.join(DATA, "lc_three_runs.json"))
