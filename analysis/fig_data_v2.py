#!/usr/bin/env python3
"""Data for the v2.3 figures (running example lists per arm and seed).
For the running-example query: the decoded list (distinct cases, in order) of every arm and seed, each case with its
leaf, sanitized training exposure, relevance grade, and its whole-list exposure profile.
Writes paper1_jcm/paper_journal/figures/data/example_lists.json."""
import json, sys
sys.path.insert(0, "sniff")
from order_probe import ELAM, id_map, labels_elam, qids_of
grade, held = labels_elam(ELAM["key"])
e = {}
for q, g in grade.items():
    if q in held: continue
    for c in g:
        if c in held: continue
        e[c] = e.get(c, 0) + 1
i2c = id_map(ELAM["tree"])
ex = json.load(open("paper1_jcm/paper_journal/figures/data/running_example_elam.json"))
Q = ex["query_id"]
NAMES = {"4bb6aab2-bdb2-052f-ba07-9905c5903e3a": "highest grade", "b3772d0f-7c5f-e6cb-a2e6-78f9ac7b7cb9": "tour guide",
         "7ca8bd74-3eab-8e7d-e087-0dd460999a82": "bathhouse"}
leaf = {}
for ident, c in i2c.items():
    leaf.setdefault(c, ident.split("_")[2])
out = {"query": Q, "relevant": {c: {"grade": g, "exposure": e.get(c, 0), "leaf": leaf.get(c)} for c, g in grade[Q].items()},
       "names": NAMES, "lists": {}}
for name, path, ep in ELAM["arms"]:
    rec = json.load(open(path))[str(ep)]
    for plist, q in zip(rec["pred"], qids_of(rec)):
        if q != Q: continue
        seen = []
        for x in plist:
            c = i2c.get(x) if isinstance(x, str) else None
            if c and c not in seen: seen.append(c)
        out["lists"][name] = [{"case": c, "leaf": leaf.get(c), "exposure": e.get(c, 0), "grade": grade[Q].get(c, 0),
                               "name": NAMES.get(c, "")} for c in seen]
for k, v in out["lists"].items():
    hg = next((i + 1 for i, r in enumerate(v) if r["grade"] == 2), None)
    print(k, "len", len(v), "highest-grade rank", hg, "top12 exposure", [r["exposure"] for r in v[:12]])
json.dump(out, open("paper1_jcm/paper_journal/figures/data/example_lists.json", "w"), ensure_ascii=False, indent=1)
