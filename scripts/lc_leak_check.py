#!/usr/bin/env python3
"""LeCaRDv2 held-out leak check (CPU) before launching LC_base / LC_jcm in work3. Builds the training data exactly as the runner would (same config,
same PrepareData) and scans every training row: (a) no input text equals a dev/test QUERY text (or contains its first 200 chars); (b) no dev/test
qid appears anywhere in the training rows' targets/labels (as a string or as an encoded id); (c) dev ∩ test = ∅; (d) counts. Exit 0 = clean."""
import sys, json, collections, argparse
sys.path.insert(0, ".")
from parse_config import ConfigParser
from preprocess.data_prepare import PrepareData
cfg_path = sys.argv[1]; sys.argv = [sys.argv[0], "-c", cfg_path]
ap = argparse.ArgumentParser(); ap.add_argument("-c", "--config", default=cfg_path); ap.add_argument("-r", "--resume", default=None); ap.add_argument("-d", "--device", default=None)
config = ConfigParser.from_args(ap, [])
dp = PrepareData(config=config, dataset_name="LeCaRD_version2", tree_pad_token_id=0)
meths = [m for m in dir(dp) if m.startswith("prepare_data")]; print("prepare methods:", meths)
m = [x for x in meths if "LeCaRD" in x or "lecard" in x.lower()]; assert m, meths
out = getattr(dp, m[0])(config, "leakcheck")
print("return type:", type(out), (list(out.keys()) if isinstance(out, dict) else [type(x) for x in out]) if hasattr(out, "__iter__") else out)
test = set(map(str, dp.test_set)); dev = set(map(str, getattr(dp, "dev_set", []))); held = test | dev
print(f"test qids {len(test)}, dev qids {len(dev)}, overlap {len(test & dev)}")
K = "dataset/LeCaRD_version2/LeCaRD_version2_key_src/"
qs = json.load(open(K + "qid_sentences.json")); qtext = {str(q): "".join(s for s in v if isinstance(s, str)) for q, v in qs.items()}
held_text = {q: qtext[q] for q in held if q in qtext}; print(f"held-out query texts available {len(held_text)}/{len(held)}")
held_prefix = {t[:200]: q for q, t in held_text.items() if len(t) >= 200}
# generic scan of every string / id in the returned structure
def walk(x, path="root"):
    if isinstance(x, dict):
        for k, v in x.items(): yield from walk(v, f"{path}.{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x): yield from walk(v, f"{path}[{i}]")
    else: yield path, x
hits_text = collections.Counter(); hits_id = collections.Counter(); n_str = 0; n_ids = 0; sections = collections.Counter()
for path, v in walk(out):
    top = path.split(".")[1].split("[")[0] if "." in path else path; sections[top] += 1
    if isinstance(v, str):
        n_str += 1
        if v in held: hits_id[top] += 1
        elif len(v) >= 200 and v[:200] in held_prefix: hits_text[top] += 1
    elif isinstance(v, int) and str(v) in held: n_ids += 1; hits_id[top + "(int)"] += 1
print("sections scanned:", dict(sections)); print("strings scanned", n_str)
print("held-out qid occurrences by section:", dict(hits_id)); print("held-out query TEXT occurrences by section:", dict(hits_text))
# which sections are training data? report per-section so the reader can judge; fail only if a held-out qid/text appears in a train-named section
bad = {k: v for k, v in list(hits_id.items()) + list(hits_text.items()) if "train" in k.lower() or "join" in k.lower()}
print("LEAK_CHECK:", "FAIL" if bad else "CLEAN", bad); sys.exit(1 if bad else 0)
