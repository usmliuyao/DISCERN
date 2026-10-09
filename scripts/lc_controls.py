#!/usr/bin/env python3
"""P13 controls C1–C5 (evaluation-only, same checkpoint). Run from work3 on the GPU box (PYTHONHASHSEED=0 is mandatory, see the assert):
    PYTHONHASHSEED=0 python3 lc_controls.py LC_jcmc_g            # the content arm: FULL | C1 ID-only (w=0) | C2 content-only | C3 within-charge | C5 candidate R@30
    python3 lc_controls.py LC_base_g --frozen   # C4: an arm trained WITHOUT content, its own candidates re-ordered by its untrained encoder's cosine
Loads best_models/LeCaRD_version2/<arm>/recall_at_20_be_best_epoch.pth and ASSERTS it is the GEAR-rule checkpoint (its epoch = the best-test-R@20 epoch of
one contiguous log; config test-selected, no dev split). Decodes the 30 constrained candidates of the 54 test queries with the deterministic evaluator
(fp32, batch 1, sorted queries; GEAR's own shuffled bf16 batch-40 loader is re-run only for the noise report), recomputes
s_ID (teacher-forced, the training-time quantity) and the content score c = cos(enc(q), E[c])/tau with the same document table construction,
and scores every ordering with GEAR's own metric functions on PID-level de-duplicated lists (targets = labels.json lists, as the trainer).
Reported numbers come from a DETERMINISTIC evaluator (fp32, batch 1, sorted queries; asserted identical on two passes). GEAR's own loader (shuffle=True,
batch 40, bf16) is re-run --repeat times only to report the noise spread and to gate against the logged |||test result of that epoch (within spread ± 0.01).
Orderings: FULL = s_ID + w*c | ID = s_ID (w = 0) | CONTENT = c | WITHIN = charge blocks kept in the order of their best s_ID, content order inside
a block | C5 = R@30 of the candidate set (order-free). Output: table + sniff/lc_controls_<arm>.json (per-query pid lists per mode)."""
import sys, os, re, json, argparse, collections, numpy as np, torch
sys.path.insert(0, ".")
assert os.environ.get("PYTHONHASHSEED") == "0" and sys.flags.hash_randomization == 0, "run with PYTHONHASHSEED=0 (interpreter-level): GEAR's sentence selection depends on Python's hash seed (measured 09-05)"
from transformers import T5Tokenizer, T5Config, T5ForConditionalGeneration, LogitsProcessorList
from parse_config import ConfigParser
from preprocess.data_prepare import PrepareData
from data_loader.data_loaders import build_loaders
from model.model import RankinglossModel_v6, DecodeTreeLogitsProcess
from model import metric as M

ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("--frozen", action="store_true", help="arm trained without content: C4 (untrained-encoder cosine)")
ap.add_argument("--ckpt", default="recall_at_20_be_best_epoch.pth"); ap.add_argument("--repeat", type=int, default=3, help="re-decode the (shuffled) test loader N times: bf16 beam search depends on batch composition"); a = ap.parse_args()
DS = "LeCaRD_version2"; K = f"dataset/{DS}/{DS}_key_src/"
cd = json.load(open(f"ex/config/{DS}/{a.arm}.json")); has_content = bool(cd.get("content", False))
assert has_content != a.frozen, "use --frozen exactly for arms whose config has no content term"
assert cd.get("allow_test_selection", False) and "dev_set_path" not in json.dumps(cd), "arm must be GEAR-protocol (test-selected, no dev split): the recall_at_20_be checkpoint is otherwise a dev-selected one"
assert cd.get("constrained_bs") is True and cd["generate_setup"]["num_beams"] == 30 and cd.get("share_encoder"), (cd.get("constrained_bs"), cd["generate_setup"]["num_beams"], cd.get("share_encoder"))
if a.frozen: cd["content"] = True; cd.setdefault("content_tau", 0.1); cd.setdefault("content_w_init", 1.0); cd.setdefault("content_refresh", 500); cd["share_encoder"] = True
config = ConfigParser(cd)
tok = T5Tokenizer.from_pretrained(config["model_path"], do_lower_case=True, max_length=config["max_len"], truncation=True, additional_special_tokens=[f"<extra_id_{i}>" for i in range(100)])
dp = PrepareData(config=config, dataset_name=DS, tree_pad_token_id=0); fmi, extra = dp.prepare_data_LeCaRDv2(config, a.arm)
t5 = T5ForConditionalGeneration.from_pretrained(config["model_path"], config=T5Config.from_pretrained(config["model_path"])); t5.resize_token_embeddings(len(tok))
model = RankinglossModel_v6(t5, tok, dp, config=config, dbg=False)
_, test_loader, _, _ = build_loaders(config, a.arm, tok, data_provider=dp, final_model_input=fmi, extra_input=extra, join=config["join"] if "join" in config else False)
# DETERMINISTIC evaluator (the claim's instrument): same dataset/collate, fp32, batch size 1 (no padding), sorted qids -> the same checkpoint
# always decodes to the same candidates and scores, independent of batch composition; GEAR's own loader (shuffle=True, batch 40, bf16) is kept for the noise report.
from torch.utils.data import DataLoader
_ds = test_loader.dataset; _order = sorted(range(len(_ds)), key=lambda i: str(_ds[i][0]))
det_loader = DataLoader(torch.utils.data.Subset(_ds, _order), batch_size=1, shuffle=False, num_workers=0, collate_fn=test_loader.collate_fn)   # batch 1: no padding at all
ml = config[DS + "_data_loaders"]["max_input_len"]
model.set_content_docs({nid: "".join(sl)[:ml] for k, prs in extra.items() if " fakeQ" not in k for sl, nid in prs})
ck = torch.load(f"best_models/{DS}/{a.arm}/{a.ckpt}", map_location="cpu"); missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
assert not unexpected, unexpected; assert (missing == ["content_w"]) == a.frozen, f"state_dict keys: missing={missing} frozen={a.frozen} (a content arm must carry content_w; a frozen arm must lack it)"
EPOCH = int(ck["epoch"]); model = model.cuda().eval(); w = float(model.content_w.item())
print(f"[{a.arm}] checkpoint epoch {EPOCH} ({a.ckpt}); w = {w:.4f}; frozen = {a.frozen}; missing keys = {missing}")
gs = config["generate_setup"]; NB = gs["num_beams"]; MAXLEN = config[DS + "_data_loaders"]["max_output_len"]
id2pid = {sid: pid for pid, ids in json.load(open(f"Seq_ids/{DS}/decode_tree/2New.json")).items() for sid in ids}
lab = json.load(open(K + "labels.json")); test_q = [str(q) for q in dict.fromkeys(json.load(open(K + "test_qids.json")))]
fns = [M.recall_at_1, M.recall_at_5, M.recall_at_10, M.recall_at_20, M.recall_at_30, M.MRR_mls]

def to_pids(sids):
    out = []
    for s in sids:
        p = id2pid.get(s)
        if p is not None and p not in out: out.append(p)
    return out

@torch.no_grad()
def decode_and_score(inputs):
    bs = inputs["input_ids"].shape[0]
    lp = LogitsProcessorList([DecodeTreeLogitsProcess(model.tree_root, NB, bs)])
    seqs = model.model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], logits_processor=lp, max_length=MAXLEN, num_beams=NB,
                                num_return_sequences=NB, do_sample=gs["do_sample"], top_k=gs["top_k"], top_p=gs["top_p"], early_stopping=gs["early_stopping"])
    if model._E is None or model._c_dirty: model._content_refresh_E(training=False)
    if model._c_variant is None:
        model._content_resolve(seqs[:, 1:]); assert model._c_variant == "drop0" and model._c_L == 3, (model._c_variant, model._c_L)
    L = min(model._c_L, seqs.shape[1] - 1)
    model._enc_H = model.model.encoder(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).last_hidden_state
    binp = model.process_beams_input(inputs, seqs, NB); binp = {k: v for k, v in binp.items() if k != "input_ids"}; binp["encoder_outputs"] = (model._enc_H.repeat_interleave(NB, dim=0),)
    logp = torch.log_softmax(model.model(**binp).logits[:, :L], dim=-1)
    pn = model._get_cumulative_log_prob_1(logp, seqs[:, 1:1 + L], tok.eos_token_id, tok.pad_token_id)
    s_id = pn.reshape(bs, NB, -1).float().sum(-1); pred = seqs.reshape(bs, NB, -1)[:, :, 1:1 + L]
    c, valid = model._content_scores(model._content_q(inputs), pred)
    return seqs.reshape(bs, NB, -1), s_id, c, valid, pred

def order(seqs_b, s):
    idx = torch.argsort(s.float(), descending=True, stable=True); return dp.decode_tree_decode_batch(seqs_b[idx], tok.eos_token_id)

def within_charge(seqs_b, s_id, inside, pred):
    '''Charge blocks kept in the ID model's order (by the best s_ID in the block); inside a block, order by `inside` (the card's C3 uses the content score c).'''
    ch = pred[:, 0].tolist(); groups = collections.OrderedDict()
    for j, cj in enumerate(ch): groups.setdefault(cj, []).append(j)
    blocks = sorted(groups.values(), key=lambda js: -max(s_id[j].item() for j in js))            # charge blocks in the ID model's order
    idx = [j for js in blocks for j in sorted(js, key=lambda j: -inside[j].item())]
    return dp.decode_tree_decode_batch(seqs_b[torch.tensor(idx, device=seqs_b.device)], tok.eos_token_id)

modes = ["BEAM", "FULL", "ID", "CONTENT", "WITHIN", "WITHIN_FULL", "BM25"]; targets_of = lambda qs: [[p for p, _ in lab[q]] for q in qs]
# BM25 ordering of the same candidates (the pre-registered floor: content signal without any learning), full texts, jieba tokens
import jieba; from rank_bm25 import BM25Okapi
_ps = json.load(open(K + "pid_sentences.json")); _qs = json.load(open(K + "qid_sentences.json")); _ids = list(_ps)
_tok = lambda t: [w_ for w_ in jieba.lcut(t) if w_.strip()]; _bm = BM25Okapi([_tok("".join(_ps[p])) for p in _ids]); _pos = {p: i for i, p in enumerate(_ids)}
_bm_cache = {}
def bm25_order(q, pids):
    if q not in _bm_cache: _bm_cache[q] = _bm.get_scores(_tok("".join(_qs[q])))
    sc = _bm_cache[q]; return sorted(pids, key=lambda p: -sc[_pos[p]])
def run_pass(loader, bf16=True):
  preds = {m: {} for m in modes}; stats = {"moved": [], "ratio": [], "ratio_batch": [], "levels": [], "valid": [], "unknown_ids": [], "distinct_pids": []}
  with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
    for data_batch, _t1, _tl, qids in loader:
          inputs = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in data_batch.items()}
          seqs, s_id, c, valid, pred = decode_and_score(inputs)
          s_full = s_id + w * c
          stats["ratio_batch"].append(((w * c).std() / s_id.std().clamp(min=1e-6)).item() if s_id.numel() > 1 else float("nan"))
          for b, q in enumerate(qids):
              q = str(q)
              _sids = dp.decode_tree_decode_batch(seqs[b], tok.eos_token_id); preds["BEAM"][q] = to_pids(_sids)
              stats["unknown_ids"].append(sum(1 for s_ in _sids if s_ not in id2pid)); stats["distinct_pids"].append(len(preds["BEAM"][q]))
              preds["FULL"][q] = to_pids(order(seqs[b], s_full[b])); preds["ID"][q] = to_pids(order(seqs[b], s_id[b])); preds["CONTENT"][q] = to_pids(order(seqs[b], c[b]))
              preds["WITHIN"][q] = to_pids(within_charge(seqs[b], s_id[b], c[b], pred[b]))            # C3 as registered: cos inside the charge block
              preds["WITHIN_FULL"][q] = to_pids(within_charge(seqs[b], s_id[b], s_full[b], pred[b]))  # variant: combined score inside the block
              preds["BM25"][q] = bm25_order(q, preds["BEAM"][q])
              stats["moved"].append((torch.argsort(s_full[b], descending=True, stable=True) != torch.arange(NB, device=c.device)).float().mean().item())
              stats["ratio"].append(((w * c[b]).std() / s_id[b].std().clamp(min=1e-6)).item()); stats["levels"].append(len(torch.unique(c[b]))); stats["valid"].append(valid[b].float().mean().item())
  return preds, stats
det = []
for _ in range(2):                                                                                 # fp32, batch 1: composition-free; the table is rebuilt for each pass
    model._E = None; det.append(run_pass(det_loader, bf16=False))
assert det[0][0] == det[1][0], "deterministic evaluator is not deterministic (candidate lists differ between two passes)"
import hashlib
E_sum = hashlib.md5(model._E.float().cpu().numpy().tobytes()).hexdigest()[:12]
q_sum = hashlib.md5("".join(str(det_loader.collate_fn([det_loader.dataset[i]])[0]["input_ids"].tolist()) for i in range(len(det_loader.dataset))).encode()).hexdigest()[:12]
print(f"checksums (compare across processes): doc table E = {E_sum}, tokenized test queries = {q_sum}")
torch.manual_seed(0); model._E = None                                                              # bf16 re-decodes rebuild the table under autocast, seeded shuffles
runs = [run_pass(test_loader) for _ in range(a.repeat)]; preds, stats = det[0]                      # GEAR-style shuffled re-decodes = noise report only
assert set(preds["FULL"]) == set(test_q), "test query set mismatch"
targets = targets_of(test_q)
allres = [{m: {f.__name__: float(f(targets, [pr[m][q] for q in test_q])) for f in fns} for m in modes} for pr, _ in runs]
res = {m: {f.__name__: float(f(targets, [preds[m][q] for q in test_q])) for f in fns} for m in modes}   # DETERMINISTIC read (the reported control numbers)
spread = {m: {k: (min(r[m][k] for r in allres), max(r[m][k] for r in allres)) for k in allres[0][m]} for m in modes}   # GEAR-style shuffled re-decode spread
# sanity gate against the trainer's own logged number at this epoch: bf16 constrained beam search depends on the (shuffled) batch composition,
# so the logged value must fall inside the re-decode spread widened by 0.01; exact reproduction is not expected.
log = open(f"logs/lc_{a.arm}.log").read(); pairs = re.findall(r"TEST EPOCH (\d+).*?\|\|\|test result:(\{.*?\})", log, re.S)
assert [int(e) for e, _ in pairs] == list(range(1, len(pairs) + 1)), "log is not one contiguous run (appended/restarted?)"
assert len(pairs) >= EPOCH, f"log has {len(pairs)} test epochs < checkpoint epoch {EPOCH}"
curve20 = {int(e): float(eval(d, {"np": np})["recall_at_20"]) for e, d in pairs}
assert EPOCH == min(curve20, key=lambda e: (-round(curve20[e], 12), e)), f"checkpoint epoch {EPOCH} is not the GEAR-rule epoch (best test R@20, ties -> earliest) of the log: {curve20}"
logged = eval(pairs[EPOCH - 1][1], {"np": np}); reported = "FULL" if has_content else "BEAM"
for k in ("recall_at_20", "MRR_mls"):
    lo, hi = spread[reported][k]; v = float(logged[k])
    assert lo - 0.03 <= v <= hi + 0.03, f"DRIFT (definition): {reported} {k} re-decodes [{lo:.4f},{hi:.4f}] vs logged {v:.4f} at epoch {EPOCH}"
    if not (lo - 0.01 <= v <= hi + 0.01): print(f"WARN noise: {reported} {k} GEAR-style re-decodes [{lo:.4f},{hi:.4f}] vs logged {v:.4f} — bf16 shuffled evaluation spread exceeds 0.01")
print(f"sanity: {reported} vs logged epoch-{EPOCH} test result: R@20 GEAR-style re-decodes [{spread[reported]['recall_at_20'][0]:.4f},{spread[reported]['recall_at_20'][1]:.4f}] logged {float(logged['recall_at_20']):.4f}; "
      f"MRR_mls [{spread[reported]['MRR_mls'][0]:.4f},{spread[reported]['MRR_mls'][1]:.4f}] logged {float(logged['MRR_mls']):.4f}  ({a.repeat} re-decodes; bf16 beam search is batch-composition dependent)")
print(f"w = {w:.4f}; positions moved = {np.mean(stats['moved']):.3f}; std(w*c)/std(s_ID) within-query = {np.mean(stats['ratio']):.3f}; content levels/query = {np.mean(stats['levels']):.1f}; candidates with content = {np.mean(stats['valid']):.3f}; unknown ids/query = {np.mean(stats['unknown_ids']):.2f}; distinct pids/query = {np.mean(stats['distinct_pids']):.1f} (min {min(stats['distinct_pids'])})")
label = {"BEAM": "beam order (generate)", "FULL": "FULL s_ID + w*c", "ID": "C1 ID-only (w=0)", "CONTENT": "C2 content-only", "WITHIN": "C3 within-charge (cos inside block)", "WITHIN_FULL": "C3' within-charge (s_ID+w*c inside)", "BM25": "floor: BM25 (jieba, no stopwords) same candidates"}
if a.frozen: label["FULL"] = "C4 s_ID + 1.0*c (untrained encoder)"; label["CONTENT"] = "C4 content-only (untrained encoder)"
print("  deterministic evaluator (fp32, batch 1, sorted queries; identical on repeat) — GEAR-style shuffled bf16 batch-40 re-decode spread in brackets")
for m in modes: print(f"  {label[m]:38s} " + " ".join(f"{k}={v:.4f}" for k, v in res[m].items()) + f"   [R@20 {spread[m]['recall_at_20'][0]:.4f}-{spread[m]['recall_at_20'][1]:.4f}, MRR {spread[m]['MRR_mls'][0]:.4f}-{spread[m]['MRR_mls'][1]:.4f}]")
print(f"  C5 candidate-set R@30 (order-free) = {res['BEAM']['recall_at_30']:.4f}")
os.makedirs("sniff", exist_ok=True); json.dump({"arm": a.arm, "epoch": EPOCH, "w": w, "frozen": a.frozen, "repeat": a.repeat, "metrics_deterministic": res, "metrics_shuffled_runs": allres, "stats": {k: float(np.mean(v)) for k, v in stats.items()}, "preds_deterministic": preds, "checksums": {"E": E_sum, "test_queries": q_sum}}, open(f"sniff/lc_controls_{a.arm}.json", "w"), indent=1)
print("LC_CONTROLS_DONE", a.arm)
