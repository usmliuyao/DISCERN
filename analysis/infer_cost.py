#!/usr/bin/env python3
"""infer_cost.py rev 2 — measured per-query inference cost of DISCERN's added stage, for the paper's
"Inference cost" subsection. Times the COMPUTATION, not GEAR's trainer wrapper, so it runs on a laptop
CPU with stock transformers instead of the pinned training environment.

rev 2 folds the Opus cold review (1 BLOCKER, 3 MAJOR, 10 MINOR), all applied:
  B1  the per-evaluation-pass table refresh was excluded from the headline and unmeasured by default.
      content_patch.py:140 refreshes E on the first reorder call of every evaluation pass, and every
      training step sets _c_dirty, so the refresh is unconditional, not optional. It is now measured by
      default at the size our own run logs report (1,463 distinct ELAM texts; log line
      "I9_CONTENT: docs registered = 1465 ids over 1463 distinct texts"), with the patch's own batching
      (chunks of 64, padding="longest", "".join(sentences)[:512]), and reported three ways: per document,
      per refresh, and amortised over the test queries of one evaluation pass.
  M2  the query text is now built as the release builds it: "".join(sentences)[:max_input_len] CHARACTERS
      (data_loaders.py:120, data_prepare.py:582) with padding="longest", not 512 tokens padded to 512.
  M3  each query is timed --reps times and the per-query median is kept; the reported spread is labelled
      for what it mixes, and min/max are recorded alongside the percentiles.
  M4  the scoring pass uses dec_in = cand[:, :-1] and gathers at cand[:, 1:1+L] with L = cand.len-1, as
      process_beams_input (model.py:92) and content_patch.py:143-148 do, so it runs 3 decoder positions
      rather than 4 and the summed score is the patch's s_ID.
  m5  the candidate->row resolution is inside the timed region.
  m6  the artefact records every parameter that determines the numbers.
  m7/m8  non-CPU devices synchronise around each timer, and every tensor is on the device.
  m9  the three unbacked docstring claims are gone. E's contents are random; that is stated here and in
      the paper. The row count is the registered count from the run logs.
  m11 the script asserts it recovered the requested number of query texts.
  m12 stdout carries the device and the machine.
  m13 the encoder-repeat factor is the beam count, not cand.shape[0].
  m14 batch size 1 is a disclosed choice; the release evaluates at batch size 2, which lowers both the
      absolutes and the ratio, so batch size 1 inflates the absolutes and is conservative for the ratio.

What is timed, per query, batch size 1, no_grad, fp32:
  stage A  (baseline, unchanged) constrained beam search, num_beams = 30, num_return_sequences = 30,
           identifier length read from the release, with a prefix-allowed-tokens function built from the
           release's own tree; the cold review verified this produces tensors identical to the released
           DecodeTreeLogitsProcess.
  stage B  (added by DISCERN, as released) one encoder pass over the query, one teacher-forced decoder
           pass over the 30 decoded identifiers, 30 candidate-row lookups and 30 cosines.
  stage B' the same scoring reusing the encoder states the decoding pass already produced, which
           separates the method's inherent cost from the redundant encoder pass in the released patch.
  stage T  one table refresh, with the patch's own batching, at the registered table size.

NOT timed: training, tokenisation, the release's decode_tree_decode_batch (excluded from A and B alike),
and the baseline paper's A6000 figures, which are different hardware and not comparable.

Run:  python3 sniff/infer_cost.py --n 147 --reps 3 --out sniff/infer_cost.json
"""
import argparse, json, os, platform, statistics, time

import torch
import transformers
from transformers import AutoTokenizer, T5ForConditionalGeneration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "pretrain_models", "Randeng-T5-77M-MultiTask-Chinese")
ELAM = os.path.join(ROOT, "GEAR", "dataset", "ELAM", "ELAM_key_src")
SEQ = os.path.join(ROOT, "GEAR", "Seq_ids", "ELAM", "decode_tree")
NUM_BEAMS, MAX_IN = 30, 512          # ex/config/ELAM/GO.json
REFRESH_CHUNK = 64                   # content_patch.py batching
REGISTERED_TEXTS = 1463              # our own run log: "1465 ids over 1463 distinct texts"


def pctl(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p
    lo = int(k); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarise(xs):
    return {"n": len(xs), "median_ms": statistics.median(xs), "mean_ms": statistics.fmean(xs),
            "min_ms": min(xs), "max_ms": max(xs), "p2.5_ms": pctl(xs, 0.025), "p97.5_ms": pctl(xs, 0.975)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=147, help="queries to time (147 = the ELAM test set)")
    ap.add_argument("--reps", type=int, default=3, help="timed repeats per query; the median is kept")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=os.path.join(ROOT, "sniff", "infer_cost.json"))
    ap.add_argument("--table_cases", type=int, default=REGISTERED_TEXTS,
                    help="documents in one table refresh; 0 skips it")
    a = ap.parse_args()
    dev = a.device

    def sync():
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        elif dev.startswith("mps"):
            torch.mps.synchronize()

    def timed(fn, *args):
        sync(); t0 = time.perf_counter(); out = fn(*args); sync()
        return (time.perf_counter() - t0) * 1e3, out

    for p in (MODEL, ELAM, SEQ):
        assert os.path.isdir(p), f"missing {p}"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = T5ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.float32)
    model.eval().to(dev)

    # --- released identifier structure, from the release's own prebuilt index --------------------
    docids = json.load(open(os.path.join(SEQ, "2New.json")))
    idx = json.load(open(os.path.join(SEQ, "index.json")))
    charges = [k for k, v in idx.items() if len(v) == 2]
    paths = [list(map(int, s.split("_"))) for s in docids.values()]
    assert paths and len({len(p) for p in paths}) == 1, "identifier paths are not of uniform length"
    ID_LEN = len(paths[0])
    tree = {}
    for p in paths:
        for i in range(1, len(p)):
            tree.setdefault(tuple(p[:i]), set()).add(p[i])
    key_to_row = {tuple(p): i for i, p in enumerate(paths)}

    def allowed(batch_id, input_ids):
        s = tree.get(tuple(int(x) for x in input_ids.tolist()))
        return sorted(s) if s else [1]

    # --- released ELAM test queries, built as the release builds them ---------------------------
    ids = json.load(open(os.path.join(ELAM, "test_set.json")))
    sents = json.load(open(os.path.join(ELAM, "atomicId_sentences_dict_noh.json")))
    assert isinstance(ids, list), "test_set.json is expected to be a list of atomic ids"
    want = min(a.n, len(ids))
    texts = []
    for i in ids[:want]:
        s = sents[i]
        texts.append(("".join(s) if isinstance(s, list) else str(s))[:MAX_IN])   # CHARACTERS, as the release
    assert len(texts) == want and all(texts), "did not recover the requested query texts"
    enc = [{k: v.to(dev) for k, v in
            tok(t, max_length=MAX_IN, truncation=True, padding="longest", return_tensors="pt").items()}
           for t in texts]
    tok_lens = [int(e["attention_mask"].sum()) for e in enc]
    print(f"[data] device {dev}; {len(texts)} queries, {len(charges)} charges, {len(paths)} identifiers, "
          f"tree nodes {len(tree)}, identifier length {ID_LEN}, query tokens median "
          f"{statistics.median(tok_lens):.0f} (min {min(tok_lens)}, max {max(tok_lens)})")

    def stage_a(e):
        return model.generate(input_ids=e["input_ids"], attention_mask=e["attention_mask"],
                              num_beams=NUM_BEAMS, num_return_sequences=NUM_BEAMS,
                              max_length=ID_LEN, do_sample=False, early_stopping=True,
                              prefix_allowed_tokens_fn=allowed)

    d = model.config.d_model
    # one row per registered case text; only the SHAPE affects wall time, so the rows are random.
    E = torch.nn.functional.normalize(torch.randn(len(paths), d), dim=-1).to(dev)

    def stage_b(e, cand, reuse_h=None):
        h = (reuse_h if reuse_h is not None else
             model.encoder(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).last_hidden_state)
        q = torch.nn.functional.normalize(
            (h * e["attention_mask"].unsqueeze(-1)).sum(1) /
            e["attention_mask"].sum(1, keepdim=True).clamp(min=1.0), dim=-1)
        L = cand.shape[1] - 1
        out = model(encoder_outputs=(h.repeat_interleave(NUM_BEAMS, dim=0),),
                    attention_mask=e["attention_mask"].repeat_interleave(NUM_BEAMS, dim=0),
                    decoder_input_ids=cand[:, :-1])
        lp = torch.log_softmax(out.logits[:, :L], dim=-1)
        _ = lp.gather(-1, cand[:, 1:1 + L].unsqueeze(-1)).squeeze(-1).sum(-1)      # the patch's s_ID
        rows = torch.tensor([key_to_row.get(tuple(int(x) for x in r.tolist()), 0)
                             for r in cand], device=dev)                            # per-query resolution
        _ = (E[rows] @ q.T).squeeze(-1) / 0.1                                       # 30 cosines
        return None

    with torch.no_grad():
        timed(stage_a, enc[0])                                                      # warm-up
        ta, cands = [], []
        for e in enc:
            reps = [timed(stage_a, e) for _ in range(a.reps)]
            ta.append(statistics.median(r[0] for r in reps)); cands.append(reps[-1][1].detach())
        timed(stage_b, enc[0], cands[0])                                            # warm-up
        tb = [statistics.median(timed(stage_b, e, c)[0] for _ in range(a.reps))
              for e, c in zip(enc, cands)]
        hs = [model.encoder(input_ids=e["input_ids"],
                            attention_mask=e["attention_mask"]).last_hidden_state for e in enc]
        timed(stage_b, enc[0], cands[0], hs[0])                                     # warm-up
        tb2 = [statistics.median(timed(stage_b, e, c, h)[0] for _ in range(a.reps))
               for e, c, h in zip(enc, cands, hs)]

        refresh = None
        if a.table_cases > 0:
            held = set(ids)
            keys = [k for k in sents if k not in held][: a.table_cases]
            tx = [("".join(sents[k]) if isinstance(sents[k], list) else str(sents[k]))[:MAX_IN]
                  for k in keys]

            def chunk(batch):
                be = {k: v.to(dev) for k, v in
                      tok(batch, max_length=MAX_IN, truncation=True, padding="longest",
                          return_tensors="pt").items()}
                return model.encoder(input_ids=be["input_ids"], attention_mask=be["attention_mask"])

            timed(chunk, tx[:REFRESH_CHUNK])                                        # warm-up
            per_chunk = [timed(chunk, tx[i:i + REFRESH_CHUNK])[0]
                         for i in range(0, len(tx), REFRESH_CHUNK)]
            total = sum(per_chunk)
            refresh = {"documents": len(tx), "chunk": REFRESH_CHUNK, "chunks": len(per_chunk),
                       "total_ms": total, "per_document_ms": total / len(tx),
                       "per_test_query_ms": total / len(texts),
                       "note": "one refresh; content_patch.py runs one per evaluation pass"}

    res = {"device": dev, "machine": platform.platform(), "torch": torch.__version__,
           "transformers": transformers.__version__, "threads": torch.get_num_threads(),
           "num_beams": NUM_BEAMS, "max_input_len_chars": MAX_IN, "identifier_len": ID_LEN,
           "max_length_used": ID_LEN, "padding": "longest", "batch_size": 1, "tau": 0.1,
           "table_rows": len(paths), "table_rows_are_random": True,
           "queries": len(texts), "reps_per_query": a.reps,
           "query_tokens": {"median": statistics.median(tok_lens), "min": min(tok_lens),
                            "max": max(tok_lens)},
           "stage_A_baseline_decode": summarise(ta),
           "stage_B_discern_added": summarise(tb),
           "stage_B_reusing_encoder_states": summarise(tb2),
           "per_query_total": summarise([x + y for x, y in zip(ta, tb)]),
           "overhead_ratio_B_over_A": statistics.median(tb) / statistics.median(ta),
           "overhead_ratio_B_reuse_over_A": statistics.median(tb2) / statistics.median(ta),
           "table_refresh": refresh,
           "interval_meaning": "p2.5/p97.5 are across queries; each query is the median of "
                               f"{a.reps} timed repeats, so the spread mixes query length with "
                               "run-to-run noise"}
    if refresh:
        res["overhead_ratio_with_one_refresh_over_A"] = (
            (statistics.median(tb) + refresh["per_test_query_ms"]) / statistics.median(ta))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print(f"[ok] {a.out}")


if __name__ == "__main__":
    main()
