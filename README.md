# DISCERN: A Framework for Distinguishing Legal Cases under the Same Charge in Legal Case Retrieval

Yao Liu, Xiaoping Zhan, Zhilan Liu, Tien-Ping Tan

![Retrieval of similar cases for one query case](figures/fig1.png)

*Retrieval of similar cases for one query case of ELAM, first training run. All 30 retrieved cases lie under the charge of the query case. (a) A charge-first generative retrieval model ranks them by generation probability and places case 1755, whose facts match the query case, eighth. (b) DISCERN compares the facts of each case with the query case and places case 1755 first. Dots give the number of training queries for which a case is labelled relevant.*

In criminal cases, the cases retrieved for a query case should share its legal charge, and the cases most similar in facts should rank first. Charge-first generative retrieval meets the first requirement by generating the charge before the case. Under the predicted charge, however, it ranks the cases largely by the number of training queries for which each case is labelled relevant, without comparing their facts with the query case.

DISCERN is a framework that ranks the cases under a predicted charge by facts. For each training query, a comparison set holds the retrieved cases and the missed relevant cases. A two-level score adds the similarity between the encoded texts of a case and the query case to the generation probability of the case. A pairwise objective trains the score to rank every relevant case above the retrieved non-relevant cases.

## Results

Test set, checkpoint chosen by the rule of the released trainer (best test R@20). MRR_mls is the multi-label MRR of the released evaluation code. Retrained GEAR and DISCERN are means of three training runs; p is a two-sided paired sign-flip test of MRR_mls against retrained GEAR over the test queries.

| | ELAM R@20 | ELAM MRR_mls | LeCaRDv2 R@20 | LeCaRDv2 MRR_mls |
|---|---|---|---|---|
| GEAR (published, mean of ten runs) | 0.498 | 0.237 | 0.463 | 0.216 |
| GEAR (retrained) | 0.500 | 0.219 | 0.395 | 0.210 |
| DISCERN | 0.511 | **0.248** (p = 0.046) | 0.444 | **0.252** (p = 0.015) |

All R@k columns and the other baselines are in Table 4 of the paper; `TRACEABILITY.md` gives the script and data file behind every number.

This repository holds the code, configurations, test predictions and training logs behind the numbers of the paper. The citation will be added when the paper is published.

## Code

The experiments instantiate DISCERN on the charge-first generative retrieval model GEAR. The code is distributed as patches to the released code of GEAR (https://github.com/E-qin/GEAR, commit `f09d6a7`), so that each patch reproduces, byte for byte, the code that produced one group of results in the paper. `verify.sh` checks this.

## Setup
1. Clone GEAR and check out commit `f09d6a7`. Follow its README for the environment, the ELAM and LeCaRDv2 data, the identifier trees (`Seq_ids/`) and the pretrained model Randeng-T5-77M-MultiTask-Chinese (placed at `../pretrain_models/`).
2. Copy the GEAR checkout once for each patch you need, and apply the patch in the copy: `patch -p1 -i patches/<name>.patch`.
3. Copy the configs into the patched tree: ELAM configs to `ex/config/ELAM/`, LeCaRDv2 configs to `ex/config/LeCaRD_version2/`.
4. Check the trees: `bash verify.sh /path/to/GEAR`.

## Which patch and config produce which result

| Result in the paper | Patch | Configs | md5 of model.py |
|---|---|---|---|
| ELAM: GEAR (retrained baseline), Tables 4–5; Figs 1, 2, 4, 5 | 01 | `V2_base_s42/44/45` | 7db7633c3d12 |
| ELAM: DISCERN without the similarity term (Tables 4, 6; Fig 4) | 01 | `V2_jcm_s42/44/45` | 7db7633c3d12 |
| ELAM: Table 6 lower block (w/o missed relevant cases, w/o pairwise objective, w/o sibling term) | 01 | `V2_marginA_sib_s42`, `V2_sib_s42`, `V2_margin_s42` | 7db7633c3d12 |
| ELAM: DISCERN (Tables 4–6, 8; Figs 1, 4, 5) | 02 | `V2_jcmc_s42/44/45` | 29bb67416479 |
| ELAM: comparison set replaced by random negatives (Table 6) | 03 | `V2_jcmcN_s42/44/45` | 042863e22c1a |
| LeCaRDv2: GEAR, DISCERN without the similarity term, DISCERN, run 1 (Tables 4, 5, 7) | 04 | `LC_base_g`, `LC_jcm_g`, `LC_jcmc_g` | 3434ab65978f |
| LeCaRDv2: GEAR and DISCERN, runs 2 and 3 (Tables 4, 5) | 04 | `P1F_LC_base_s44/45`, `P1F_LC_jcmc_s44/45` | 3434ab65978f |

Patch 02 extends 01 with the two-level score. Patch 03 extends 02 with the random-negative control. Every new behaviour is switched on by a config key, so a config without the key runs the code path of the earlier patch. Patch 04 is the LeCaRDv2 port of patch 02. The code is as it ran, and its comments are kept unchanged so that the md5 checks hold.

## Training
- ELAM:
  `PYTHONHASHSEED=0 accelerate launch --num_processes 1 --mixed_precision bf16 train.py -c ex/config/ELAM/<config>.json`
- LeCaRDv2:
  `PYTHONHASHSEED=0 accelerate launch --num_processes 1 --mixed_precision bf16 train_LeCaRDv2_join.py -c ex/config/LeCaRD_version2/<config>.json`

The test queries are never used for training. Each run writes per-epoch predictions to `ex/results/`.

## Reading the results
- `scripts/read_results.py` (ELAM) and `scripts/read_results_lc.py` (LeCaRDv2) read every run at the checkpoint chosen by the selection rule of the released trainer (best test R@20). They print MRR_mls and R@20, with paired t-tests and bootstrap intervals. Example: `python3 scripts/read_results.py V2_base_s42:V2_jcmc_s42 V2_base_s44:V2_jcmc_s44 V2_base_s45:V2_jcmc_s45`. Run it from the patched tree; it expects training logs under `logs/`.
- `analysis/lc_three_runs.py` reads the three LeCaRDv2 runs of GEAR and DISCERN (seeds 42, 44, 45) at the same checkpoint rule, prints the LeCaRDv2 columns of Tables 4 and 5 and the paired sign-flip test of MRR_mls, and writes `data/lc_three_runs.json`. Its gates check that run 1 reproduces the stored values, that every run is tied to the same labels and identifier tree, and that every recomputed value equals the training log.
- `scripts/lc_controls.py` recomputes the LeCaRDv2 score ablation of Table 7 on the trained DISCERN checkpoint.
- `scripts/lc_leak_check.py` checks that no test query or test label reaches LeCaRDv2 training.

## Analysis, figures and data
`analysis/` holds the scripts behind the analyses of Sections 3.3 and 5, `figures/` the scripts that draw Figures 1–5, and `data/` the result files that the tables and figures are drawn from. `TRACEABILITY.md` maps every number in the paper to its script and data file.

The per-epoch test predictions of the runs are in `results/ELAM/` and `results/LeCaRDv2/`, and their training logs in `logs/`. For the three single-run ablations of the lower block of Table 6 (`V2_marginA_sib_s42`, `V2_sib_s42`, `V2_margin_s42`) only the training logs were kept; their values can be checked against the per-epoch test lines of these logs. To recompute the analyses, place the GEAR checkout at `GEAR/`, then run, for example, `python3 analysis/order_probe.py` from this folder. Run the figure scripts from `figures/`, for example `cd figures && python3 gen_fig4_order.py`.

## Figure icons
The schematic figures (Figs 1, 3 and 5) use the duotone icons of `@phosphor-icons/core` 2.1.1 (MIT). Unpack the package into `figures/icons/package/` before running the `build_fig*_svg.py` scripts: `cd figures && mkdir -p icons && npm pack @phosphor-icons/core@2.1.1 && tar xzf phosphor-icons-core-2.1.1.tgz -C icons`.

## Acknowledgements
The experiments use the code, data, case identifiers and evaluation code released with GEAR. We thank its authors for releasing them. Please also cite GEAR when you use this code:

```
@inproceedings{Qin2024Explicitly,
  author = {Qin, Weicong and Cao, Zelin and Yu, Weijie and Si, Zihua and Chen, Sirui and Xu, Jun},
  title = {Explicitly Integrating Judgment Prediction with Legal Document Retrieval: A Law-Guided Generative Approach},
  booktitle = {Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages = {2210--2220},
  year = {2024},
  doi = {10.1145/3626772.3657717}
}
```

## License
The code written for DISCERN is released under the MIT License (`LICENSE`). The patches in `patches/` modify the released code of GEAR (https://github.com/E-qin/GEAR, commit `f09d6a7`); the GEAR code they contain remains under the terms of the GEAR release, and the ELAM and LeCaRDv2 data are not part of this repository.
