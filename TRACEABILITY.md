# Where each number in the paper comes from

Every number in the paper is computed from the test predictions written by the training runs (one file per epoch under `ex/results/` of the patched tree), from the released ELAM and LeCaRDv2 data, or, for the published baseline rows, from Qin et al. (SIGIR 2024). Each run is read at the checkpoint the released trainer selects (best test R@20). Tables 4 and 5 and the significance tests give means over three training runs on each dataset (seeds 42, 44, 45; run 1 is seed 42). Table 7, the LeCaRDv2 column of Table 8 and the LeCaRDv2 panels of Figs 2 and 4 use run 1.

The prediction files are in `results/ELAM/` and `results/LeCaRDv2/` and the training logs in `logs/`. To recompute, place the GEAR checkout at `GEAR/`. Run the analysis scripts from this folder and the figure scripts from `figures/`.

| In the paper | Script | Data file |
|---|---|---|
| Table 3 (dataset statistics) | `analysis/data_facts.py` | `data/dataset_stats.json`, `data/data_facts.json` |
| Table 4 (overall performance) | `scripts/read_results.py` (ELAM), `analysis/lc_three_runs.py` (LeCaRDv2) | `data/table1_main.json` (ELAM, published rows), `data/lc_three_runs.json` (LeCaRDv2) |
| Table 4 significance; Section 5.5, p = 0.046 (ELAM) and p = 0.015 (LeCaRDv2) | `analysis/sig_test.py` (ELAM), `analysis/lc_three_runs.py` (LeCaRDv2) | `data/sig_test.json`, `data/lc_three_runs.json` |
| Section 5.5, gains of 13% (ELAM), 25% and 20% (LeCaRDv2); MRR_mls above the published GEAR values (0.248 and 0.252 against 0.237 and 0.216) | ratios of Table 4 values | `data/table1_main.json`, `data/lc_three_runs.json` |
| Section 5.2, MRR_mls 0.210 (GEAR) and 0.238 (DISCERN) with the checkpoint chosen on the ELAM development split | `scripts/read_results.py` (secondary dev-rule column: each run at its epoch with the best development R@20, test MRR_mls there, mean of three runs) | `results/ELAM/V2_base_s*_dev_results.json`, `results/ELAM/V2_jcmc_s*_dev_results.json` |
| Table 5 (conventional ranking metrics); Section 5.5, 0.437 → 0.529 | `scripts/read_results.py` (ELAM), `analysis/lc_three_runs.py` (LeCaRDv2) | `data/table_conventional.json` (ELAM), `data/lc_three_runs.json` (LeCaRDv2) |
| Table 6 (ablation on ELAM) | `scripts/read_results.py` | `data/table2_ablation.json` |
| Table 7 (ablation of the two-level score on LeCaRDv2) | `scripts/lc_controls.py` | `data/table3_lecard_controls.json` |
| Table 8 (charge prediction); Section 3.3, 97% to 100% | `analysis/charge_spread.py` | `data/charge_spread.json` |
| Fig. 2a; Sections 1 and 3.3, 73%, 69%, 49% and 59% | `analysis/order_probe.py`, `figures/gen_fig2_baseline.py` | `data/order_probe.json` |
| Fig. 2b (top-20 share by popularity) | `analysis/data_facts.py`, `figures/gen_fig2_baseline.py` | `data/data_facts.json` |
| Section 3.3, MRR 0.219 → 0.716 with the relevant cases moved to the top | `figures/oracle_same_candidates.py` | `data/oracle.json` |
| Fig. 4a–b; Section 5.7, 63%, 50%, 0.731 → 0.780 and 0.567 → 0.660 | `analysis/order_probe.py`, `figures/gen_fig4_order.py` | `data/order_probe.json` |
| Fig. 4c; Section 5.7, 39 queries (+0.165) and 59 queries (+0.051, −0.068) | `analysis/exposure_facts.py`, `figures/gen_fig4_order.py` | `data/exposure_facts.json`, `data/exposure_elam.json` |
| Section 5.7, Jaccard 0.70 → 0.51 | `analysis/list_sensitivity.py` | `data/list_sensitivity.json` |
| Example 1, Table 2, Figs 1, 3 and 5, Appendix | `analysis/example_lists.py`, `figures/build_fig1_svg.py`, `build_fig3_svg.py`, `build_fig5_svg.py` | `data/running_example_elam.json`, `data/example_lists.json` |

Values are stored with up to six decimals and printed rounded half-up to three decimals. `data/exposure_facts_raw.json` repeats the reading of `exposure_facts.json` with popularity counted before the test and development queries are removed from the training labels (`SANITIZED=0`).
Values in data/sig_test.json for LeCaRDv2 (p = 0.0835) are those of run 1 alone; analysis/lc_three_runs.py uses them to check that run 1 reproduces.
