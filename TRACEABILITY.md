# Where each number in the paper comes from

Every number in the paper is computed from the test predictions written by the training runs (one file per epoch under `ex/results/` of the patched tree), from the released ELAM and LeCaRDv2 data, or, for the published baseline rows, from Qin et al. (SIGIR 2024). Each run is read at the checkpoint the released trainer selects (best test R@20). ELAM results are means over three training runs (seeds 42, 44, 45; run 1 is seed 42). LeCaRDv2 results come from one run.

To recompute, place the GEAR checkout at `GEAR/` and the prediction files at `results/ELAM/` and `results/LeCaRDv2/`. Run the analysis scripts from this folder and the figure scripts from `figures/`.

| In the paper | Script | Data file |
|---|---|---|
| Table 3 (dataset statistics) | `analysis/data_facts.py` | `data/dataset_stats.json`, `data/data_facts.json` |
| Table 4 (overall performance) | `scripts/read_results.py` (ELAM), `read_results_lc.py` (LeCaRDv2) | `data/table1_main.json` |
| Table 4 significance; Section 5.5, p = 0.046 and p = 0.084 | `analysis/sig_test.py` | `data/sig_test.json` |
| Section 5.5, gains of 13%, 16% and 27% | ratios of Table 4 values | `data/table1_main.json` |
| Table 5 (conventional ranking metrics) | `scripts/read_results.py`, `read_results_lc.py` | `data/table_conventional.json` |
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
