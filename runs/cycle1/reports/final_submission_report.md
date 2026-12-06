# Final Submission Report (E016_bayes_global_2023fit)

- Generated: 2026-12-06 15:06:25
- Submission: `C:\WIndAi\submissions\final_submission.csv`
- Ensemble: y = clip(0.80 lgb_e014 + 0.15 xgb_e015 + 0.05 c2a_e011 + 0.50 (bayes_lgb - lgb), 0, C)
- Seeds: [42, 2024, 2026] | smoke: False | elapsed: 102.9 s
- XGB devices / margin: ['cuda'] / ['margin_included']
- Bayes alpha_g (inner): {'kpx_group_1': 1.0, 'kpx_group_2': 1.0, 'kpx_group_3': 1.0}
- Non-finite fallbacks: {'v_hat_train': 0, 'v_hat_test': 0, 'sigma_test': 0, 'base_train': 0, 'base_test': 0}

## Integrity checks

- 1_rows_columns: PASS (8760 rows, ['forecast_id', 'forecast_kst_dtm', 'kpx_group_1', 'kpx_group_2', 'kpx_group_3'])
- 2_keys_match_sample: PASS (100% identical strings, same order)
- 3_no_nan_inf: PASS (NaN=0, Inf=0)
- 4_range: PASS (all within [0, C_g])
- 5_cf_range: PASS (all mean CF in (0.15, 0.55))
- 6_report: PASS (C:\WIndAi\artifacts\final_submission_report.md)

## Mean capacity factor

| group | final_cf | train_2022_2024_actual_cf | baseline_submit_cf | in_range |
|---|---|---|---|---|
| kpx_group_1 | 0.4174 | 0.3066 | 0.3411 | PASS |
| kpx_group_2 | 0.4451 | 0.3276 | 0.3647 | PASS |
| kpx_group_3 | 0.3896 | 0.2649 | 0.3020 | PASS |

## Component mean CF (test 2025)

| group | lgb_e014 | xgb_e015 | c2a_e011 | bayes_lgb_e014 | y_ens | pred_kwh |
|---|---|---|---|---|---|---|
| kpx_group_1 | 0.3997 | 0.4023 | 0.3995 | 0.4344 | 0.4001 | 0.4174 |
| kpx_group_2 | 0.4228 | 0.4251 | 0.4210 | 0.4669 | 0.4230 | 0.4451 |
| kpx_group_3 | 0.3650 | 0.3679 | 0.3674 | 0.4130 | 0.3656 | 0.3896 |

## Monthly mean generation [kWh] (label month)

| label_month | kpx_group_1 | kpx_group_2 | kpx_group_3 | kpx_group_1_baseline | kpx_group_1_ratio | kpx_group_2_baseline | kpx_group_2_ratio | kpx_group_3_baseline | kpx_group_3_ratio |
|---|---|---|---|---|---|---|---|---|---|
| 2025-01 | 11937.2 | 12585.4 | 10594.3 | 9964.8 | 1.2 | 10455.3 | 1.2 | 8668.9 | 1.2 |
| 2025-02 | 13554.1 | 14410.9 | 12020.8 | 11852.4 | 1.1 | 12302.8 | 1.2 | 10281.7 | 1.2 |
| 2025-03 | 9134.6 | 9763.0 | 8402.2 | 7439.2 | 1.2 | 7983.3 | 1.2 | 6444.1 | 1.3 |
| 2025-04 | 9543.8 | 10221.6 | 8898.7 | 8101.1 | 1.2 | 8688.8 | 1.2 | 7107.8 | 1.3 |
| 2025-05 | 8357.4 | 8813.5 | 7809.6 | 6587.4 | 1.3 | 6986.2 | 1.3 | 5741.5 | 1.4 |
| 2025-06 | 7516.9 | 8132.3 | 6928.5 | 6476.8 | 1.2 | 7017.9 | 1.2 | 5682.8 | 1.2 |
| 2025-07 | 6995.9 | 7585.3 | 6374.0 | 5118.0 | 1.4 | 5762.8 | 1.3 | 4563.9 | 1.4 |
| 2025-08 | 7358.1 | 7768.3 | 6841.5 | 5388.8 | 1.4 | 5909.6 | 1.3 | 4904.2 | 1.4 |
| 2025-09 | 5530.4 | 5994.4 | 5067.5 | 3863.5 | 1.4 | 4331.2 | 1.4 | 3266.8 | 1.6 |
| 2025-10 | 4755.0 | 5209.1 | 4085.9 | 3332.5 | 1.4 | 3560.3 | 1.5 | 2367.2 | 1.7 |
| 2025-11 | 10756.9 | 11368.5 | 9706.6 | 9552.3 | 1.1 | 9846.3 | 1.2 | 7910.7 | 1.2 |
| 2025-12 | 13113.5 | 13887.6 | 11741.7 | 11123.4 | 1.2 | 12058.4 | 1.2 | 9492.8 | 1.2 |

## Distribution (fraction of capacity)

| series | p05/C | p25/C | p50/C | p75/C | p95/C | mean/C | share>=0.1C | share==0 |
|---|---|---|---|---|---|---|---|---|
| kpx_group_1 final | 0.1422 | 0.1705 | 0.3290 | 0.6671 | 0.8881 | 0.4174 | 1.0000 | 0.0000 |
| kpx_group_1 baseline | 0.0211 | 0.0860 | 0.3092 | 0.5783 | 0.7584 | 0.3411 | 0.7266 | 0.0000 |
| kpx_group_2 final | 0.1435 | 0.1715 | 0.3403 | 0.7339 | 0.8788 | 0.4451 | 1.0000 | 0.0000 |
| kpx_group_2 baseline | 0.0228 | 0.0881 | 0.3358 | 0.6201 | 0.7983 | 0.3647 | 0.7291 | 0.0000 |
| kpx_group_3 final | 0.1361 | 0.1554 | 0.2591 | 0.6479 | 0.8907 | 0.3896 | 1.0000 | 0.0000 |
| kpx_group_3 baseline | 0.0146 | 0.0536 | 0.2552 | 0.5289 | 0.7094 | 0.3020 | 0.6600 | 0.0000 |

- Pearson corr(final, baseline_submit): {'kpx_group_1': 0.9586, 'kpx_group_2': 0.9676, 'kpx_group_3': 0.9412}
