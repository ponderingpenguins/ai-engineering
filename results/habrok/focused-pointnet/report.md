# Focused tuning for pointnet

| Person | Recipe | Inner val loss off → selected | Micro F1 off → selected | Macro F1 off → selected | Weighted F1 off → selected |
|---|---|---|---|---|---|
| Ian | tuned | 0.342 → 0.315 | 0.630 → 0.649 | 0.463 → 0.474 | 0.741 → 0.756 |
| Dave | tuned | 0.371 → 0.359 | 0.982 → 0.982 | 0.924 → 0.918 | 0.982 → 0.981 |
| Frank | off | 0.315 → 0.315 | 0.720 → 0.720 | 0.698 → 0.698 | 0.733 → 0.733 |
| Bob | nominal | 0.364 → 0.325 | 0.674 → 0.584 | 0.663 → 0.544 | 0.656 → 0.529 |
| Pooled | Per-fold choices | 0.348 → 0.328 | 0.719 → 0.696 | 0.693 → 0.673 | 0.740 → 0.718 |

## Inner ablation outcomes

Loss changes are relative to augmentation off. Negative values favor the augmentation.

| Outer holdout | Augmentation | Nominal value | Mean loss change | Inner people improved | Pass |
|---|---|---|---|---|---|
| Ian | point_drop | 0.3 probability | +0.037 | 1/3 | No |
| Ian | jitter | 0.05 feature std | +0.027 | 1/3 | No |
| Ian | shift_m | 0.3 m | -0.027 | 3/3 | Yes |
| Ian | height_m | 0.2 m | +0.188 | 0/3 | No |
| Ian | tilt_deg | 5 degrees | -0.005 | 2/3 | Yes |
| Ian | yaw_deg | 180 degrees | -0.012 | 2/3 | Yes |
| Ian | mirror | True toggle | -0.002 | 2/3 | Yes |
| Ian | ghost_points | 2 mean points per window | +0.010 | 1/3 | No |
| Ian | snr_jitter_db | 2 dB | +0.002 | 1/3 | No |
| Ian | doppler_reverse | True toggle | +0.033 | 0/3 | No |
| Ian | localization_range_std_m | 0.06 m | +0.066 | 0/3 | No |
| Ian | localization_angle_std_deg | 3 degrees | -0.008 | 2/3 | Yes |
| Dave | point_drop | 0.3 probability | -0.017 | 2/3 | Yes |
| Dave | jitter | 0.05 feature std | +0.030 | 0/3 | No |
| Dave | shift_m | 0.3 m | -0.000 | 2/3 | Yes |
| Dave | height_m | 0.2 m | +0.149 | 0/3 | No |
| Dave | tilt_deg | 5 degrees | +0.012 | 1/3 | No |
| Dave | yaw_deg | 180 degrees | -0.005 | 2/3 | Yes |
| Dave | mirror | True toggle | +0.023 | 0/3 | No |
| Dave | ghost_points | 2 mean points per window | +0.019 | 1/3 | No |
| Dave | snr_jitter_db | 2 dB | +0.006 | 1/3 | No |
| Dave | doppler_reverse | True toggle | +0.033 | 0/3 | No |
| Dave | localization_range_std_m | 0.06 m | +0.050 | 0/3 | No |
| Dave | localization_angle_std_deg | 3 degrees | -0.006 | 2/3 | Yes |
| Frank | point_drop | 0.3 probability | +0.005 | 1/3 | No |
| Frank | jitter | 0.05 feature std | +0.001 | 2/3 | No |
| Frank | shift_m | 0.3 m | -0.016 | 2/3 | Yes |
| Frank | height_m | 0.2 m | +0.023 | 0/3 | No |
| Frank | tilt_deg | 5 degrees | -0.023 | 3/3 | Yes |
| Frank | yaw_deg | 180 degrees | +0.014 | 1/3 | No |
| Frank | mirror | True toggle | +0.001 | 2/3 | No |
| Frank | ghost_points | 2 mean points per window | +0.026 | 0/3 | No |
| Frank | snr_jitter_db | 2 dB | +0.018 | 2/3 | No |
| Frank | doppler_reverse | True toggle | -0.003 | 2/3 | Yes |
| Frank | localization_range_std_m | 0.06 m | +0.019 | 1/3 | No |
| Frank | localization_angle_std_deg | 3 degrees | +0.006 | 2/3 | No |
| Bob | point_drop | 0.3 probability | -0.017 | 2/3 | Yes |
| Bob | jitter | 0.05 feature std | +0.003 | 1/3 | No |
| Bob | shift_m | 0.3 m | +0.034 | 0/3 | No |
| Bob | height_m | 0.2 m | +0.048 | 0/3 | No |
| Bob | tilt_deg | 5 degrees | -0.011 | 2/3 | Yes |
| Bob | yaw_deg | 180 degrees | +0.097 | 0/3 | No |
| Bob | mirror | True toggle | -0.001 | 1/3 | No |
| Bob | ghost_points | 2 mean points per window | +0.013 | 1/3 | No |
| Bob | snr_jitter_db | 2 dB | -0.008 | 1/3 | No |
| Bob | doppler_reverse | True toggle | -0.023 | 2/3 | Yes |
| Bob | localization_range_std_m | 0.06 m | +0.018 | 1/3 | No |
| Bob | localization_angle_std_deg | 3 degrees | +0.010 | 1/3 | No |

## Stage reports

- Ian: [model-grid](fold-01/model-grid/report.md), [ablations](fold-01/ablations/report.md), [refinement](fold-01/refinement/report.md)
- Dave: [model-grid](fold-02/model-grid/report.md), [ablations](fold-02/ablations/report.md), [refinement](fold-02/refinement/report.md)
- Frank: [model-grid](fold-03/model-grid/report.md), [ablations](fold-03/ablations/report.md), [refinement](fold-03/refinement/report.md)
- Bob: [model-grid](fold-04/model-grid/report.md), [ablations](fold-04/ablations/report.md), [refinement](fold-04/refinement/report.md)

Each fold's `selection.json` records the paired ablation decisions and selected settings. The matching `fits.jsonl` records augmentation values, validation loss, per-class scores, and confusion matrices.

## Final training

The recipe in [tuned.yaml](tuned.yaml) won 1 of 4 outer folds by inner validation loss. Train it on all participants for 4 epochs.
