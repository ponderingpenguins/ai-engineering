# Focused tuning for rnn

| Person | Recipe | Inner val loss off → selected | Micro F1 off → selected | Macro F1 off → selected | Weighted F1 off → selected |
|---|---|---|---|---|---|
| Ian | nominal | 0.502 → 0.472 | 0.971 → 0.894 | 0.778 → 0.617 | 0.970 → 0.919 |
| Dave | off | 0.450 → 0.450 | 0.914 → 0.914 | 0.689 → 0.689 | 0.920 → 0.920 |
| Frank | nominal | 0.423 → 0.409 | 0.757 → 0.750 | 0.683 → 0.621 | 0.749 → 0.716 |
| Bob | tuned | 0.428 → 0.420 | 0.573 → 0.608 | 0.573 → 0.608 | 0.571 → 0.608 |
| Pooled | Per-fold choices | 0.451 → 0.438 | 0.779 → 0.768 | 0.708 → 0.687 | 0.784 → 0.771 |

## Inner ablation outcomes

Loss changes are relative to augmentation off. Negative values favor the augmentation.

| Outer holdout | Augmentation | Nominal value | Mean loss change | Inner people improved | Pass |
|---|---|---|---|---|---|
| Ian | noise | 0.05 feature std | +0.008 | 1/3 | No |
| Ian | range_shift_bins | 13 bins | +0.004 | 1/3 | No |
| Ian | floor_jitter | 50 raw heatmap units | +0.022 | 0/3 | No |
| Ian | time_reverse | True toggle | -0.022 | 2/3 | Yes |
| Ian | doppler_reverse | True toggle | -0.031 | 2/3 | Yes |
| Dave | noise | 0.05 feature std | +0.048 | 0/3 | No |
| Dave | range_shift_bins | 13 bins | +0.027 | 2/3 | No |
| Dave | floor_jitter | 50 raw heatmap units | +0.058 | 0/3 | No |
| Dave | time_reverse | True toggle | +0.037 | 1/3 | No |
| Dave | doppler_reverse | True toggle | +0.058 | 1/3 | No |
| Frank | noise | 0.05 feature std | +0.003 | 2/3 | No |
| Frank | range_shift_bins | 13 bins | -0.002 | 2/3 | Yes |
| Frank | floor_jitter | 50 raw heatmap units | +0.006 | 1/3 | No |
| Frank | time_reverse | True toggle | +0.005 | 1/3 | No |
| Frank | doppler_reverse | True toggle | -0.005 | 2/3 | Yes |
| Bob | noise | 0.05 feature std | -0.006 | 2/3 | Yes |
| Bob | range_shift_bins | 13 bins | +0.016 | 1/3 | No |
| Bob | floor_jitter | 50 raw heatmap units | +0.034 | 2/3 | No |
| Bob | time_reverse | True toggle | +0.001 | 1/3 | No |
| Bob | doppler_reverse | True toggle | +0.009 | 1/3 | No |

## Stage reports

- Ian: [model-grid](fold-01/model-grid/report.md), [ablations](fold-01/ablations/report.md), [refinement](fold-01/refinement/report.md)
- Dave: [model-grid](fold-02/model-grid/report.md), [ablations](fold-02/ablations/report.md), [refinement](fold-02/refinement/report.md)
- Frank: [model-grid](fold-03/model-grid/report.md), [ablations](fold-03/ablations/report.md), [refinement](fold-03/refinement/report.md)
- Bob: [model-grid](fold-04/model-grid/report.md), [ablations](fold-04/ablations/report.md), [refinement](fold-04/refinement/report.md)

Each fold's `selection.json` records the paired ablation decisions and selected settings. The matching `fits.jsonl` records augmentation values, validation loss, per-class scores, and confusion matrices.

## Final training

The recipe in [tuned.yaml](tuned.yaml) won 1 of 4 outer folds by inner validation loss. Train it on all participants for 4 epochs.
