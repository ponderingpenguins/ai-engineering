# Ablations

Negative loss changes favor the augmentation over augmentation off.

| Augmentation | Nominal strength | Mean loss change | Dave | Frank | Ian | Pass |
|---|---|---|---|---|---|---|
| noise | 0.05 feature std | -0.0059 | -0.0367 | -0.0127 | +0.0315 | Yes |
| range_shift_bins | 13 bins | +0.0160 | -0.0449 | +0.0131 | +0.0797 | No |
| floor_jitter | 50 raw heatmap units | +0.0340 | -0.0156 | -0.0198 | +0.1373 | No |
| time_reverse | True toggle | +0.0005 | -0.0706 | +0.0169 | +0.0553 | No |
| doppler_reverse | True toggle | +0.0094 | -0.0397 | +0.0197 | +0.0482 | No |



![Validation loss](validation-loss.png)

## [Checkpoint](checkpoint.pt)

The selected recipe's mean inner validation loss was 0.422.

| Setting | Checkpoint value |
|---|---|
| training.lr | 0.005 |
| training.weight_decay | 0.001 |
| model.arch.dropout | 0.6 |
| model.arch.hidden | 192 |
| model.augment.noise | 0.05 |
| model.augment.range_shift_bins | 0.0 |
| model.augment.floor_jitter | 0.0 |
| model.augment.time_reverse | False |
| model.augment.doppler_reverse | False |
| training.epochs | 6 |
