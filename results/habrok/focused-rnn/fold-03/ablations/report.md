# Ablations

Negative loss changes favor the augmentation over augmentation off.

| Augmentation | Nominal strength | Mean loss change | Bob | Dave | Ian | Pass |
|---|---|---|---|---|---|---|
| noise | 0.05 feature std | +0.0034 | +0.0117 | -0.0000 | -0.0013 | No |
| range_shift_bins | 13 bins | -0.0023 | +0.0170 | -0.0122 | -0.0116 | Yes |
| floor_jitter | 50 raw heatmap units | +0.0057 | -0.0280 | +0.0356 | +0.0095 | No |
| time_reverse | True toggle | +0.0046 | +0.0159 | +0.0029 | -0.0050 | No |
| doppler_reverse | True toggle | -0.0052 | +0.0192 | -0.0041 | -0.0307 | Yes |



![Validation loss](validation-loss.png)

## [Checkpoint](checkpoint.pt)

The selected recipe's mean inner validation loss was 0.409.

| Setting | Checkpoint value |
|---|---|
| training.lr | 0.005 |
| training.weight_decay | 0.0001 |
| model.arch.dropout | 0.6 |
| model.arch.hidden | 192 |
| model.augment.noise | 0.0 |
| model.augment.range_shift_bins | 13 |
| model.augment.floor_jitter | 0.0 |
| model.augment.time_reverse | False |
| model.augment.doppler_reverse | True |
| training.epochs | 4 |
