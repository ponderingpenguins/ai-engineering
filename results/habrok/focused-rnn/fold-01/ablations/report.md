# Ablations

Negative loss changes favor the augmentation over augmentation off.

| Augmentation | Nominal strength | Mean loss change | Bob | Dave | Frank | Pass |
|---|---|---|---|---|---|---|
| noise | 0.05 feature std | +0.0082 | -0.0007 | +0.0122 | +0.0130 | No |
| range_shift_bins | 13 bins | +0.0036 | -0.0498 | +0.0484 | +0.0121 | No |
| floor_jitter | 50 raw heatmap units | +0.0223 | +0.0303 | +0.0334 | +0.0031 | No |
| time_reverse | True toggle | -0.0223 | -0.0727 | +0.0120 | -0.0061 | Yes |
| doppler_reverse | True toggle | -0.0309 | -0.1430 | +0.0521 | -0.0019 | Yes |


- time_reverse: doppler_reverse had lower or equal single-augmentation loss.

![Validation loss](validation-loss.png)

## [Checkpoint](checkpoint.pt)

The selected recipe's mean inner validation loss was 0.472.

| Setting | Checkpoint value |
|---|---|
| training.lr | 0.003 |
| training.weight_decay | 0.0001 |
| model.arch.dropout | 0.5 |
| model.arch.hidden | 192 |
| model.augment.noise | 0.0 |
| model.augment.range_shift_bins | 0.0 |
| model.augment.floor_jitter | 0.0 |
| model.augment.time_reverse | False |
| model.augment.doppler_reverse | True |
| training.epochs | 5 |
