# Ablations

Negative loss changes favor the augmentation over augmentation off.

| Augmentation | Nominal strength | Mean loss change | Bob | Frank | Ian | Pass |
|---|---|---|---|---|---|---|
| noise | 0.05 feature std | +0.0481 | +0.0757 | +0.0091 | +0.0594 | No |
| range_shift_bins | 13 bins | +0.0275 | -0.0002 | +0.0860 | -0.0034 | No |
| floor_jitter | 50 raw heatmap units | +0.0581 | +0.0462 | +0.0182 | +0.1098 | No |
| time_reverse | True toggle | +0.0368 | -0.0020 | +0.0816 | +0.0309 | No |
| doppler_reverse | True toggle | +0.0578 | -0.0235 | +0.1827 | +0.0142 | No |



![Validation loss](validation-loss.png)

## [Checkpoint](checkpoint.pt)

The selected recipe's mean inner validation loss was 0.450.

| Setting | Checkpoint value |
|---|---|
| training.lr | 0.005 |
| training.weight_decay | 0.003 |
| model.arch.dropout | 0.2 |
| model.arch.hidden | 192 |
| model.augment.noise | 0.0 |
| model.augment.range_shift_bins | 0.0 |
| model.augment.floor_jitter | 0.0 |
| model.augment.time_reverse | False |
| model.augment.doppler_reverse | False |
| training.epochs | 11 |
