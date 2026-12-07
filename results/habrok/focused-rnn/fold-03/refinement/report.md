# Refinement

Selected recipe: **nominal**.

| Recipe | Mean validation loss |
|---|---|
| off | 0.423 |
| nominal | 0.409 |
| tuned | 0.409 |

## Strengths evaluated

| Augmentation | Strength | Mean loss change vs current recipe |
|---|---|---|
| range_shift_bins | 12 bins | +0.0033 |
| range_shift_bins | 14 bins | +0.0127 |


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
