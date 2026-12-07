# Refinement

Selected recipe: **tuned**.

| Recipe | Mean validation loss |
|---|---|
| off | 0.428 |
| nominal | 0.422 |
| tuned | 0.420 |

## Strengths evaluated

| Augmentation | Strength | Mean loss change vs current recipe |
|---|---|---|
| noise | 0.01 feature std | +0.0274 |
| noise | 0.025 feature std | +0.0177 |
| noise | 0.1 feature std | -0.0023 |
| noise | 0.2 feature std | +0.0090 |


![Validation loss](validation-loss.png)

## [Checkpoint](checkpoint.pt)

The selected recipe's mean inner validation loss was 0.420.

| Setting | Checkpoint value |
|---|---|
| training.lr | 0.005 |
| training.weight_decay | 0.001 |
| model.arch.dropout | 0.6 |
| model.arch.hidden | 192 |
| model.augment.noise | 0.1 |
| model.augment.range_shift_bins | 0.0 |
| model.augment.floor_jitter | 0.0 |
| model.augment.time_reverse | False |
| model.augment.doppler_reverse | False |
| training.epochs | 5 |
