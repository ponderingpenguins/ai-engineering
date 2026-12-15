# Refinement

Selected recipe: **off**.

| Recipe | Mean validation loss |
|---|---|
| off | 0.450 |
| nominal | 0.450 |
| tuned | 0.450 |

## Strengths evaluated

Zero numeric strength trials in this fold.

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
