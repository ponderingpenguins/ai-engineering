# Refinement

Selected recipe: **nominal**.

| Recipe | Mean validation loss |
|---|---|
| off | 0.502 |
| nominal | 0.472 |
| tuned | 0.472 |

## Strengths evaluated

Zero numeric strength trials in this fold.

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
