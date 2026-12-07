# Refinement

Selected recipe: **nominal**.

| Recipe | Mean validation loss |
|---|---|
| off | 0.364 |
| nominal | 0.325 |
| tuned | 0.325 |

## Strengths evaluated

| Augmentation | Strength | Mean loss change vs current recipe |
|---|---|---|
| point_drop | 0.1 probability | +0.0350 |
| point_drop | 0.2 probability | +0.0329 |
| point_drop | 0.4 probability | +0.0236 |
| tilt_deg | 4 degrees | +0.0358 |
| tilt_deg | 6 degrees | +0.0353 |


![Validation loss](validation-loss.png)

## [Checkpoint](checkpoint.pt)

The selected recipe's mean inner validation loss was 0.325.

| Setting | Checkpoint value |
|---|---|
| training.lr | 0.005 |
| training.weight_decay | 0.0003 |
| model.arch.dropout | 0.6 |
| model.arch.width | 192 |
| model.augment.point_drop | 0.3 |
| model.augment.jitter | 0.0 |
| model.augment.shift_m | 0.0 |
| model.augment.height_m | 0.0 |
| model.augment.yaw_deg | 0.0 |
| model.augment.tilt_deg | 5 |
| model.augment.mirror | False |
| model.augment.ghost_points | 0.0 |
| model.augment.snr_jitter_db | 0.0 |
| model.augment.doppler_reverse | True |
| model.augment.localization_range_std_m | 0.0 |
| model.augment.localization_angle_std_deg | 0.0 |
| training.epochs | 9 |
