# Refinement

Selected recipe: **tuned**.

| Recipe | Mean validation loss |
|---|---|
| off | 0.371 |
| nominal | 0.370 |
| tuned | 0.359 |

## Strengths evaluated

| Augmentation | Strength | Mean loss change vs current recipe |
|---|---|---|
| point_drop | 0.1 probability | +0.0033 |
| point_drop | 0.2 probability | -0.0043 |
| point_drop | 0.4 probability | -0.0072 |
| localization_angle_std_deg | 2.5 degrees | +0.0217 |
| localization_angle_std_deg | 3.5 degrees | +0.0042 |
| yaw_deg | 160 degrees | +0.0036 |
| yaw_deg | 170 degrees | -0.0037 |
| shift_m | 0.275 m | +0.0008 |
| shift_m | 0.325 m | +0.0169 |


![Validation loss](validation-loss.png)

## [Checkpoint](checkpoint.pt)

The selected recipe's mean inner validation loss was 0.359.

| Setting | Checkpoint value |
|---|---|
| training.lr | 0.005 |
| training.weight_decay | 0.001 |
| model.arch.dropout | 0.35 |
| model.arch.width | 256 |
| model.augment.point_drop | 0.4 |
| model.augment.jitter | 0.0 |
| model.augment.shift_m | 0.3 |
| model.augment.height_m | 0.0 |
| model.augment.yaw_deg | 170 |
| model.augment.tilt_deg | 0.0 |
| model.augment.mirror | False |
| model.augment.ghost_points | 0.0 |
| model.augment.snr_jitter_db | 0.0 |
| model.augment.doppler_reverse | False |
| model.augment.localization_range_std_m | 0.0 |
| model.augment.localization_angle_std_deg | 3 |
| training.epochs | 10 |
