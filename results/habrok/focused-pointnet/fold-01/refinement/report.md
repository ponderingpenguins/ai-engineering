# Refinement

Selected recipe: **tuned**.

| Recipe | Mean validation loss |
|---|---|
| off | 0.342 |
| nominal | 0.344 |
| tuned | 0.315 |

## Strengths evaluated

| Augmentation | Strength | Mean loss change vs current recipe |
|---|---|---|
| shift_m | 0.275 m | -0.0167 |
| shift_m | 0.325 m | +0.0144 |
| yaw_deg | 160 degrees | -0.0016 |
| yaw_deg | 170 degrees | +0.0021 |
| localization_angle_std_deg | 2.5 degrees | +0.0016 |
| localization_angle_std_deg | 3.5 degrees | -0.0002 |
| tilt_deg | 4 degrees | -0.0099 |
| tilt_deg | 6 degrees | -0.0048 |


![Validation loss](validation-loss.png)

## [Checkpoint](checkpoint.pt)

The selected recipe's mean inner validation loss was 0.315.

| Setting | Checkpoint value |
|---|---|
| training.lr | 0.005 |
| training.weight_decay | 0.003 |
| model.arch.dropout | 0.6 |
| model.arch.width | 128 |
| model.augment.point_drop | 0.0 |
| model.augment.jitter | 0.0 |
| model.augment.shift_m | 0.275 |
| model.augment.height_m | 0.0 |
| model.augment.yaw_deg | 160 |
| model.augment.tilt_deg | 4 |
| model.augment.mirror | False |
| model.augment.ghost_points | 0.0 |
| model.augment.snr_jitter_db | 0.0 |
| model.augment.doppler_reverse | False |
| model.augment.localization_range_std_m | 0.0 |
| model.augment.localization_angle_std_deg | 3.5 |
| training.epochs | 15 |
