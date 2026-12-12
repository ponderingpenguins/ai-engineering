# Refinement

Selected recipe: **off**.

| Recipe | Mean validation loss |
|---|---|
| off | 0.315 |
| nominal | 0.315 |
| tuned | 0.315 |

## Strengths evaluated

| Augmentation | Strength | Mean loss change vs current recipe |
|---|---|---|
| tilt_deg | 4 degrees | +0.0302 |
| tilt_deg | 6 degrees | +0.0333 |
| shift_m | 0.275 m | +0.0223 |
| shift_m | 0.325 m | +0.0180 |


![Validation loss](validation-loss.png)

## [Checkpoint](checkpoint.pt)

The selected recipe's mean inner validation loss was 0.315.

| Setting | Checkpoint value |
|---|---|
| training.lr | 0.005 |
| training.weight_decay | 0.001 |
| model.arch.dropout | 0.6 |
| model.arch.width | 256 |
| model.augment.point_drop | 0.0 |
| model.augment.jitter | 0.0 |
| model.augment.shift_m | 0.0 |
| model.augment.height_m | 0.0 |
| model.augment.yaw_deg | 0.0 |
| model.augment.tilt_deg | 0.0 |
| model.augment.mirror | False |
| model.augment.ghost_points | 0.0 |
| model.augment.snr_jitter_db | 0.0 |
| model.augment.doppler_reverse | False |
| model.augment.localization_range_std_m | 0.0 |
| model.augment.localization_angle_std_deg | 0.0 |
| training.epochs | 4 |
