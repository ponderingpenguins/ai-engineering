# Ablations

Negative loss changes favor the augmentation over augmentation off.

| Augmentation | Nominal strength | Mean loss change | Dave | Frank | Ian | Pass |
|---|---|---|---|---|---|---|
| point_drop | 0.3 probability | -0.0168 | -0.0433 | -0.0332 | +0.0261 | Yes |
| jitter | 0.05 feature std | +0.0028 | -0.0406 | +0.0118 | +0.0372 | No |
| shift_m | 0.3 m | +0.0341 | +0.0019 | +0.0073 | +0.0932 | No |
| height_m | 0.2 m | +0.0481 | +0.0562 | +0.0159 | +0.0722 | No |
| tilt_deg | 5 degrees | -0.0107 | -0.0393 | +0.0180 | -0.0106 | Yes |
| yaw_deg | 180 degrees | +0.0972 | +0.0640 | +0.0212 | +0.2066 | No |
| mirror | True toggle | -0.0009 | -0.0597 | +0.0128 | +0.0443 | No |
| ghost_points | 2 mean points per window | +0.0125 | -0.0258 | +0.0223 | +0.0410 | No |
| snr_jitter_db | 2 dB | -0.0079 | -0.0521 | +0.0009 | +0.0276 | No |
| doppler_reverse | True toggle | -0.0233 | -0.0963 | -0.0168 | +0.0431 | Yes |
| localization_range_std_m | 0.06 m | +0.0177 | -0.0357 | +0.0245 | +0.0642 | No |
| localization_angle_std_deg | 3 degrees | +0.0098 | -0.0271 | +0.0114 | +0.0451 | No |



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
