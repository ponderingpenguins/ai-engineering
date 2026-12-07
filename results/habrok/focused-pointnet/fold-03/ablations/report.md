# Ablations

Negative loss changes favor the augmentation over augmentation off.

| Augmentation | Nominal strength | Mean loss change | Bob | Dave | Ian | Pass |
|---|---|---|---|---|---|---|
| point_drop | 0.3 probability | +0.0047 | +0.0242 | -0.0147 | +0.0047 | No |
| jitter | 0.05 feature std | +0.0010 | +0.0052 | -0.0010 | -0.0013 | No |
| shift_m | 0.3 m | -0.0159 | +0.0154 | -0.0512 | -0.0118 | Yes |
| height_m | 0.2 m | +0.0232 | +0.0167 | +0.0228 | +0.0301 | No |
| tilt_deg | 5 degrees | -0.0228 | -0.0217 | -0.0359 | -0.0108 | Yes |
| yaw_deg | 180 degrees | +0.0142 | +0.0012 | -0.0097 | +0.0512 | No |
| mirror | True toggle | +0.0008 | +0.0380 | -0.0143 | -0.0212 | No |
| ghost_points | 2 mean points per window | +0.0259 | +0.0296 | +0.0107 | +0.0375 | No |
| snr_jitter_db | 2 dB | +0.0181 | +0.0852 | -0.0215 | -0.0093 | No |
| doppler_reverse | True toggle | -0.0027 | +0.0088 | -0.0005 | -0.0166 | Yes |
| localization_range_std_m | 0.06 m | +0.0190 | +0.0553 | -0.0168 | +0.0186 | No |
| localization_angle_std_deg | 3 degrees | +0.0063 | +0.0572 | -0.0192 | -0.0189 | No |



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
| model.augment.shift_m | 0.3 |
| model.augment.height_m | 0.0 |
| model.augment.yaw_deg | 0.0 |
| model.augment.tilt_deg | 5 |
| model.augment.mirror | False |
| model.augment.ghost_points | 0.0 |
| model.augment.snr_jitter_db | 0.0 |
| model.augment.doppler_reverse | True |
| model.augment.localization_range_std_m | 0.0 |
| model.augment.localization_angle_std_deg | 0.0 |
| training.epochs | 6 |
