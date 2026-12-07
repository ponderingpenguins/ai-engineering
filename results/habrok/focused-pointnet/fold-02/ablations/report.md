# Ablations

Negative loss changes favor the augmentation over augmentation off.

| Augmentation | Nominal strength | Mean loss change | Bob | Frank | Ian | Pass |
|---|---|---|---|---|---|---|
| point_drop | 0.3 probability | -0.0172 | -0.0565 | -0.0035 | +0.0083 | Yes |
| jitter | 0.05 feature std | +0.0300 | +0.0215 | +0.0023 | +0.0662 | No |
| shift_m | 0.3 m | -0.0004 | -0.0075 | -0.0191 | +0.0255 | Yes |
| height_m | 0.2 m | +0.1488 | +0.2246 | +0.1151 | +0.1067 | No |
| tilt_deg | 5 degrees | +0.0118 | -0.0021 | +0.0210 | +0.0166 | No |
| yaw_deg | 180 degrees | -0.0049 | -0.0603 | -0.0086 | +0.0542 | Yes |
| mirror | True toggle | +0.0226 | +0.0094 | +0.0329 | +0.0254 | No |
| ghost_points | 2 mean points per window | +0.0192 | -0.0098 | +0.0111 | +0.0564 | No |
| snr_jitter_db | 2 dB | +0.0064 | -0.0556 | +0.0293 | +0.0454 | No |
| doppler_reverse | True toggle | +0.0327 | +0.0266 | +0.0326 | +0.0391 | No |
| localization_range_std_m | 0.06 m | +0.0497 | +0.0817 | +0.0328 | +0.0346 | No |
| localization_angle_std_deg | 3 degrees | -0.0064 | -0.0208 | +0.0318 | -0.0302 | Yes |



![Validation loss](validation-loss.png)

## [Checkpoint](checkpoint.pt)

The selected recipe's mean inner validation loss was 0.370.

| Setting | Checkpoint value |
|---|---|
| training.lr | 0.005 |
| training.weight_decay | 0.001 |
| model.arch.dropout | 0.35 |
| model.arch.width | 256 |
| model.augment.point_drop | 0.3 |
| model.augment.jitter | 0.0 |
| model.augment.shift_m | 0.3 |
| model.augment.height_m | 0.0 |
| model.augment.yaw_deg | 180 |
| model.augment.tilt_deg | 0.0 |
| model.augment.mirror | False |
| model.augment.ghost_points | 0.0 |
| model.augment.snr_jitter_db | 0.0 |
| model.augment.doppler_reverse | False |
| model.augment.localization_range_std_m | 0.0 |
| model.augment.localization_angle_std_deg | 3 |
| training.epochs | 7 |
