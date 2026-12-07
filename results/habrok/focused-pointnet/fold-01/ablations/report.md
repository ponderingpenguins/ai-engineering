# Ablations

Negative loss changes favor the augmentation over augmentation off.

| Augmentation | Nominal strength | Mean loss change | Bob | Dave | Frank | Pass |
|---|---|---|---|---|---|---|
| point_drop | 0.3 probability | +0.0374 | +0.1436 | +0.0009 | -0.0323 | No |
| jitter | 0.05 feature std | +0.0269 | +0.0732 | +0.0192 | -0.0119 | No |
| shift_m | 0.3 m | -0.0268 | -0.0167 | -0.0248 | -0.0390 | Yes |
| height_m | 0.2 m | +0.1882 | +0.2385 | +0.1732 | +0.1530 | No |
| tilt_deg | 5 degrees | -0.0050 | +0.0003 | -0.0018 | -0.0135 | Yes |
| yaw_deg | 180 degrees | -0.0120 | -0.0346 | +0.0015 | -0.0027 | Yes |
| mirror | True toggle | -0.0019 | -0.0062 | +0.0006 | -0.0000 | Yes |
| ghost_points | 2 mean points per window | +0.0099 | +0.0242 | +0.0398 | -0.0342 | No |
| snr_jitter_db | 2 dB | +0.0023 | -0.0266 | +0.0287 | +0.0047 | No |
| doppler_reverse | True toggle | +0.0326 | +0.0864 | +0.0065 | +0.0050 | No |
| localization_range_std_m | 0.06 m | +0.0658 | +0.1061 | +0.0702 | +0.0212 | No |
| localization_angle_std_deg | 3 degrees | -0.0076 | +0.0147 | -0.0175 | -0.0200 | Yes |


- mirror: yaw_deg had lower or equal single-augmentation loss.

![Validation loss](validation-loss.png)

## [Checkpoint](checkpoint.pt)

The selected recipe's mean inner validation loss was 0.344.

| Setting | Checkpoint value |
|---|---|
| training.lr | 0.005 |
| training.weight_decay | 0.003 |
| model.arch.dropout | 0.6 |
| model.arch.width | 128 |
| model.augment.point_drop | 0.0 |
| model.augment.jitter | 0.0 |
| model.augment.shift_m | 0.3 |
| model.augment.height_m | 0.0 |
| model.augment.yaw_deg | 180 |
| model.augment.tilt_deg | 5 |
| model.augment.mirror | False |
| model.augment.ghost_points | 0.0 |
| model.augment.snr_jitter_db | 0.0 |
| model.augment.doppler_reverse | False |
| model.augment.localization_range_std_m | 0.0 |
| model.augment.localization_angle_std_deg | 3 |
| training.epochs | 14 |
