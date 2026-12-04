# Why we tune these hyperparameters

The focused study compares PointNet with CNN–GRU and measures whether training-time augmentation helps each model generalise to a new person. With four participants, one person can have a large effect on the score. The study exhaustively covers a short list of model settings, then tests augmentations individually before adjusting their strengths. The settings below come from the [focused preset](../config/search/focused.yaml).

## Model settings we tune

The grid evaluates all **1,024 combinations per model in each outer fold**. Turning input augmentation off gives each model a baseline for measuring the effect of the augmentations later.

| Hyperparameter | Values | Reason |
|---|---|---|
| Learning rate (`training.lr`) | `0.0001, 0.0002, 0.0003, 0.0005, 0.001, 0.002, 0.003, 0.005` | Controls the size of Adam's updates. Tuning it at a fixed batch size helps balance convergence speed and stability. |
| Weight decay (`training.weight_decay`) | `0, 0.000001, 0.00001, 0.0001, 0.0003, 0.001, 0.003, 0.01` | Penalises large weights. Tuning it tests how much weight regularisation helps the model generalise to another person. |
| Classifier dropout (`model.arch.dropout`, both models) | `0.20, 0.35, 0.50, 0.60` | Controls overfitting in the classification head and gives both models a common dropout setting to tune. |
| PointNet width (`model.arch.width`) | `64, 128, 192, 256` | Changes how much information the point encoder can represent before pooling. Tuning it tests whether extra capacity helps on unseen people. |
| CNN–GRU hidden size (`model.arch.hidden`) | `64, 128, 192, 256` | Changes how much temporal information the GRU can retain while keeping the per-frame representation fixed. |

## Settings we keep fixed

| Hyperparameter | Setting | Reason |
|---|---|---|
| Batch size (`training.batch_size`) | `32` | Batch size changes gradient noise and the number of updates per epoch. Fixing it keeps the learning-rate comparison and epoch-based early stopping on a common schedule within each split. |
| Class weighting (`training.class_weights`) | `true` | Inverse-frequency weights give minority-class windows more influence in training. Keeping this default gives both models the same approach to class imbalance. |
| Oversampling (`training.oversample_ratio`) | Off (`null`) | Also raises the influence of the minority class, by repeating training windows. Class weighting already addresses that objective, and leaving oversampling off preserves the number of windows per training epoch. |
| PointNet feature dropout (`model.arch.point_dropout`) | `0.20` | Preserves regularisation before pooling while the grid varies head dropout. Input point removal (`point_drop`) is tested separately as an augmentation. |
| CNN–GRU feature dropout (`model.arch.feature_dropout`) | `0.30` | Keeps the default dropout on frame features and limits the grid to one dropout axis for this model. |
| CNN embedding size (`model.arch.feat_dim`) | `64` | Preserves the default frame representation while we measure the effect of GRU hidden size. |
| Optimiser | Adam | Uses the existing optimiser in every fit so the learning-rate and weight-decay settings have a common interpretation. |
| Training budget (`training.epochs`, `training.patience`, `training.evals_per_epoch`) | At most `30` epochs, patience `5`, one validation evaluation per epoch | Gives candidates the same stopping rule and lets validation loss end unproductive fits. Held-out refits use the median best epoch count from the corresponding inner fits. |

Data selection and windowing also stay fixed. The study uses Config 4, reviewed binary labels, `any_lying`, 16-frame windows with stride 8, and a 128-point cap for PointNet. This keeps the prediction task and time span consistent across runs. Label collapsing permits yaw and mirroring, and the order-independent window label permits reversal. See the [data configuration](../config/data.yaml) and [modeling notes](modeling.md).

## How we decide whether to tune an augmentation

Each outer fold holds out one person for testing. The other three rotate through inner validation. The grid screens at seed 0 and compares the top four settings over seeds 0, 1, and 2. Selection uses mean class-balanced validation loss with class weights pooled over the outer training people.

Each augmentation is then tested at its nominal value against the augmentation-off winner on the same three seeds and three validation people. It passes if mean loss decreases across the nine pairs and seed-averaged loss decreases for at least two of the three people. Pairing controls for participant and seed, and the two-person rule makes it harder for a large gain on one person to carry the result.

For supported numeric transforms, vary one strength at a time within the combined recipe. Geometric and sensor-related values stay close to their physical or empirical anchors. Augmentations without a well-established strength for these inputs get wider grids relative to their nominal values. Switches are evaluated on or off. The nominal values describe plausible perturbations, and the ablations test whether they help on this dataset.

## PointNet augmentations

| Augmentation | Nominal | Strengths if retained | Reason |
|---|---|---|---|
| Point removal (`point_drop`) | `0.30` | `0.10, 0.20, 0.30, 0.40` | Simulates missing detections. The default removal rate anchors a wider, empirical grid because point availability varies across windows. |
| Point jitter (`jitter`) | `0.05` feature standard deviations | `0.01, 0.025, 0.05, 0.075, 0.10` | Perturbs position, Doppler, and SNR relative to training feature scales. The default is an empirical regularisation setting, so a wider grid is appropriate. |
| Floor-plane shift (`shift_m`) | `0.30 m` | `0.275, 0.30, 0.325 m` | Represents plausible differences in where a person lies on the floor. |
| Sensor-axis shift (`height_m`) | `0.20 m` | `0.175, 0.20, 0.225 m` | Represents a change in distance along the sensor's forward axis, such as a different mounting height. The grid stays close to the assumed mounting variation. |
| Tilt (`tilt_deg`) | `5°` | `4°, 5°, 6°` | Represents a small mounting-angle error. The narrow grid keeps the perturbation in that regime. |
| Yaw (`yaw_deg`) | `180°` | `160°, 170°, 180°` | Broad rotations reflect that a person can lie in any direction under the overhead sensor. |
| Mirror (`mirror`) | On | On or off | Tests whether reflecting the floor coordinates helps for the collapsed binary label. The transform already defines its application probability. |
| Ghost points (`ghost_points`) | `2` expected points per window | `0.5, 1, 2, 3` | Simulates sparse false detections. The expected count is an empirical setting, so the grid spans several low clutter levels to test sensitivity. |
| SNR jitter (`snr_jitter_db`) | `2 dB` | `0.5, 1, 2, 3 dB` | Simulates a window-wide change in signal strength. dB gives the measurement unit, and the useful training perturbation still needs to be established empirically. |
| Doppler reversal (`doppler_reverse`) | On | On or off | Reverses relative time and radial velocity together. The binary window label is order-independent, so an ablation tests whether the reversal is useful. |
| Radial localisation error (`localization_range_std_m`) | `0.06 m` | `0.05, 0.06, 0.07 m` | Simulates uncertainty along range. The nominal strength is on the scale of the sensor's roughly `0.042 m` physical range resolution. |
| Angular localisation error (`localization_angle_std_deg`) | `3°` | `2.5°, 3°, 3.5°` | Simulates uncertainty perpendicular to range. The nominal error corresponds to about `0.16 m` of cross-range displacement at `3 m`. |

## CNN–GRU augmentations

| Augmentation | Nominal | Strengths if retained | Reason |
|---|---|---|---|
| Heatmap noise (`noise`) | `0.05` input standard deviations | `0.01, 0.025, 0.05, 0.10, 0.20` | Perturbs the input at its training scale. The default provides a starting point for a wider empirical search. |
| Range shift (`range_shift_bins`) | `13` bins | `12, 13, 14` bins | Simulates a change in sensor-to-scene distance. With Config 4 bin spacing of `0.0237 m`, the nominal shift represents about `0.31 m`. |
| Floor jitter (`floor_jitter`) | `50` raw heatmap units | `45, 50, 55` | Simulates variation in the smooth range baseline. The nominal standard deviation is informed by the empty-room floor, which varies by roughly 100–180 units across range and recordings. |
| Time reversal (`time_reverse`) | On | On or off | Reverses frame order while preserving Doppler signs. The window label is order-independent, and the ablation tests whether exposure to reversed sequences helps. |
| Doppler reversal (`doppler_reverse`) | On | On or off | Reverses time and flips Doppler sign to reverse the motion. A separate ablation compares it with the same augmentation-off baseline as time reversal. |

## How we handle overlap and evaluate the final recipe

- PointNet keeps at most one of yaw and mirror because both change orientation and the transform implementation treats them as alternatives per window. CNN–GRU likewise keeps at most one reversal mode and at most one of range shift and floor jitter. Each pair is ablated individually. If both pass, the larger mean validation-loss reduction takes precedence.
- Point jitter overlaps radial and angular localisation error on position and overlaps SNR jitter on signal strength. Start with the passing perturbation that gives the largest mean loss reduction. Add each remaining one only if it passes the same paired loss check against the current recipe.
- Compare augmentation off, the combined nominal recipe, and the strength-refined recipe on inner validation loss. Lock the choice before scoring the held-out person. Report micro, macro, and weighted F1 per person and pooled, with validation and test inputs kept clean.

The [implementation](../src/training/tuning_focused.py) defines the selection rules. The [training-time transforms](../src/data/augment.py) and [modeling notes](modeling.md) describe what the perturbations do and the sensor assumptions behind them.
