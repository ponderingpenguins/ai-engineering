# Training, Tuning, and Pipelines (`src/training/`)

Implements single-model fitting, person-grouped splitting, outer cross-validation, nested leave-one-person-out (LOPO) hyperparameter tuning, and full-dataset final training.



## Modules

| Module                  | Responsibility                                                                                                                            |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `pipelines.py`        | Top-level entry points (`run_cv`, `run_tune`, `run_train_final`) connecting `RunConfig` to baked data and saved results.          |
| `cross_validation.py` | `CrossValidator`: outer person-grouped loop, fold checkpointing, pooled/per-fold/per-person evaluation, and report writing.             |
| `tuning.py`           | `Tuner` (inner LOPO grid search), `best_overall()` (outer-fold winner selection), candidate config overrides, and `tuned.yaml` I/O. |
| `fitting.py`          | Single-model training engine: `History`, `FitConfig`, `build_augment()`, `fit_torch()`, `fit_model()`, and `fit_fold()`.      |
| `splitting.py`        | `GroupKFoldSplitter` (outer folds), `validation_split()` (single held-out training person), and `inner_splits()` (inner LOPO).      |



## Control Flow

```mermaid
flowchart TD
    CFG["RunConfig (config/loader.py)"] --> PREP["_prepare_data() (pipelines.py)\npreprocess_dataset + build_windows"]
    PREP --> CV["run_cv()"]
    PREP --> TUNE["run_tune()"]
    PREP --> FINAL["run_train_final()\nloads & checks tuned.yaml"]

    CV --> CVLOOP["CrossValidator.cross_validate()\nOuter GroupKFoldSplitter"]
    TUNE --> CVLOOP

    CVLOOP -->|"tuner set"| INNER["Tuner.tune()\ninner_splits (LOPO) over tune.grid\npooled outer-train val weights"]
    CVLOOP -->|"standard cv"| VAL["validation_split() (if validation=true)\n1 held-out training person"]

    INNER --> FIT["fit_fold() -> fit_model() -> fit_torch()\nOversample -> Augment -> Adam -> Early Stop"]
    VAL --> FIT
    FINAL --> FIT

    CVLOOP --> OUT["results/<timestamp>_<model>/\nresults.json, report.md, loss_*.png,\ncheckpoints/*.pt, tuned.yaml"]
    FINAL --> OUTF["results/<timestamp>_<model>_final/\nfinal.pt, final.json"]
```



## Walkthrough

### 1. Shared Data Preparation (`pipelines.py`)

`_prepare_data(cfg, root)` loads `paths.baked_dir`, runs `preprocess_dataset()`, builds windows for `MODEL_CLASSES[cfg.model.name].input_type`, computes empirical window duration via `window_timing()`, and captures the full configuration and `WindowCoverage` counts for `results.json`. Each fit creates its training-only oversampler from its own settings and seed.



### 2. Person-Grouped Splitting (`splitting.py`)

Participants are never split across train, validation, and test sets:

- `GroupKFoldSplitter(k, seed)`: wraps `StratifiedGroupKFold`. With `k=None`, sets `k = len(unique(groups))` (leave-one-person-out). Raises `ValueError` if `k` is outside `[2, n_groups]` or produces an empty test fold.
- `validation_split(train, groups, seed)`: holds out one whole participant from the training fold for early stopping (returns `(train, None)` when fewer than two training participants exist).
- `inner_splits(train, groups)`: generates one `(fit_idx, val_idx)` LOPO pair per participant in `train`, ordered by participant name.



### 3. Single-Model Fitting (`fitting.py`)

`fit_fold()` applies `RandomOversampler` to `fit_idx` only (never to validation or test windows), measures wall-clock training time, and calls `fit_model()`, which dispatches `TorchModel` instances to `fit_torch()` and non-PyTorch models (such as `MajorityClass`) to their `.fit()` method.

Inside `fit_torch()`:

1. Maps string labels to integers `0..K-1`, stores `model.classes_`, builds a fresh `model.net`, and fits training-only input statistics via `model._set_input_stats(x)` (forwarding the scale tensor to `augment.set_input_std()` when augmentation is active).
2. Computes inverse-frequency class weights over $`N`$ samples with $`K`$ present classes and counts $`n_c`$:

   ```math
   w_c = \frac{N}{K \cdot n_c} \quad (n_c > 0), \qquad w_c = 0 \text{ otherwise.}
   ```

   Training cross-entropy uses these weights when `training.class_weights=true`.
3. Trains with `Adam(lr, weight_decay)` on shuffled mini-batches (`batch_size`), running `augment` on each training batch (`PointAugment` uses `apply_with_count()` so `MiniPointNet` keeps the pre-drop point count).
4. When validation data is provided, evaluates class-balanced validation cross-entropy every $`\max(1, \lfloor \text{steps\_per\_epoch} / \text{evals\_per\_epoch} \rfloor)`$ steps:

   ```math
   \mathcal{L}_{\text{val}} = \frac{\sum_i w_{y_i}\,\ell_{\text{CE}}(f(x_i), y_i)}{\sum_i w_{y_i}}
   ```

   With inverse-frequency validation weights, a uniform 50/50 binary predictor scores $`\ln 2 \approx 0.693`$ regardless of class balance. Each strict improvement deep-copies `state_dict` and records `history.best_step`. Training stops after `patience` non-improving evaluations and restores the best weights. Without validation data, training runs for all `epochs` and keeps the final weights.



### 4. Nested LOPO Tuning and Voting (`tuning.py`)

`run_tune()` validates candidate keys and values before loading data. Candidates can override `model.arch`, `model.augment`, and every `training` field except `validation`. For PointNet and the CNN–GRU (`rnn`), `tune.strategy=sobol` generates candidates from a model-specific joint search space, refines within each outer fold and repeats finalists across seeds.

All Sobol coordinates map to discrete choices. PointNet has 19 coordinates and the CNN–GRU has 13. Learning rate and positive weight decay each have ten log-spaced levels. There are nine fixed control configurations that are tested before the Sobol candidates. If a Sobol point resolves to an existing configuration, the sampler advances to the next point.

Every value for a setting occupies an equal interval on its Sobol coordinate, including Off. Finite sample counts, deduplication and the fixed controls can shift frequencies in the final candidate list.

| PointNet setting | Default allocation per value |
|---|---|
| Learning rate | 1/10 for each of ten levels |
| Weight decay | 1/11 of draws for each level, including zero |
| Batch size | 1/4 for each of four sizes |
| Class weighting | 1/2 off, 1/2 on |
| Oversampling | 1/4 per option, including Off |
| Point feature width | 1/7 of draws for each width |
| Classifier dropout and point feature dropout | 1/6 per option for each setting, including zero |
| Point removal, point jitter and SNR jitter | 1/5 per option for each setting, including Off |
| Floor shift, sensor shift and ghost points | 1/4 per option for each setting, including Off |
| Tilt | 1/3 per option, including Off |
| Orientation | 1/6 per option across Off, Mirror, and four yaw limits |
| Doppler reversal | 1/2 Off, 1/2 On when the labels permit it |
| Radial and angular localization error | 1/5 per option for each setting, including Off |

The CNN–GRU uses equal shares over its own choices, including the GRU hidden size, CNN feature dimension, model dropouts and the heatmap augmentation settings. Its reversal coordinate has three mutually exclusive options with equal shares when the labels support all three. The options are Off, time reversal, and time plus Doppler reversal. The sampler excludes unsupported reversal modes before generating candidates.

Each of the top 32 candidates gets 32 model and training variations and 32 augmentation variations (a total of 64 per top candidate). The `refinement` section of `config/search/<model>.yaml` sets the resolution for smaller next steps. Learning rate and positive weight decay use discrete levels from a finer log grid within the local bounds. Ordered choices such as width, dropout and augmentation strength use smaller steps between the midpoints to adjacent phase-one values. Special rules cover switching off or reactivating settings and keep PointNet yaw and mirroring mutually exclusive.

Each group starts with round-robin single-setting comparisons where distinct candidates are available. The remaining draws choose pairs of settings uniformly within the group. Value draws are uniform among eligible local alternatives, including Off when it is available. The starting configuration and duplicate redraws determine which choices appear in the final phase-two list. Before scoring the refinements, the run saves each fold's candidates, sampler seed and starting trial IDs in `refinements-fold-XX.json` next to `candidates.json`.

Inside each outer fold:

1. `Tuner.tune()` evaluates every candidate in `tune.grid` over `inner_splits(train, groups)`. It passes `val_weight_labels = y[train]` (pooled over all outer-training participants) so every inner validation person is scored on the same loss scale.
2. Each candidate's score is the mean of its kept validation losses across inner folds (lowest wins; ties keep the earlier entry in `tune.grid`). Its epoch count is $`\max(1, \lceil \text{median}(\text{best\_epochs}) \rceil)`$.
3. `CrossValidator` refits the winning candidate on all outer `train` participants (with `val_idx=None`) for that exact epoch count, then evaluates on the untouched outer test participant.

After all outer folds complete, `best_overall()` selects the candidate that won the most outer folds (tie-break: lowest mean validation loss across its wins) with the median of its winning epoch counts, and writes `tune.best_path` (default `results/tuned.yaml`) plus a copy inside the run directory.



### 5. Final Full-Data Training (`run_train_final`)

`run_train_final()` reads `tune.best_path`, verifies that both `model` and `windowing` match the current `RunConfig` (`apply_tuned`), fits one model on all available windows with no validation split, and saves `final.pt` and `final.json` under `results/<timestamp>_<model>_final/`.

For methodological rationale and small-cohort caveats, see [docs/modeling.md](../../docs/modeling.md).



## Usage

```bash
# Person-wise cross-validation
python main.py cv model=rnn training.epochs=20

# Fixed epochs without a validation participant
python main.py cv training.validation=false training.epochs=5

# Nested LOPO tuning (writes results/tuned.yaml)
python main.py tune 'tune.grid=[{model.arch.hidden: 64}, {model.arch.hidden: 128, training.lr: 0.0003}]'

# Train the single deployment model from results/tuned.yaml
python main.py train-final
```



## Extending

- **Exposing a new tunable hyperparameter:** Add the field to `ModelConfig` (`arch` or `augment`) or `TrainingConfig`. `hyperparameter_names()` discovers dataclass fields automatically.
- **Adding a cross-validation metric:** Pass a `metrics` mapping (`(y_true, y_pred, classes) -> float | None`) to `CrossValidator` and update `src/evaluation/report.py` if it should appear in tables.
- **Adding a pipeline mode:** Implement `run_<mode>(cfg, root)` in `src/training/pipelines.py` and register the subcommand in `main.py`.
