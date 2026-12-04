# AI Engineering Practical — Valtes

Contactless floor-posture recognition from mmWave radar data. The default task predicts whether lying occurred within a 3.2-second sliding window of radar frames (16 frames at ~0.2 s per frame). Every evaluation split is grouped strictly by participant so no person ever appears in both training and test sets.

## Setup

Requires Python 3.12+, `uv`, and `git-lfs` (`apt install git-lfs` or `brew install git-lfs`).

```bash
git lfs install && git lfs pull
uv sync
source .venv/bin/activate
```

Optional Jupyter kernel for notebooks under `notebooks/`:

```bash
uv pip install -e ".[jupyter]"
python -m ipykernel install --user --name floor-posture
```

Verify the environment with the test suite and type checker (the flag is required because `vt_radar` ships without type stubs):

```bash
uv run pytest
uv run mypy main.py --ignore-missing-imports
```

## Data and Annotation Workflow

```mermaid
flowchart LR
    RAW["data/raw/"] --> BAKE("python main.py bake")
    ANN["data/annotations/"] --> BAKE
    BAKE --> BAKED["data/baked/floor_posture"]
    BAKED -.->|"annotate / audit"| ANN
```

Data is separated into three directories:

- `data/raw/` — raw radar and camera recordings tracked in Git LFS.
- `data/annotations/` — hand-made CSV labels tracked as normal Git text files (`person_map.csv`, `presence_events.csv`, `lying_intervals.csv`).
- `data/baked/` — generated Hugging Face Arrow dataset (`data/baked/floor_posture`, gitignored, ~4.4 GB).

**Build the baked dataset before running any other command:**

```bash
# Full build from raw recordings (~20 s with 6 workers)
python main.py bake --num-proc 6 --overwrite

# Re-join updated CSVs in data/annotations/ without re-reading raw .h5 files
python main.py bake --refresh-annotations
```

Unreviewed recordings remain on disk with `lying_annotation = None` and are only skipped in memory when building windows. Note that the baked dataset contains identifiable camera feeds; keep `data/baked/` and any exported viewers local.

To review camera video in capture order, mark lying intervals, and compare them against the original `label_pose` track:

```bash
# Open the local annotation UI (edits save directly to data/annotations/lying_intervals.csv)
python main.py annotate --port 8765

# Push edited annotations into the baked dataset
python main.py bake --refresh-annotations

# Write an interval, frame, and window agreement report with deep links back into the UI
python main.py audit --out results/annotation_agreement.md
```

For baking schema details and radar pitfalls, see [docs/data_notes/baked-dataset.md](docs/data_notes/baked-dataset.md) and [src/data/README.md](src/data/README.md). For keyboard controls and `--lan` usage, see [src/annotation_tool/README.md](src/annotation_tool/README.md).

## CLI Commands

Every workflow runs through `main.py`. Pass `--help` after any subcommand for its flags.

| Command                             | Purpose                                                                                                                                                           |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `python main.py record`           | Record live TI mmWave radar and optional webcam frames to HDF5 chunks (`--cfg-file`, `--camera-port`, `--out-dir`).                                               |
| `python main.py bake`             | Build `data/baked/floor_posture` from raw recordings (`--num-proc`, `--overwrite`, `--recording`) or update annotations only (`--refresh-annotations`). |
| `python main.py annotate`         | Launch the local camera-video lying annotation server (`--port`, `--csv`, `--lan`, `--no-browser`).                                                       |
| `python main.py audit`            | Compare reviewed lying annotations against raw `label_pose` (`--csv`, `--out`, `--port`).                                                                 |
| `python main.py cv`               | Run person-grouped cross-validation and write metrics, loss curves, checkpoints, and `report.md`.                                                               |
| `python main.py tune-focused run` | Run nested person-wise model tuning, augmentation ablations, and held-out evaluation for PointNet or CNN–GRU. |
| `python main.py tune-focused summarize` | Combine four completed outer folds into a focused tuning report and write `tuned.yaml`. |
| `python main.py train-final`      | Train one deployment model on all available participants from a compatible `tuned.yaml` and save `final.pt`. |
| `python main.py report <run_dir>` | Rebuild the cross-validation report and loss curves from its `results.json`. |

## Configuration and Label Rules

Defaults live in three YAML files under `config/` and can be overridden on the command line using dotted `key=value` syntax. Unknown keys and invalid combinations are rejected immediately.

- `config/data.yaml` — paths, recording selection (`Config_4.cfg`, excluded non-top-down recordings; unknown participants are always dropped), optional heatmap denoising, and windowing rules. Loaded by `bake`, `annotate`, `audit`, and all training commands.
- `config/train.yaml` — active `model`, `seed`, `out_dir`, optimiser/loop hyperparameters (`training.*`), and `cv.*`.
- `config/models/<name>.yaml` — architecture (`model.arch.*`) and training-only batch augmentation (`model.augment.*`) for the active model only. Switch models with `model=<name>` (not `model.name=<name>`).
- [`config/search/focused.yaml`](config/search/focused.yaml) — the model grid, fixed training settings, and nominal values and strength grids for the augmentation study. Pass `--preset` to use another focused preset.

### Windowing and Label Rules

Frames are filtered to valid labelled Config 4 frames, ordered by capture timestamp, and sliced into windows of `windowing.window_len` frames (default `16`, ~3.2 s) stepped by `windowing.stride` (default `8`, ~1.6 s). Windows spanning dropped frames are skipped.

- `windowing.target` (default `lying_annotation`): selects the per-frame ground-truth column (`lying_annotation` = hand-reviewed binary labels; `label_pose` = original pose track).
- `windowing.label_rule` (default `any_lying`): determines how 16 frame labels collapse to 1 window label.
  - `any_lying` marks a window lying if **at least one** frame in the window is lying (designed so brief lying episodes are not missed).
  - `last` uses only the label of the final frame in the window.
- `windowing.collapse_lying` (default `true`): merges all `lying*` labels into `lying` and all other labelled poses into `not_lying`.

### Optional Controls (Off by Default)

- **Heatmap denoising** (`denoising.range_normalise.enabled`, `denoising.temporal_background.enabled`): per-recording signal filters applied identically to all splits before windowing.
- **Training-only batch augmentation** (`model.augment.*`): light input noise (`RNN`) and `point_drop`/`jitter` (`PointNet`) are active by default; geometric transforms (`range_shift_bins`, `floor_jitter`, `time_reverse`, `shift_m`, `height_m`, `yaw_deg`, `tilt_deg`, `mirror`, `ghost_points`, `snr_jitter_db`) default to off.
- **Class imbalance** (`training.class_weights=true`, `training.oversample_ratio=null`): training loss uses inverse-frequency class weights by default; oversampling minority training windows is off by default. Validation loss is always class-balanced.

See [config/README.md](config/README.md) for the complete parameter reference and cross-field validation rules.

## Models and Checkpoints

| `model`         | Input per Window                                                          | Architecture                                                      |
| ----------------- | ------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `rnn` (default) | `log1p` range-Doppler heatmaps `(T, 1, 256, 16)`                      | 3-block per-frame 2D CNN + GRU (~131k params)                     |
| `pointnet`      | Pooled radar points `(128, 7)` (`x, y, z, doppler, snr, time, valid`) | Shared per-point MLP + masked max/mean pool + count (~27k params) |
| `baseline`      | None                                                                      | Predicts the most frequent training class                         |

Every fold checkpoint and `final.pt` stores weights, input standardisation statistics, class names, architecture kwargs, and the windowing signature (`{target, collapse_lying, window_len, label_rule, max_points}`). Load any saved model with:

```python
from models.model import BaseModel

model, windowing = BaseModel.load("results/<run>/checkpoints/fold1_Bob.pt")
predictions = model.predict(x_test)
```

For layer details and steps to add a new model, see [src/models/README.md](src/models/README.md).

## Running Experiments and Tuning

```mermaid
flowchart LR
    BAKED["data/baked/"] --> WIN["Select & Window"]
    WIN --> CV("cv")
    CV --> RES["report.md, plots, checkpoints"]
    WIN --> GRID["Model grid with augmentation off"]
    GRID --> ABLATE["Test each augmentation separately"]
    ABLATE --> STRENGTH["Refine supported augmentations"]
    GRID --> RES
    ABLATE --> RES
    STRENGTH --> RES
    STRENGTH --> TEST["Score the saved checkpoints on the held-out person"]
    TEST --> SUMMARY["Summarize four outer folds"]
    SUMMARY -->|"tuned.yaml"| FINAL["train-final on all participants"]
    FINAL --> OUT["final.pt, final.json"]
```

### 1. Cross-Validation (`cv`)

By default (`cv.folds=null`), each outer fold holds out one participant for testing and one training participant (`training.validation=true`) for early stopping on class-balanced validation loss:

```bash
python main.py cv model=baseline cv.folds=2
python main.py cv model=pointnet training.epochs=15 model.augment.shift_m=0.3
python main.py cv training.validation=false training.epochs=5
```

Cross-validation writes `report.md`, `results.json`, fold checkpoints, and loss plots for iterative models under `results/<YYYYMMDD-HHMMSS>_<model>/`. Rebuild its report and plots with `python main.py report results/<run>`. See the [training notes](src/training/README.md), [evaluation notes](src/evaluation/README.md), and [modeling notes](docs/modeling.md).

### 2. Focused Tuning (`tune-focused`)

The study requires four participants and binary `lying` and `not_lying` labels. Each outer fold holds out one person for testing and rotates the other three through inner validation. Validation and test inputs stay unaugmented.

1. **Tune the model with augmentation off.** Evaluate all 1,024 combinations per outer fold at seed 0. The grid varies learning rate, weight decay, classifier dropout, and PointNet width or CNN–GRU hidden size. Confirm the top four across seeds 0, 1, and 2 and select the lowest mean class-balanced validation loss. Fix batch size at 32, use class-weighted training loss with oversampling off, and keep PointNet point dropout, CNN–GRU feature dropout, and CNN embedding size at their defaults. Cap inner fits at 30 epochs with patience of five validation evaluations.
2. **Ablate each augmentation.** Compare each transform at its nominal setting against the augmentation-off model on the same three seeds and three validation people. A transform passes when mean validation loss drops overall and the seed-averaged loss drops for at least two of the three people.
3. **Refine the supported recipe.** Resolve overlapping transforms and try one strength at a time. Search close to nominal values for physical transforms and use wider grids for empirical settings such as point removal or heatmap noise. Mirroring and reversal are on/off switches. Choose among augmentation off, the nominal recipe, and the refined recipe by mean inner validation loss.
4. **Evaluate on the held-out person.** Save the selection, refit the selected and augmentation-off recipes on the three training people, and report held-out micro, macro, and weighted F1 for both. Each refit uses the median best epoch count from its inner fits.

```bash
python main.py tune-focused run --model pointnet --baked-dir /path/to/baked-dataset --out-dir results/focused-pointnet
python main.py tune-focused run --model rnn --baked-dir /path/to/baked-dataset --out-dir results/focused-rnn
```

Each fold writes a `report.md`, `validation-loss.png`, and `checkpoint.pt` as it completes `model-grid/`, `ablations/`, and `refinement/`. The checkpoints contain the confirmed augmentation-off model, the combined nominal recipe, and the final selected recipe, respectively. Each distinct recipe is refit on the three outer training people at its median best inner epoch count. The held-out evaluation uses the grid and refinement checkpoints.

Each fold also stores `fits.jsonl` with resolved augmentation values, per-person and per-seed validation scores, confusion matrices, and fit status. `selection.json` records ablation decisions and settings, and `evaluation.json` records the held-out results. Once all four folds are complete, the summary writes `report.md` and `results.json` with per-person and pooled F1, mean inner validation loss, and a cohort fingerprint to check whether the models used the same labeled windows.

### 3. Train the Final Model (`train-final`)

The focused summary writes `tuned.yaml` for the recipe selected in the most outer folds. It breaks ties by mean inner validation loss and uses the median epoch count from the folds that selected that recipe. Train on all participants with the same model and baked dataset used for tuning. The command writes `final.pt` and `final.json` under `results/`.

```bash
python main.py train-final model=pointnet paths.baked_dir=/path/to/baked-dataset tune.best_path=results/focused-pointnet/tuned.yaml
python main.py train-final model=rnn paths.baked_dir=/path/to/baked-dataset tune.best_path=results/focused-rnn/tuned.yaml
```

## Running Focused Tuning on Hábrók

From the Hábrók checkout, load `uv` and create the environment. Pass shared paths to the baked Hugging Face datasets and keep each run's output on shared storage. PointNet requires the `pointcloud` feature and CNN–GRU requires `heatmap`.

```bash
module load uv
uv sync --locked --no-dev --python 3.12

sbatch --array=1-4 scripts/habrok/pointnet-tune.sh focused /path/to/baked-dataset results/focused-pointnet
sbatch --array=1-4 scripts/habrok/rnn-tune.sh focused /path/to/baked-heatmaps results/focused-rnn
```

Each array task runs one outer fold with 16 workers by default and stages the dataset in `$TMPDIR`. To resume, resubmit the unfinished fold indices with the same dataset, preset, and output directory. Once all four tasks finish, generate the reports.

```bash
.venv/bin/python main.py tune-focused summarize --out-dir results/focused-pointnet
.venv/bin/python main.py tune-focused summarize --out-dir results/focused-rnn
```

## Running on the Remote GPU PC

GPU training runs on `haukurs_pc` (Windows + WSL2 + RTX 3070 over Tailscale) via wrapper scripts in `scripts/remote_pc/`. Override target host or path with `PC_HOST` and `PC_DIR`.

```bash
# One-time setup
scripts/remote_pc/push-code.sh
scripts/remote_pc/setup.sh
scripts/remote_pc/push-data.sh

# Typical run cycle
scripts/remote_pc/push-code.sh
scripts/remote_pc/train.sh tune-focused run --model rnn --baked-dir data/baked/floor_posture --out-dir results/focused-rnn
scripts/remote_pc/logs.sh -f
scripts/remote_pc/fetch-results.sh
```

Use `status.sh` to check GPU/job state and `stop.sh` to terminate running jobs. Because WSL shuts down ~15 seconds after the last SSH session closes, `train.sh` and `job.sh` hold a local SSH keeper open for the duration of the job — **keep your local machine awake and Tailscale connected until the job finishes**. Full script reference: [scripts/remote_pc/README.md](scripts/remote_pc/README.md).

## Repository Layout

```text
main.py                 CLI entry point (record, bake, annotate, audit, cv, tune-focused, train-final, report)
config/                 YAML defaults (data.yaml, train.yaml, models/<name>.yaml) and TI radar cfgs (radar/) -> config/README.md
data/                   raw/ (Git LFS), annotations/ (tracked CSVs), baked/ (gitignored)
src/
  config/               Typed config dataclasses, YAML/CLI loaders, and cross-field validation
  data/                 Baking, annotations, preprocessing, windowing, augmentation, resampling
  models/               RNN, PointNet, baseline, checkpoints, and factory
  training/             Fitting engine, person-grouped splitting, CV, nested tuning, and pipelines
  evaluation/           Metrics, results.json schema, loss plots, report builder, annotation audit
  annotation_tool/      Local web UI for marking lying intervals from camera frames
  vt_radar/             TI mmWave radar recorder, TLV parser, and HDF5 replay toolkit -> src/vt_radar/README.md
scripts/                remote_pc/ (GPU runner scripts), viewer/ (Config 4 HTML viewer), archive/
notebooks/              exploration/, labelling/, archive/
docs/                   modeling.md, data_notes/, dev_notes/, report/, slides/
results/                Per-run outputs (gitignored)
tests/                  Pytest suite mirroring src/
```
