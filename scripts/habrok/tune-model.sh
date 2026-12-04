#!/bin/bash
# Shared setup for the PointNet and RNN Slurm entry points.
set -euo pipefail

model="${1:-}"
repo="$PWD"
case "$model" in
    pointnet)
        feature=pointcloud
        python="${POINTNET_PYTHON:-$repo/.venv/bin/python}"
        results="${POINTNET_RESULTS_DIR:-$repo/results/habrok}"
        ;;
    rnn)
        feature=heatmap
        python="${RNN_PYTHON:-$repo/.venv/bin/python}"
        results="${RNN_RESULTS_DIR:-$repo/results/habrok}"
        ;;
    *)
        printf 'Use pointnet-tune.sh or rnn-tune.sh to submit a tuning job.\n' >&2
        exit 2
        ;;
esac

mode="${2:-}"
case "$mode" in
    pilot)
        budget=(tune.samples=12 tune.refine_top=1 tune.refine_per_candidate=4
                tune.finalists=2 tune.additional_seeds=1)
        ;;
    full) budget=() ;;
    focused) ;;
    *)
        printf 'Usage: sbatch scripts/habrok/%s-tune.sh {pilot|full|focused} [baked_dataset_dir] [focused_output_dir]\n' "$model" >&2
        exit 2
        ;;
esac

baked="${3:-$repo/data/baked/floor_posture}"
if [[ ! -f main.py || ! -f "config/search/$model.yaml" ]]; then
    printf 'Submit from the repository root.\n' >&2
    exit 1
fi
if [[ ! -x "$python" ]]; then
    printf 'Missing Python environment at %s. Run uv sync --locked --no-dev --python 3.12 first.\n' "$python" >&2
    exit 1
fi
if [[ ! -f "$baked/state.json" || ! -f "$baked/dataset_info.json" ]]; then
    printf 'Missing baked dataset at %s. Pass a Hugging Face dataset saved to disk.\n' "$baked" >&2
    exit 1
fi
"$python" - "$baked/dataset_info.json" "$feature" <<'PY'
import json
import sys
from pathlib import Path

metadata = Path(sys.argv[1])
feature = sys.argv[2]
if feature not in json.loads(metadata.read_text(encoding="utf-8"))["features"]:
    sys.exit(f"Baked dataset at {metadata.parent} is missing the {feature!r} feature.")
PY

cpus="${SLURM_CPUS_PER_TASK:-1}"
threads=2
if (( cpus < threads )); then threads=1; fi
workers=$((cpus / threads))
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg TQDM_DISABLE=1

job="${SLURM_JOB_ID:?Missing Slurm job ID}"
out="$results/$model-$job-${SLURM_RESTART_COUNT:-0}"
local_data=$(mktemp -d "${TMPDIR:?Hábrók job-local storage is required}/$model-$job.XXXXXX")
cp -a -- "$baked/." "$local_data/"

if [[ "$mode" == focused ]]; then
    out="${4:?Pass a stable output directory for the focused run}"
    fold=()
    if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then fold=(--fold "$SLURM_ARRAY_TASK_ID"); fi
    exec srun --ntasks=1 --cpus-per-task="$cpus" --cpu-bind=cores \
        "$python" -u main.py tune-focused run --model "$model" --baked-dir "$local_data" \
        --out-dir "$out" --workers "$workers" "${fold[@]}"
fi

mkdir -p -- "$out"

printf '%s %s | %s workers x %s CPU threads | %s\n' "$model" "$mode" "$workers" "$threads" "$out"
exec srun --ntasks=1 --cpus-per-task="$cpus" --cpu-bind=cores \
    "$python" -u main.py tune "model=$model" tune.strategy=sobol "tune.workers=$workers" \
    training.epochs=30 "paths.baked_dir=$local_data" "out_dir=$out" \
    "tune.best_path=$out/tuned.yaml" "${budget[@]}"
