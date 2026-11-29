#!/bin/bash
#SBATCH --job-name=pointnet-tune
#SBATCH --partition=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --output=pointnet-%j.log

set -euo pipefail

case "${1:-}" in
    pilot)
        budget=(tune.samples=12 tune.refine_top=1 tune.refine_per_candidate=4
                tune.finalists=2 tune.additional_seeds=1)
        ;;
    full) budget=() ;;
    *)
        printf 'Usage: sbatch %s {pilot|full} [baked_dataset_dir]\n' "$0" >&2
        exit 2
        ;;
esac

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root using sbatch}"
repo="$PWD"
python="${POINTNET_PYTHON:-$repo/.venv/bin/python}"
baked="${2:-$repo/data/baked/floor_posture}"
if [[ ! -f main.py || ! -f config/search/pointnet.yaml ]]; then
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

cpus="${SLURM_CPUS_PER_TASK:-1}"
threads=2
if (( cpus < threads )); then threads=1; fi
workers=$((cpus / threads))
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg TQDM_DISABLE=1

job="${SLURM_JOB_ID:?Missing Slurm job ID}"
results="${POINTNET_RESULTS_DIR:-$repo/results/habrok}"
out="$results/pointnet-$job-${SLURM_RESTART_COUNT:-0}"
mkdir -p -- "$out"
local_data=$(mktemp -d "${TMPDIR:?Hábrók job-local storage is required}/pointnet-$job.XXXXXX")
cp -a -- "$baked/." "$local_data/"

printf 'PointNet %s | %s workers x %s CPU threads | %s\n' "$1" "$workers" "$threads" "$out"
exec srun --ntasks=1 --cpus-per-task="$cpus" --cpu-bind=cores \
    "$python" -u main.py tune model=pointnet tune.strategy=sobol "tune.workers=$workers" \
    training.epochs=30 "paths.baked_dir=$local_data" "out_dir=$out" \
    "tune.best_path=$out/tuned.yaml" "${budget[@]}"
