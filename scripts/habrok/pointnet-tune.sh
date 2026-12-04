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

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root using sbatch}"
exec bash scripts/habrok/tune-model.sh pointnet "$@"
