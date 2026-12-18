#!/usr/bin/env bash
#SBATCH --job-name=triposr-audit
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=audit-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
scratch=$(realpath "${SCRATCH:?}")
[[ "$(pwd -P)" == "$scratch"/image-training-triposr.*/cpu-* && -f results-cpu/scores.json ]]
export EQUIPMENT_VENV="$PWD/venv" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
source ../hpc/environment.sh
equipment_setup_environment "$PWD"
"$EQUIPMENT_PYTHON" -B ../scripts/audit_triposr.py
