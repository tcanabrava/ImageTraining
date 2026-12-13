#!/usr/bin/env bash
#SBATCH --job-name=weapon-guides
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=logs/weapon-guides-%j.out
#SBATCH --error=logs/weapon-guides-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the equipment-fitting workspace}"
# shellcheck source=hpc/environment.sh
source "$PWD/hpc/environment.sh"
equipment_setup_environment "$PWD"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}"

"$EQUIPMENT_PYTHON" "$PWD/hpc/preflight.py"
exec "$EQUIPMENT_PYTHON" scripts/train_mpfb_weapon_guides.py --device cuda --threads "$OMP_NUM_THREADS" "$@"
