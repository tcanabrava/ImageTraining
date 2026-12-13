#!/usr/bin/env bash
#SBATCH --job-name=equipment-campaign
#SBATCH --partition=gpu
#SBATCH --array=0-10%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=logs/equipment-campaign-%A_%a.out
#SBATCH --error=logs/equipment-campaign-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the staged equipment workspace}"
# shellcheck source=hpc/environment.sh
source "$PWD/hpc/environment.sh"
equipment_setup_environment "$PWD"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}"

"$EQUIPMENT_PYTHON" "$PWD/hpc/preflight.py"
exec "$EQUIPMENT_PYTHON" scripts/run_equipment_campaign.py --index "${SLURM_ARRAY_TASK_ID:?}" \
    --device cuda --threads "$OMP_NUM_THREADS" "$@"
