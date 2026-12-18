#!/usr/bin/env bash
#SBATCH --job-name=triposr-cpu
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=cpu-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
scratch=$(realpath "${SCRATCH:?}")
[[ "$(pwd -P)" == "$scratch"/image-training-triposr.* && -f pilot.json ]]
root="$PWD"
mkdir "cpu-$SLURM_JOB_ID"
cd "cpu-$SLURM_JOB_ID"
mkdir tmp
ln -s "$root"/{model,inputs,targets,upstream,pilot.json,wheels} .
cp -r "$root/scripts" .
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" HF_HOME="$root/cache"
export HF_HUB_CACHE="$root/cache/hub" HUGGINGFACE_HUB_CACHE="$root/cache/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1 PIP_NO_CACHE_DIR=1
export TORCH_HOME="$PWD/cache/torch" PYTHONNOUSERSITE=1
export EQUIPMENT_VENV="$PWD/venv" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
source "$root/hpc/environment.sh"
equipment_setup_environment "$PWD"
sha256sum -c model/SHA256SUMS
"$EQUIPMENT_PYTHON" -m pip install --no-deps --no-build-isolation wheels/*
export PYTHONPATH="$PWD/upstream:${PYTHONPATH:-}"
mkdir -p runs/blender-depth runs/blender-skeleton
g++ -std=c++17 -O3 -shared -fPIC scripts/weapon_raster.cpp -o runs/blender-depth/raster.so
g++ -std=c++17 -O3 -shared -fPIC scripts/skeleton_edges.cpp -o runs/blender-skeleton/edges.so
"$EQUIPMENT_PYTHON" -u scripts/triposr_pilot.py score --device cpu
