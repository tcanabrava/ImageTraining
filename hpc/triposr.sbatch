#!/usr/bin/env bash
#SBATCH --job-name=triposr-pilot
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=pilot-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
scratch=$(realpath "${SCRATCH:?}")
[[ "$(pwd -P)" == "$scratch"/image-training-triposr.* ]]
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache"
export HF_HUB_CACHE="$PWD/cache/hub" HUGGINGFACE_HUB_CACHE="$PWD/cache/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1 PIP_NO_CACHE_DIR=1
export TORCH_HOME="$PWD/cache/torch" CUDA_CACHE_PATH="$PWD/cache/cuda" PYTHONNOUSERSITE=1
export EQUIPMENT_VENV="$PWD/venv" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
source hpc/environment.sh
equipment_setup_environment "$PWD"
sha256sum -c model/SHA256SUMS
"$EQUIPMENT_PYTHON" -m pip install --no-deps --no-build-isolation wheels/*
export PYTHONPATH="$PWD/upstream:${PYTHONPATH:-}"
mkdir -p runs/blender-depth runs/blender-skeleton
g++ -std=c++17 -O3 -shared -fPIC scripts/weapon_raster.cpp -o runs/blender-depth/raster.so
g++ -std=c++17 -O3 -shared -fPIC scripts/skeleton_edges.cpp -o runs/blender-skeleton/edges.so
"$EQUIPMENT_PYTHON" -u scripts/triposr_pilot.py score
