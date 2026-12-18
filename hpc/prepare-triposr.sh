#!/usr/bin/env bash
# Run in the streamed pilot directory on the Iris login host.
set -euo pipefail
umask 077
scratch=$(realpath "${SCRATCH:?Requires Iris scratch}")
[[ "$(pwd -P)" == "$scratch"/image-training-triposr.* && -f pilot.json ]] || {
    echo 'Expected a pilot workspace on scratch' >&2
    exit 1
}
if command -v df-ulhpc >/dev/null; then df-ulhpc; else df -h .; fi
mkdir -p tmp wheels model upstream
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" PIP_NO_CACHE_DIR=1
code=107cefdc244c39106fa830359024f6a2f1c78871
weights=5b521936b01fbe1890f6f9baed0254ab6351c04a
dino=f205d5d8e640a89a2b8ef0369670dfc37cc07fc2
fetch() {
    curl -fsSL --retry 3 --connect-timeout 20 --proto '=https' "$1" -o "$2"
}
fetch "https://codeload.github.com/VAST-AI-Research/TripoSR/tar.gz/$code" tmp/source.tar.gz
tar -xzf tmp/source.tar.gz --strip-components=1 -C upstream "TripoSR-$code/tsr" "TripoSR-$code/LICENSE"
# Inputs have alpha. Avoid installing background removal or building CUDA extensions.
sed -i 's/^import rembg$/# Background removal disabled for RGBA input/' upstream/tsr/utils.py
sed -i 's/^from torchmcubes import marching_cubes$/from pilot_mc import marching_cubes/' upstream/tsr/models/isosurface.py
cat > upstream/pilot_mc.py <<'PY'
import mcubes
import torch

def marching_cubes(volume, level):
    verts, faces = mcubes.marching_cubes(volume.cpu().numpy(), level)
    # TripoSR expects torchmcubes' reversed coordinate order.
    return torch.tensor(verts[:, [2,1,0]], dtype=torch.float32), torch.tensor(faces.astype("int64"))
PY
# Populate only the DINO configuration. The encoder weights are in the main checkpoint.
hub=cache/hub/models--facebook--dino-vitb16
mkdir -p "$hub/refs" "$hub/snapshots/$dino"
printf '%s' "$dino" > "$hub/refs/main"
fetch "https://huggingface.co/facebook/dino-vitb16/resolve/$dino/config.json" "$hub/snapshots/$dino/config.json"
fetch "https://huggingface.co/stabilityai/TripoSR/resolve/$weights/config.yaml" model/config.yaml
# Iris 2023b supplies Python 3.11, PyTorch, NumPy, SciPy, Pillow and common Python dependencies.
# The login host has Python 3.6 and a pip too old to resolve cp311 wheels.
# Fetch release files without importing or installing them on the login host.
python3 - \
    PyMCubes==0.1.6 transformers==4.35.0 tokenizers==0.14.1 safetensors==0.4.5 regex==2024.11.6 \
    huggingface-hub==0.17.3 omegaconf==2.3.0 trimesh==4.0.5 imageio==2.34.2 einops==0.7.0 \
    fsspec==2023.10.0 filelock==3.13.1 tqdm==4.66.5 antlr4-python3-runtime==4.9.3 <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path

def fetch(url):
    return subprocess.check_output(["curl", "-fsSL", "--proto", "=https", "--retry", "3", url])

for spec in sys.argv[1:]:
    name, version = spec.split("==")
    release = json.loads(fetch("https://pypi.org/pypi/{}/{}/json".format(name, version)))
    def compatible(file):
        if name == "antlr4-python3-runtime":
            return file.endswith(".tar.gz")
        return file.endswith("py3-none-any.whl") or (
            "-cp311-cp311-manylinux" in file and file.endswith("_x86_64.whl")
        )
    matches = [r for r in release["urls"] if compatible(r["filename"])]
    if len(matches) != 1:
        raise RuntimeError((spec, [r["filename"] for r in matches]))
    row = matches[0]
    path = Path("wheels") / Path(row["filename"]).name
    data = fetch(row["url"])
    if hashlib.sha256(data).hexdigest() != row["digests"]["sha256"]:
        raise ValueError(spec)
    path.write_bytes(data)
    print(path, flush=True)
PY
if [[ ! -f model/model.ckpt ]]; then
    fetch "https://huggingface.co/stabilityai/TripoSR/resolve/$weights/model.ckpt" model/model.ckpt.part
    echo '429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee  model/model.ckpt.part' | sha256sum -c -
    mv model/model.ckpt.part model/model.ckpt
fi
echo '429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee  model/model.ckpt' > model/SHA256SUMS
sha256sum -c model/SHA256SUMS
sbatch hpc/triposr.sbatch
