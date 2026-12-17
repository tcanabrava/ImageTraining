#!/usr/bin/env bash
# Local side only streams prepared images and code. No archive or weights on disk.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -B scripts/triposr_pilot.py pack | ssh -F hpc/ssh.config -o BatchMode=yes -o ConnectTimeout=15 iris-cluster '
    set -eu
    umask 077
    dir=$(mktemp -d "${SCRATCH:?}/image-training-triposr.XXXXXXXX")
    echo "Pilot directory $dir"
    cd "$dir"
    tar -xf -
    bash hpc/prepare-triposr.sh
'
