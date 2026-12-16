#!/bin/sh
# Use a private Blender profile so several headless jobs can render independently.
set -eu
profile=$(mktemp -d)
mkdir -p "$profile/extensions/user_default"
ln -s "$PWD/data/cache/mpfb/mpfb2-2.0.18/src/mpfb" "$profile/extensions/user_default/mpfb"
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 2 \
    --factory-startup --python-exit-code 1 --python scripts/render_wrist.py -- "$@"
