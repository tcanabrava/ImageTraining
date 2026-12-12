# MakeHuman pose pilot

The pilot uses Blender 5.3.1 and the [MPFB v2.0.18 source release](https://github.com/makehumancommunity/mpfb2/tree/v2.0.18). It poses the same neutral human with the Default and Game Engine rigs. Each rig has four manually posed positions and three orthographic views. The helmet is a procedural shell attached to the head bone.

Extract the tagged release into `data/cache/mpfb/mpfb2-2.0.18`. From the repository root, run the following in a shell. The temporary profile keeps the user's Blender settings separate.

```sh
profile=$(mktemp -d)
mkdir -p "$profile/extensions/user_default"
ln -s "$PWD/data/cache/mpfb/mpfb2-2.0.18/src/mpfb" "$profile/extensions/user_default/mpfb"
for rig in default game_engine; do
    ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
        --factory-startup --python-exit-code 1 --python scripts/render_mpfb_pilot.py -- "$rig" || exit
done
python scripts/package_mpfb_pilot.py
```

Open `runs/mpfb-pose-pilot/layer-review.zip`. For each view and pose, open `base.png` and place `equipment.png` above it at the same origin. The equipment render uses a body holdout for occlusion. `composite.png` verifies the two-layer overlay. The render script also saves the editable Blender scenes.

Run `PYTHONPATH=src python scripts/measure_mpfb_translation.py` in the
project Python environment to score head translation and produce a
separate review ZIP under `runs/mpfb-pose-pilot/head-translation/`.
