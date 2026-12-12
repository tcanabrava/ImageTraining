# MakeHuman rigid equipment pilot

This pilot uses one MakeHuman body and the Default rig. It has three
stylized designs each for helmets, shields, and swords. The helmet
follows the head, the shield follows the left forearm, and the sword
follows the right wrist. The hand pose includes a finger curl and
varies wrist rotation across the non-neutral pose sets.

The Blender render uses a body holdout for the equipment pass. Each
PNG contains one item with the occluded pixels masked out. The same
camera and pose produce the clean base. The renderer also records the
2D projection of each attachment point.

Use the isolated MPFB profile from the [pose pilot](MPFB-PILOT.md).
From the repository root, render and train with these commands.

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 6 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_props.py
PYTHONPATH=src python scripts/train_mpfb_clothes_expanded.py \
    --root runs/mpfb-props-pilot --name fitted
```

The train split has six designs and 18 poses. Evaluation uses six
different poses and all nine designs, including a held-out helmet,
shield, and sword. Both use a front and three-quarter orthographic
camera. The aligned U-Net receives a neutral reference from the same
body and camera for each item. The projected-anchor baseline uses
exact Blender positions and shifts the neutral sprite by an integer
pixel offset. The shift preserves its original projected shape and
occlusion pattern.

The editable scene is `runs/mpfb-props-pilot/scene.blend`. The fitted
layer review ZIP is under `runs/mpfb-props-pilot/fitted/evaluation/`.
Open each original `base.png` and add `equipment.png` above it.
`target.png` contains the separate Blender equipment pass.

## Grip-centered sword rotation

The renderer can project the grip, guard, and tip of each sword for
the existing renders. Use the same Blender profile and run the
following after rendering and evaluating the prop fitter.

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_props.py -- --project-only
PYTHONPATH=src python scripts/measure_mpfb_sword_warp.py
```

The warp moves the reference to the projected grip, rotates the sprite
around that point, and optionally scales it along the projected blade
axis. The review ZIP is under `runs/mpfb-props-pilot/sword-warp/`.
Each original `base.png` is paired with `equipment.png` for the
rotation-and-length result, a verified composite, and each comparison
layer. The Blender target is included as `target.png`.

## Grip estimation from 2D base frames

Run the following after exporting the sword landmarks.

```sh
PYTHONPATH=src python scripts/measure_mpfb_sword_grip.py
```

The estimator learns from 18 training-pose silhouettes in each view
using labels from the straight sword. The evaluation uses the held-out
crystal sword and six held-out poses. The neutral sword's marked grip
and blade axis are available to each method. A projected Blender grip
stands in for a marked target-frame grip. A separate comparison estimates
the grip, angle, and length from the target silhouette.

The review ZIP is under `runs/mpfb-props-pilot/estimated-sword-grip/`.
`equipment.png` is the output with the silhouette grip and a supplied
blade angle. The ZIP also includes the other fitted layers, an unmodified
`base.png`, and the separately rendered `target.png`.

## Manual grip marks on a second body

The swing uses a second body profile and a camera on the sword-hand
side. Render and score it with the existing isolated profile.

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_sword_swing.py
PYTHONPATH=src python scripts/measure_mpfb_sword_swing.py
```

The grip positions in `configs/mpfb-sword-swing-marks.json` were marked
on enlarged clean base frames. Blade directions and lengths were
obtained visually from the rendered swing and act as supplied guides.
The comparison covers six frames. The review ZIP includes unchanged
bases, the manual `equipment.png` output, the other equipment-only
variants, and the Blender target. It is under
`runs/mpfb-sword-swing/review/`.

## Blade thickness and body visibility

For the existing Blender renders, export the projected width and
thickness guides and the swing visibility masks, then run the
comparison. Use the same isolated MPFB profile as above.

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_props.py -- --project-only
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_sword_swing.py -- --geometry-only
PYTHONPATH=src python scripts/measure_mpfb_sword_visibility.py
```

The thickness-aware warp scales the neutral layer across the projected
blade axis using the width and thickness of the modeled sword. The
visibility pass approximates the weapon as a plane and checks whether
the posed body lies in front of that plane at a pixel. The existing base
and target renders supply the compositing background and evaluation
target, respectively. The review ZIP is under
`runs/mpfb-sword-swing/width-and-visibility/`.

## Sparse grip marks across the swing

Render three in-between frames per interval, keeping the six original
swing poses and their images. Use the same Blender profile.

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_sword_swing.py -- --inbetweens 3
PYTHONPATH=src python scripts/measure_mpfb_sword_keyframes.py
```

The comparison holds the projected blade guides fixed while changing
the source of the grip. Four marks from the earlier manual review
serve as interpolation anchors. Separate controls use projections at
four or six keyframes. The review ZIP is under
`runs/mpfb-sword-swing-inbetweens-3/sparse-grip-review/`.
`equipment.png` is the cubic interpolation output from manual marks.

## Where to add grip marks

After rendering the in-between swing, compare two locations for extra
marks with `PYTHONPATH=src python scripts/measure_mpfb_sword_anchor_density.py`.
The analysis uses Blender grip projections as simulated marks and adds
paired random offsets to test sensitivity to annotation errors. All
layouts share the same evaluation frames and projected blade guides.
The review ZIP is under
`runs/mpfb-sword-swing-inbetweens-3/anchor-placement-review/`. Its
`equipment.png` uses the layout with added marks near the crossing.
