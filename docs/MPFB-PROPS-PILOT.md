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

Use the same comparison on the alternate backhand and overhead motions
by adding `--motion backhand --inbetweens 3` or
`--motion overhead --inbetweens 3` to the swing renderer. Pass
`--root runs/mpfb-sword-backhand-inbetweens-3` or
`--root runs/mpfb-sword-overhead-inbetweens-3` to the anchor analysis.
Each motion has its own layer review ZIP.

## Learned refinement of a placed sword

After generating prop-pilot sword landmarks and rendering the swing,
backhand, and overhead clips with three in-between frames per interval,
run `PYTHONPATH=src python scripts/train_mpfb_sword_refiner.py`.

The refiner takes a crop of the clean body and the pre-positioned sword.
It learns a small displacement field and a visibility mask while
sampling color from the input sword layer. Training uses the original
prop pilot's straight and short swords. Evaluation uses the crystal
sword, other body profiles, and different motions. The same perturbed
geometry input is used for both methods on each evaluated frame.

The checkpoint, scores, preview, and layer ZIP are in
`runs/mpfb-sword-refiner/`. In the review archive, `geometry.png` is
the starting layer and `equipment.png` is the learned refinement.

## Whole-sword correction

Run `PYTHONPATH=src python scripts/train_mpfb_sword_transform.py` with
the same input renders as the local refiner. The model learns the
inverse of the simulated perturbation to the grip, angle, and projected
blade length. It produces one correction for the entire sword. The
evaluation reuses the same seeded perturbations as the local refiner
and includes half-strength and grip-only corrections.

The results are in `runs/mpfb-sword-transform/`. Open the unchanged
`base.png` and add `equipment.png` above it for the full correction.
The archive also includes the geometry baseline, half correction, and
grip-only correction.

## Learning to locate the grip from the clean body

Render the clean training poses with the isolated MPFB profile, then
train the grip heatmap. The evaluation uses the existing three dense
swing renders.

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 6 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_grip_training.py
PYTHONPATH=src python scripts/train_mpfb_grip_heatmap.py
```

The heatmap takes a body crop around an existing grip estimate. Its
predicted position is used to move the sword as a unit with the same
blade guides used by the interpolation baseline. The review ZIP in
`runs/mpfb-grip-heatmap/` includes the clean base, the interpolated and
learned layers, the exact-grip control, and the rendered target.

## Deciding whether to apply a learned grip correction

Render the two additional calibration bodies, then evaluate the frozen
heatmap with a confidence gate:

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 6 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_grip_training.py -- --validation
PYTHONPATH=src python scripts/measure_mpfb_grip_gate.py
```

The confidence gate is fitted using grip-error changes on one calibration
body and its threshold is chosen on the other. The review ZIP in
`runs/mpfb-grip-gate/` includes the clean base, interpolation, heatmap
output, confidence-gated `equipment.png`, outline-rule alternative,
and Blender target.

## Calibrating the gate on interpolation errors

Render six separate clips on the calibration bodies and calibrate the
same gate using four- and six-mark grip tracks.

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 6 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_grip_training.py -- --trajectories
PYTHONPATH=src python scripts/measure_mpfb_grip_gate.py --trajectories
```

The renderer outputs body frames with grip labels. The evaluator adds
noise to keyframe marks, interpolates the track, and fits and tunes
the confidence check on separate bodies. The original test clips and
heatmap stay fixed. The review ZIP is in `runs/mpfb-grip-trajectory-gate/`.

## Testing frozen gates on fresh motions

Render the fresh motions by passing `--motion diagonal --inbetweens 3`
and `--motion return-cut --inbetweens 3` to the swing renderer. Then
run `PYTHONPATH=src python scripts/measure_mpfb_grip_gate_fresh.py`.
This loads the existing grip heatmap checkpoint and the confidence
settings from the two earlier benchmark JSON files. The review ZIP
in `runs/mpfb-grip-gate-fresh/` contains the unmodified base, all
comparison layers, and the target. Its `equipment.png` is the output
with the motion-calibrated gate.

## Testing hand-marked grips

Run `PYTHONPATH=src python scripts/measure_mpfb_grip_gate_fresh.py --manual-marks`
on the same diagonal and return-cut clips. This uses the grip positions
in `configs/mpfb-sword-fresh-grip-marks.json`, measured in pixels from
the upper left of each enlarged clean keyframe. The gates, scored
frames, and supplied blade guides match the simulated-mark comparison.
The separate review ZIP is in `runs/mpfb-grip-gate-manual/`.

## Sword, axe, shield, and armor variations

The collection has 16 original designs built as Blender meshes. It
includes an arming sword, leaf sword, falchion, and longsword; a bearded
axe, double-crescent axe, broad axe, and hatchet; round, kite, heater,
and pavise shields; and plate, brigandine, mail, and lamellar armor.
Armor uses independently mounted torso, shoulder, and, where present,
upper-leg pieces. The renderer attaches handheld equipment to the
right wrist and shields to the left forearm.

Use the isolated MPFB profile from the [pose pilot](MPFB-PILOT.md).

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_equipment_variations.py
python scripts/measure_mpfb_equipment_variations.py
```

Each design has three same-design references for each body and view.
The evaluation uses six separate poses, two bodies, and two camera
views. It compares moving the neutral sprite by its attachment point,
warping the neutral sprite with projected rig axes, choosing the
closest of three references by rig orientation, and estimating
occlusion against independently projected body depth. The last three
methods warp each armor piece separately. Reference selection and
visibility use geometry available from Blender. These scores
characterize fitting with supplied geometry. A separate experiment
would be needed to measure fitting from drawn frames or user marks.

The [benchmark summary](benchmarks/mpfb-equipment-variations.json)
reports mean silhouette IoU against Blender's visible equipment layer,
per design and category. The scoring run also writes the complete
per-frame results and layer pairs under
`runs/mpfb-equipment-variations-576/evaluation/`. For a representative
case of every design, open `equipment-review.zip`. Open the original
`base.png`, then add `equipment.png` above it at 576 × 576 pixels. Toggle
`target.png` in the same position to see the rendered target.

The original rigid-prop U-Net can be evaluated on the same poses
after the geometry scorer finishes.

```sh
PYTHONPATH=src python scripts/measure_mpfb_equipment_checkpoint.py
```

The probe uses the existing 400-step checkpoint at its native 96 × 96
input size. It uses the clean neutral body and aligned, unoccluded
neutral gear as the reference pair. The static reference and geometry
comparison are both scored on the same 96 × 96 targets. The checkpoint
was trained on the original sword, shield, and helmet pilot and is
frozen for this test on the 16 new designs. The
[checkpoint benchmark summary](benchmarks/mpfb-equipment-frozen-prop.json)
reports the results. The per-frame scores are in
`runs/mpfb-equipment-variations-576/checkpoint-probe/`.

## Training placement and visibility

The expanded training renderer exports fresh character poses and
variants of the four equipment types in the rigid-equipment benchmark.
It changes item proportions and preserves each item's attachment.
Each labeled case contains a clean body, projected attachment axes,
unoccluded equipment, and a matte showing where the character hides it.
Additional poses carry only clean images and geometry labels. Studio,
flat, and hard-edge renders provide three appearances for the clean body.

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_equipment_training.py \
    -- --scale pilot --output runs/mpfb-equipment-training-pilot
PYTHONPATH=src python scripts/train_mpfb_equipment_fitting.py \
    --output runs/mpfb-equipment-fitting-pilot
```

The pilot has 1,024 layered training cases and 256 layered validation
cases. `--scale full` renders 6,144 training cases and 768 validation
cases. Render full cohorts 0–9 with separate `--cohort` arguments
when using parallel Blender workers. Start training after all cohort
manifests have been written.

The placement network takes two clean body frames and supplied guides
for an aligned equipment reference. It predicts translation and rotation
of each equipment part. The fitter warps the actual reference pixels.
A second network estimates visibility from the clean body and the warped
equipment silhouette. Its cutoffs are selected by equipment type on the
validation bodies. The main test uses clean target images. It reports
extra controls for one simulated target attachment mark and for fitting
with Blender's target geometry.

The pilot's [summary](benchmarks/mpfb-equipment-fitting-pilot.json)
covers 384 cases from the original rigged benchmark. Training uses
different body profiles, motions, and mesh instances from that test.
The mesh variants and held-out examples share underlying procedural design
families. The historical U-Net comparison uses the same 96 × 96 scoring
grid, and the placement model receives exact guides for the reference art.

The [expanded run](benchmarks/mpfb-equipment-fitting-full.json) used
`--placement-steps 1600 --mask-steps 900` and the full training renders.
It averaged 40.81% IoU on the common 96 × 96 grid. The weapon controls
compare the learned fit, a simulated grip mark, and two simulated
screen-space marks that fix both grip and projected axis endpoint.

The LPC probe reserves an authored axe and two armor designs from the
pinned Universal LPC revision. It uses marks made on one source image per
design, with a planar approximation for the reference depth. It measures
IoU at the original 64 × 64 game resolution. The import preserves the source
attribution and is excluded from all training.

```sh
PYTHONPATH=src python -m equipment_fitter fetch-lpc \
    --selection configs/lpc-equipment-placement-holdout.json \
    --output data/lpc-equipment-placement-holdout
PYTHONPATH=src python scripts/measure_lpc_equipment_fitting.py
```

For layer review, use `layer-review.zip` in the fitted run directory.
Each example contains the original `base.png`, fitted `equipment.png`,
and separately rendered `target.png`. LPC probe layers are in the
`lpc-probe/` subdirectory of the pilot run.
