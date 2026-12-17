# Does weapon thickness explain the missing overlap?

A blade can turn almost edge-on while the handle remains several pixels
wide. The affine fitter already estimates length, shear and effective
width, but it applies one transform to the entire image. We tested
whether the same hand motion projects better if each part can retain
its own thickness.

## Matched comparisons

We reused the [elbow and shoulder tracks](ELBOW.md). Within each row,
all renderers use the same predicted grip and palm motion, body,
visibility checkpoint and category threshold. Scores are mean visible
mask IoU per equipment layer at alpha 128. A miss means zero overlap.
One layer is one weapon on one frame. Counts in the final column compare
affine with fitted solid.

| Poses and weapons | Layers | Affine | Starting solid | Fitted solid | Misses |
|---|---:|---:|---:|---:|---:|
| [Elbow sequence, two designs](benchmarks/blender-depth-elbow.json) | 960 | 60.80% | 65.66% | 73.37% | 14 → 19 |
| [Shoulder retry, two designs](benchmarks/blender-depth-shoulder.json) | 480 | 63.07% | 68.32% | 76.12% | 24 → 24 |
| [Same shoulder tracks, six more designs](benchmarks/blender-depth-designs.json) | 1,440 | 65.15% | 69.70% | 78.85% | 72 → 72 |

The first row covers thrust, fold, feint and parry on four bodies in
two views, 15 frames each. The other rows share 240 frames of lunge and
return on four further bodies in two views. The six additional designs
reuse those same motions. We checked all 248 body alpha masks including
the neutral frames against the previous renders. The two original runs
also reproduce every earlier affine visible and full mask score exactly.

All 32 elbow clip averages improved, but 56 of 480 frame averages fell.
One miss recovered and six layers lost their last sliver of overlap
(previously 0.03% to 1.62%). Layers below 10% rose from 78 to 81.
The shoulder test kept 25 layers below 10% on the original designs
and 72 on the additional designs. The 72 misses are six repetitions
of the same 12 bad poses in the left lunge. Changing the renderer
cannot move an incorrectly placed hand back into position.

| Additional design, 240 layers each | Affine | Fitted solid |
|---|---:|---:|
| Arming sword | 65.14% | 78.62% |
| Leaf sword | 69.77% | 78.49% |
| Curved falchion | 68.38% | 78.76% |
| Bearded axe | 62.69% | 79.05% |
| Broad axe | 63.43% | 78.68% |
| Small hatchet | 61.49% | 79.52% |

Across these six weapons, 227 of 240 frame averages improved, one
fell and 12 tied. The gain persists before body occlusion, with full
mask IoU rising from 65.91% to 81.28%. On the 312 nearly edge-on layers
(absolute camera-depth component of the predicted unit face normal
below 0.25), visible IoU rose from 62.37% to 80.23%.

## What contributes to the gain?

- **Template selection alone.** The [starting solid control](benchmarks/blender-depth-prior.json)
  scales both starting shapes from the marks and camera, then keeps the
  better neutral silhouette by IoU. Fitting the dimensions improved all
  16 clip averages on the six designs, adding 9.15 points overall.
- **Remove thickness.** Fitting and rendering a planar model gave 54.09%
  on the six designs. Fitting in 3D and then setting local depth to zero
  at projection gave 46.62%. Both lost to affine. The analogous scores
  were 51.68% and 45.79% on the elbow study and 53.20% and 46.89% on
  the two shoulder weapons. This tests the value of thickness in this
  representation. It cannot establish that the inferred depths are unique.
- **Change the pose estimate.** On the [four-motion replay](benchmarks/blender-depth-probe.json)
  with the later shoulder retry, affine reached 66.42% and solid 81.06%.
  Both had zero misses. Layers below 10% rose from one to three.
- **Supply Blender poses for diagnosis.** The earlier affine control used
  the exact relative rig projection and reached 72.95%. Giving the frozen
  solid the true target grip and normalized axes gave 93.32%. The actual
  target artwork passed through the same visibility model gave 95.69%.
  These runs use privileged labels and measure remaining sources of error.
- **Bridge the known gap.** The [exploratory replay](benchmarks/blender-depth-gap.json)
  repeats the earlier interpolation and joint refit between successful
  shoulder retries. Affine and solid reached 63.65% and 76.57% on the
  two designs and 66.03% and 79.70% on the six. Both had zero misses
  and respectively five and four layers below 10% in each set. An initial
  replay differed by 0.0093 points from the historical affine score.
  Restoring the original solver worker imports reproduced all 120 affected
  visible scores exactly. We saved the resulting guides before comparing
  renderers. The gap rule was devised after inspecting this interval.

## How the projection works

1. Supply one unoccluded neutral RGBA layer, its category, a grip point
   and an axis endpoint. The experiment uses precise neutral marks from
   Blender. The endpoint encodes nominal blade length for swords and
   shaft reach for axes. The solver uses the distance between marks and
   the estimated palm orientation to undo foreshortening. It assumes
   the artwork follows the rig's grip axis.
2. Build rectangular cross sections in palm coordinates. Start a sword
   with a narrow or broad blade, or an axe with one or two edges. Use
   a 30 mm handle diameter at the estimated camera scale as a prior.
   For each start, take 42 damped Gauss–Newton steps matching the neutral
   contours in both directions. Penalize departures from the starting
   dimensions. Keep the lowest penalized contour error.
3. Save the mesh once per neutral image. Rotate it using each frame's
   estimated palm axes and place it at the same corrected grip as affine.
   Render triangles with a depth buffer and nine samples per pixel.
   Project colors from the neutral image and extend the nearest opaque
   color outside its outline. Apply the existing visibility model last.

The fitter receives no target equipment art, target rig labels, design
identifier, mesh or second view. I inspected the Blender generator when
choosing the category priors. All eight designs are from that family,
so this is a test of additional designs within a familiar construction.
The data use a compatible MakeHuman rig, known attachment conventions,
orthographic cameras and precise marks. We measured silhouettes only.
Color, hidden decoration, noisy hand marks and unrelated drawing styles
still need separate evaluation. The projector is optional.

## Attaching an existing mesh

The [registration experiment](REGISTRATION.md) isolates the effect of
camera alignment and hidden grip depth by removing the attachment from
the original Blender meshes. It also documents the controls for meshes
generated by the [Iris pilot](../hpc/README.md#triposr-geometry-pilot-on-iris).

## Project a clip

Prepare the [skeleton templates and contour helper](SKELETON.md#reproduction).
Run from the repository root with one square RGBA canvas across inputs.
The following example uses the elbow study's front thrust frames.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
mkdir -p runs/blender-depth
g++ -std=c++17 -O3 -shared -fPIC scripts/weapon_raster.cpp -o runs/blender-depth/raster.so
base=runs/blender-elbow/fresh-test/flat/fresh-1/front
python3 scripts/fit_elbow.py --reference "$base/neutral/base.png" \
    --frames "$base"/thrust-{0..14}/base.png --output runs/blender-depth/track.json
python3 scripts/project_weapon.py --track runs/blender-depth/track.json \
    --category axe --grip 169.88445854187012 279.58642959594727 \
    --axis-point 119.91068172454834 217.8383560180664 \
    --art runs/blender-elbow/fresh/fresh-1/front/neutral/double-crescent-axe/unoccluded.png \
    --bodies "$base"/thrust-{0..14}/base.png --output runs/blender-depth/example
```

Use a new output directory. The default method is `shoulder`. The output
contains a full PNG per frame plus the mesh and placements in
`projection.json`. Supplying `--bodies` checks the ordered alpha hashes
and writes visible PNGs using the existing equipment visibility checkpoint.
Omit it for full layers only. All 15 exported full and visible masks in
this example reproduced the corresponding shoulder replay IoUs.

## Reproduce the comparisons

Complete the [elbow and shoulder experiments](ELBOW.md#running-the-experiment),
including the probes. Compile the rasterizer as above. Use the same
environment and run the following from the repository root.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
for i in 0 1 2 3; do sh scripts/skeleton_templates.sh "$i" render_depth; done
for study in elbow shoulder designs; do python3 scripts/measure_depth.py "$study"; done
python3 scripts/ablate_depth.py
python3 scripts/probe_depth.py
python3 scripts/depth_gap.py
python3 -m pytest -q
```

Open `runs/blender-depth/designs/review.html` to compare each visible
mask with the target. The `elbow` and `shoulder` directories have the
same review. Predictions, frozen neutral meshes and frame scores stay
under `runs/blender-depth`. Summary reports and hashes are in
`docs/benchmarks/blender-depth-*.json`.
