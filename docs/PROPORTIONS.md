# How much mesh error can one reference correct?

The [registration check](REGISTRATION.md) supplied the original geometry.
Here we deliberately distort it and rebuild its surface in memory. All
results are synthetic. TripoSR has yet to run on these inputs.

## Practical comparison with estimated motion

We converted eight Blender weapons to voxels on an oblique grid with
112 cells per longest local bounding-box dimension, rebuilt their surfaces
and applied three smoothing passes. This tests rounded edges and changed
triangulation while retaining a close approximation to the intended shape.
Each model was oriented in the original neutral camera for simulation,
then stripped of its translation and scale. The fitter used the estimated
neutral palm axes and the marked grip. We kept the old shoulder tracks,
target body images and visibility model fixed.

[Visible masks](benchmarks/blender-remesh-visible.json) on the three bodies
`fresh-0` through `fresh-2` cover 180 frame poses, each with eight designs.
All 1,440 parametric control scores reproduced the previous study exactly.

| Method | Mean visible IoU | Misses | Below 10% |
|---|---:|---:|---:|
| Affine | 64.88% | 72 | 73 |
| Previous registration of rebuilt mesh | 72.97% | 72 | 73 |
| Existing parametric fit from neutral image | 78.38% | 72 | 73 |
| Rebuilt mesh with corrected proportions | 78.90% | 72 | 73 |

The correction improved 1,002 layers over previous registration and lost
366. Against the parametric fitter it gained 0.52 percentage points, with
793 gains, 575 losses and 72 ties. Six design means improved. The tapered
longsword lost 1.02 points and the double crescent axe lost 1.16. The
largest individual loss against the parametric fitter was 13.75 points.
The left view improved and the right view lost 0.21 points. We keep
the parametric fitter as the default. The rebuilt mesh starts with
information about the original shape that a single illustration may lack.

## What the correction uses

1. Find the dominant face and side normals near the expected palm axes.
   Weight triangles by area, counting opposite orientations together.
   Require at least 5% of the surface area in the final cluster.
2. Assume the two planes meet at right angles. For measured normals
   `a` and `b`, a scale error `s` along the camera depth axis satisfies
   `a.x*b.x + a.y*b.y + s²*a.z*b.z = 0`. Correct vertices by dividing
   their depth by `s`. Skip this step if the denominator is small, the
   estimate falls outside 0.5–2, or there is no reliable side normal.
3. Rotate the broad face to match the palm plane. Fit length, width,
   thickness, in-plane rotation and screen translation to the neutral
   contour. Select grip depth from the thickest ray interval.

This relies on planar surfaces with a known relation to the hand. A
silhouette alone cannot identify arbitrary depth. Curved, soft or
nonperpendicular surfaces violate the assumptions.

## Controlled distortions with exact motion

[Full mask results](benchmarks/blender-proportions.json) average the same
2,880 layers per condition, weighted by layer count across groups of
180, 1,740 and 960. The first 180 were used for development. Blender
supplied the true poses. Each row changes the mesh before registration.

| Change | Previous | Free dimensions | Face constraint | Plus depth correction |
|---|---:|---:|---:|---:|
| None | 97.88% | 97.86% | 98.07% | 98.07% |
| Rotate 4°, −6°, 5° | 97.60% | 97.59% | 96.84% | 96.86% |
| Double thickness | 35.46% | 51.55% | 98.02% | 98.02% |
| Add 35% width | 38.72% | 36.37% | 98.07% | 98.07% |
| Narrow, thicken and rotate | 48.83% | 64.26% | 98.05% | 98.05% |
| Compress camera depth to 60% | 28.35% | 28.33% | 76.03% | 98.07% |
| Bend the tip sideways | 78.02% | 78.55% | 90.48% | 90.48% |

Free dimensions starts from the original rigid fit. The face constraint
starts from the dominant plane. The mixed case uses 80% width, 160%
thickness and rotations of −5°, 7° and −4°. The bend grows quadratically
to 8% of the object length. Only the last column uses perpendicularity
to infer hidden compression.

On [the fourth body](benchmarks/blender-remesh.json), using **estimated**
poses and the rebuilt meshes, full mask IoU across 480 layers improved
from 74.10% to 80.72%. The parametric fitter reached 80.05%. Widening
the rebuilt mesh by 20%, reducing thickness to 65% and rotating by
−7°, 4° and 8° gave 51.04% before correction and 80.68% after. Expanding
camera depth to 150% gave 26.19% and 78.17%. The corrected version
still missed the same number of layers as the parametric fit, 24.

## Rejecting an obvious failure

Three tilted double crescent axe fits got stuck. The worst moving layer
lost 87.47 points. In an exploratory [follow-up](benchmarks/blender-registration-guard.json)
we kept the previous fit whenever the correction lost more than two
points of neutral silhouette IoU. This recovered the three attachments
and raised the tilted mean from 96.86% to 98.05%. Across 2,880 layers,
119 improved and one lost 0.15 points. A different rotation of −6°, 5°
and −4° triggered no rejections and scored 98.06%. This rule cannot
detect an error that leaves the neutral projection unchanged. The tables
above report the unguarded correction.

## Reproduction

Use the [previous study's inputs](DEPTH.md#reproduce-the-comparisons)
and Blender on PATH. The scripts keep candidate geometry in memory.
Only small JSON reports are written. The first two reports record the
pilot script hash at `2686da9`, before its extra scoring options were
added. The reference projection and registration functions are unchanged.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/probe_proportions.py
python3 -B scripts/probe_remesh.py
python3 -B scripts/visible_remesh.py
python3 -B scripts/probe_guard.py
python3 -B -m pytest -q
```
