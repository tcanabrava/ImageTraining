# Can we recover the arm from a silhouette?

On the [hook and sweep clips](PALM_RADIAL.md), the best mean visible
equipment IoU rose from 39.26% for geometry to 60.19% for a fitted
MakeHuman with a soft wrist constraint. The gain held on average on
[three earlier motions](PALM_GRIP.md). Severe failures increased on that
second comparison. This is an optional research tool.

## What the solver knows

The [solver](../scripts/skeleton_fit.py) receives the alpha channel of
one neutral pose and the ordered alpha channels of one clip. Both sets
use a fixed orthographic camera, 576 × 576 pixels and a known neutral
stance and grasp. The runner uses directories and filenames to separate
and order clips. The fit receives no names, motion schedule, camera
parameters, body sliders, joint labels, ground-truth poses or equipment
images. It uses future frames and assumes equal frame intervals.

The most important prior is that we know the rig and how it can move.
We use the same MPFB default skeleton, finger curl, palm coordinate
system and ten rotation controls as the generator. Real sprite artists
can change proportions, exaggerate depth, vary the grasp or draw a
different pose between keyframes. This experiment cannot measure that gap.

1. [Export](../scripts/export_skeleton.py) 81 generic bodies from Blender.
   Height, weight, muscle and gender each take the values 0.3, 0.5 and 0.7.
   Keep the neutral surface, joint centers and palm basis. Use the center
   mesh topology and group skin weights by the moving ancestor of each
   bone. These templates contain no clips.
2. Fit the neutral silhouette from eleven starting yaw angles. Refine the
   best camera yaw, pitch, scale and image offset together with four
   interpolated body parameters. Keep them fixed through the motion.
3. Pose the skeleton with fixed bone lengths. Rotate both shoulders, elbows,
   the right wrist and the torso. A shared stride drives hips and knees.
   Project the skinned mesh and [trace its outline](../scripts/skeleton_edges.cpp)
   with horizontal and vertical scans. Count winding to discard internal
   edges, including edges hidden by another limb.
4. Match outlines in both directions. Minimize robust point-to-normal
   displacement with damped Gauss–Newton updates. The independent fit
   tries four starting poses per frame and up to three more arm positions
   on difficult frames. Select by mean bidirectional contour distance.
5. The sequence fit starts from the independent solutions and penalizes
   second differences of the joint angles over all 15 frames. The
   regularized variant restarts wrist roll at neutral, increases the
   acceleration penalty on all joints and softly favors neutral roll.
   That comparison measures all three changes together. The model uses
   constrained inverse kinematics. It simulates no forces, contacts or mass.
6. [Freeze](../scripts/solve_skeleton.py) camera, proportions, angles,
   projected palm bases and input hashes. Only then [attach](../scripts/measure_skeleton.py)
   the artwork using the same two neutral marks available to geometry.
   Transfer grip displacement from neutral and use the projected palm
   basis for axis, foreshortening, width and shear. Reuse the original
   warp, visibility model and target masks. Check every geometry score
   against the saved baseline. The grip-only control substitutes the
   sequence grip into geometry while preserving its other predictions.

## Matched equipment results

Each set contains 48 clips of 15 frames and two designs per frame.
Means weight each of 1,440 layers equally. A miss means zero visible IoU.
Below 10% includes misses. The two designs share a pose. Opposite wrist
exits share a prefix. Layer counts therefore overstate the number of
independent observations. Both benchmarks have been examined in earlier
research. We inspected hook during development and added the regularized
variant after examining the first results. These are retrospective tests.

### Hook and sweep

| Method | Visible IoU | Grip error | Direction error | Below 10% | Misses |
|---|---:|---:|---:|---:|---:|
| Geometry | 39.26% | 6.53 px | 3.60° | 291 | 11 |
| Independent | 49.46% | 1.89 px | 8.36° | 198 | 1 |
| Sequence | 54.27% | 1.14 px | 5.60° | 95 | 0 |
| Sequence grip only | 48.86% | 1.14 px | 3.60° | 20 | 4 |
| Regularized | 60.19% | 0.77 px | 1.82° | 24 | 4 |

Sequence fitting alone improved mean IoU by 4.81 points over fitting
frames independently. The median direction error was just 0.43° but the
95th percentile reached 25.14°. The regularized variant worsened the
median to 0.75° and reduced the 95th percentile to 6.85°. It helped
sweep (44.40% to 60.11%) and hurt hook (64.14% to 60.27%).

Against geometry, the regularized fit improved 48 of 48 clip averages
and 644 of 720 frame averages. All 11 original misses rose above 10%.
On 136 layers whose opposite exits have identical body alpha so far,
grip error fell from 9.78 to 0.82 px, direction error from 4.93° to
3.25° and IoU rose from 25.89% to 50.68%. Both methods see later frames.

### Reach, rise and dip

| Method | Visible IoU | Grip error | Direction error | Below 10% | Misses |
|---|---:|---:|---:|---:|---:|
| Geometry | 53.40% | 1.67 px | 2.16° | 6 | 0 |
| Independent | 50.89% | 1.43 px | 7.57° | 173 | 1 |
| Sequence | 55.22% | 0.79 px | 5.25° | 123 | 0 |
| Sequence grip only | 54.22% | 0.79 px | 2.16° | 13 | 0 |
| Regularized | 59.46% | 0.52 px | 1.76° | 26 | 1 |

The regularized fit improved 43 of 48 clip averages and 535 of 720
frame averages. All 26 severe failures were new and came from the front
camera. On the 128 hidden layers grip error improved from 2.69 to 0.69 px
but direction worsened from 3.27° to 3.36°. The single miss occurred
on dip. The fitted elbow was nearly straight at 0.98° against 16.06°.

## Why body overlap can mislead

We [recreated the motion in Blender](../scripts/replay_skeleton.py)
from both sequence estimates on hook and sweep. MakeHuman sliders
behave nonlinearly. To correct regeneration drift, Blender aligns the
projected neutral vertices to the interpolated model with one scale and
translation per clip. The replay never reads the original poses or images.
We score its rendered body masks at alpha 128. Equipment scores above
come from the frozen fits before this separate validation.

| Animation | Body IoU | Shoulder error | Elbow error | Wrist error |
|---|---:|---:|---:|---:|
| Sequence | 99.16% | 0.22 px | 0.25 px | 0.84 px |
| Regularized | 99.18% | 0.22 px | 0.21 px | 0.65 px |

The fourth frame of the diagonal hook for body 2 accounts for all four
regularized misses across two designs and two exits. For the reversing
exit, body IoU reached 98.79% while the elbow bent 34.38° instead of
13.24°. Grip error reached 25.49 px and the projected axis missed by
21.27°. Whole-body overlap gives little weight to the hand. A next test
should preserve competing elbow bends through the ambiguous interval,
then evaluate the choice on new paths, larger wrist turns and another rig.

## Reproduction

Start from the [directional silhouette outputs](PALM_RADIAL.md#reproduction),
including the earlier grip study, cached MPFB 2.0.18 and the palm Python
dependencies. Use a fresh run directory. The runner refuses to replace
frozen tracks. The four Blender shards may run concurrently within a step.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
mkdir -p runs/blender-skeleton
for i in 0 1 2 3; do sh scripts/skeleton_templates.sh "$i"; done
g++ -std=c++17 -O3 -shared -fPIC scripts/skeleton_edges.cpp -o runs/blender-skeleton/edges.so
python3 scripts/solve_skeleton.py
python3 scripts/solve_skeleton.py --replay
python3 scripts/measure_skeleton.py
python3 scripts/measure_skeleton.py --replay
for method in skeleton regularized; do
    for i in 0 1 2 3; do sh scripts/skeleton_templates.sh "$i" replay_skeleton "$method"; done
done
python3 scripts/report_skeleton.py
python3 scripts/review_arm.py --skeleton regularized
python3 scripts/review_skeleton.py
python3 -m pytest -q
```

Open `runs/blender-skeleton/review.html` to scrub clips or jump to a
recovery and a miss. The white target overlay is for evaluation.
`equipment-regularized.html` compares the actual equipment masks.
`fitted.blend` and `regularized.blend` contain the middle-camera reversing
hook for body 0. The [report](benchmarks/blender-skeleton.json) records
hashes, group results, failure cases and paired changes.

After building templates and the contour library, fit another compatible
clip with `python3 scripts/solve_skeleton.py --reference neutral.png --frames
01.png 02.png 03.png --output pose.json`. Use square RGBA images on a
shared canvas. The output contains radians for the ten controls in the
order defined by `transforms`, camera angles in radians, pixels per world
unit, pixel offsets and the projected palm origin and basis vectors.
