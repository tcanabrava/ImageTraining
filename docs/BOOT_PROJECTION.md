# Which part of the boot projection needs work?

**The shape of the boot has the largest measured effect.** On 960
replayed rigid layers, replacing only the rounded solids with the exact
neutral mesh raised visible pair IoU from 84.66% to 88.08%. Replacing
only the camera raised it to 84.82%. These are diagnostic results
using Blender data.

The new experimental `--boot-joint` option needs one neutral drawing,
its aligned body and joints, and the bare animation. On a new lunge it
raised pair IoU from **83.79% to 85.38%**. The previous selector and
default fitter remain available unchanged.

## 1. Measure the effect of each input

We replayed the rigid subset of the [binding study](BOOT_BINDING.md).
Bank and Hop each contribute 240 layers and Planted contributes 480.
There are four designs, four bodies across three motions and five
cameras per body. The evaluator checks the prior pair IoU for each
motion. For each of the 960 layers it also checks that the two scoring
paths produce the same baseline metrics.

We ran all 16 combinations of four replacements in the depth pass.

- **Mesh** uses the actual rest vertices, faces, bone assignments and
  ankle-relative offsets. This supplies scale and attachment information
  along with shape. Each component follows the estimated bone axes unless
  we also replace rotation.
- **Camera** replaces the orthographic orientation and pixels per metre
  for the local boot offsets. Screen position stays anchored at the
  ankle. This isolates camera effects on projection after fitting. We
  keep the earlier shape parameters and skeleton estimates.
- **Rotation** supplies the complete Blender bone transforms' linear
  parts, including the character's turn. The ankle positions stay
  fixed unless we also replace placement.
- **Ankle** supplies screen position and relative depth for both ankles.
  Each estimated occluding leg moves by the same translation as its
  boot. The occluding surface remains an estimate in every experiment.

The earlier 60/40 transfer and side tracks stay frozen. The blended
column averages the depth-tested coverage and that transfer equally.
Direct coverage uses only the depth mask. We threshold alpha at 128
on the 96 × 96 grid and average pair IoU over layers.

| Blender inputs supplied | Blended | Direct coverage |
|---|---:|---:|
| None | 84.66% | 83.81% |
| Camera | 84.82% | 83.82% |
| Ankle | 84.92% | 83.72% |
| Rotation | 84.28% | 82.59% |
| Rotation and ankle | 86.49% | 85.55% |
| Neutral mesh | 88.08% | 88.35% |
| Neutral mesh and camera | 88.85% | 89.41% |
| All four | 93.66% | 97.28% |

With all four supplied, the largest coordinate error against Blender's
posed vertices was under 0.000011 pixels. The remaining direct mask
error includes estimated occlusion and rasterization differences. The
blend helps the estimated geometry but pulls down very accurate masks.

**Interactions matter.** Exact rotations alone lost 0.38 points.
Combining them with correct ankle placement gained 1.83 points over
the baseline. The mean absolute errors of the estimated camera were
0.23° in azimuth, 0.15° in elevation and 1.75% in scale. The mean
ankle position error was 0.60 pixels. A shorter body can look like a
smaller camera scale when the fitter uses a generic skeleton. On Bank
the camera change reduced misses from 32.48 to 20.98 but increased
extra pixels from 17.99 to 30.86 per layer.

We averaged the incremental gain of each replacement over the 24
possible orders. The resulting shares of the 9.00-point blended gain
were 4.91 points for mesh, 1.90 for ankle placement, 1.50 for rotation
and 0.68 for camera, before rounding the total. These shares split
interactions among factors. They describe this intervention set only.

## 2. Try a refinement without Blender inputs

We kept the [previous neutral selector](BOOT_SHAPE.md). If the shell
wins it stays unchanged. For rounded solids the [new pass](../scripts/boot_joint.py)
takes three more passes over ten dimensions with steps of 1/4, 1/8
and 1/16 of the original step sizes. It then scores proposals for
both feet together against each bare target.

Each foot has 27 choices. Both screen coordinates can move by −0.65,
0 or +0.65 pixels and pitch can change by −7°, 0 or +7°. We taper
translation to zero at the knee. We score all 729 pairs by squared
silhouette error below the hips, with a penalty of 0.35 per squared
pixel of translation and 0.15 for a pitch change per foot. The
winning pose updates the depth pass only. The earlier transfer and
reported body tracks are unchanged.

A second experiment alternates dimension and camera adjustments on
the neutral boot and bare legs. We carry those camera corrections into
the moving fit. We corrected an elevation conversion error and reran
all views. The fixed-camera version was chosen before scoring the
[new lunge](../configs/blender-turn-lunge.json).

| Automatic method | 960 replays | 300 lunge layers |
|---|---:|---:|
| Previous selector | 84.66% | 83.79% |
| Finer dimensions only | 84.98% | 83.98% |
| Dimensions and camera | 84.94% | 83.89% |
| Ankle search only | 85.29% | 85.11% |
| Dimensions and ankle search, fixed camera | 85.62% | 85.38% |
| Dimensions, camera and ankle search | 85.65% | 85.08% |

All 105 neutral references selected solids. Camera adjustment gained
0.03 points on the replays over the fixed camera and lost 0.30 on
the lunge. The main option therefore retains the fixed camera.

## 3. Check gains and losses

The lunge uses a new body, five camera views and 12 poses. Four designs
recur and the fifth is a riding boot with a raised heel and tall shaft.
Each design contributes 60 layers. We report this motion separately
because the replays informed development.

| Lunge design | Previous | New | Better / worse / tied |
|---|---:|---:|---:|
| Square toe | 84.06% | 86.02% | 45 / 14 / 1 |
| Upturned point | 83.39% | 85.15% | 47 / 13 / 0 |
| Flared cuff | 82.35% | 83.75% | 48 / 11 / 1 |
| Armor | 83.41% | 84.70% | 41 / 16 / 3 |
| Riding boot | 85.72% | 87.29% | 49 / 11 / 0 |
| All | 83.79% | 85.38% | 230 / 65 / 5 |

Every camera improved on average. Side IoU rose from 80.44% to 81.96%.
Mean missed pixels fell from 37.36 to 34.28 and extra pixels from
25.57 to 21.69. Among the 960 replay layers, 671 improved, 245
regressed and 44 tied.

For each consecutive pair we subtract the first binary mask from
the second. We sum absolute differences between predicted and true
changes. A reversed change counts twice, a static error counts zero.
Mean error fell from 105.59 to 96.94 over 275 lunge transitions and
from 91.27 to 86.24 over 880 replay transitions. This measures
silhouette motion. It cannot establish texture stability.

The five views share one new motion. The synthetic boots use the
same two rigid attachments assumed by the fitter. We have no test
here of hand-drawn art, flexible boots or the shell branch on new
images. The additional ankle search runs independently per frame
after temporal pose estimation.

## Reproduce

Use the [boot turn setup](BOOT_TURN.md). The evaluator requires the
expanded clothing cache, Blender with MPFB and a C++ compiler. It
keeps one motion in temporary storage at a time.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/project_boot_turn.py --boot-joint --leg-occlusion \
  --source neutral/base.png --joints neutral/joints.json \
  --art neutral/boots.png --output tracked poses/*.png
python3 -B scripts/score_boot_projection.py
python3 -B -m pytest -q
```

Open `runs/boot-projection/review.html`. On **lunge**, **Best gain**
shows the pointed boots at left-84, frame 05 (+11.51 points).
**Worst loss** shows the square toe at right-07, frame 08 (−3.16).
The [JSON report](benchmarks/boot-projection.json) separates the 16
controls from `automatic`. In that section `previous` and `selected`
are the two CLI paths, `fixed` forces refined solids and `joint`
also tunes the camera. The two paths apply the original shell
decision. The [evaluator](../scripts/score_boot_projection.py)
reads target equipment only for scoring.
