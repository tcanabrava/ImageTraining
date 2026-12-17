# How much can the silhouette tell us about the wrist?

A correctly located grip can still send the tip of a long weapon far
off course. In the [previous experiment](JOINT_REFIT.md), strong wrist
smoothing prevented some false turns and erased some genuine ones.
This experiment measures what the wrist contributes to the outline
before deciding how much to smooth.

For clips mixing smooth and abrupt turns, **try `--method jerk` first**
within this research pipeline. It had the lowest mean direction error
in both Blender motion tests and kept zero severe failures in those
tests. It still lost ground on the older hook and sweep clips. The
strongest result across conditions is that weak contour sensitivity
warns of a difficult frame. Treat the choice of penalty as provisional.

## A controlled rotation

I took six poses from the earlier rising motion
(`fresh-0/front/risecontinue`, zero-based frames 5–10). For each pose I
held the camera, body shape and every other joint fixed. Blender rendered
nine wrist rotations from −0.4 to +0.4 radians, in steps of 0.1. The
[rotation probe](benchmarks/blender-wrist-twist.json) compares all 36
pairs of raw body alpha arrays per pose, before any thresholding.

**All nine masks for frame 7 were byte-identical.** At the extremes the
projected sword directions differed by 34.49° and the two unoccluded
sword masks overlapped at only 10.52% IoU. Any single direction inferred
from that body mask alone must be wrong by at least 17.24° on one of
the extremes. A sequence can supply a plausible turn, but the mask
cannot verify it.

The changed-pixel column compares the two extreme rolls. The solver
sensitivity and visible IoUs come from the original moving clip with its
actual wrist motion. IoU averages the sword and axe for each frame.
The rotation sweep supplied no data to the solver.

| Frame | Pixels changed | Sensitivity | Light | Fixed 1 | Adaptive | Jerk | Strong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 92 | 588.7 | 77.43% | 78.16% | 78.29% | 78.29% | 78.23% |
| 6 | 36 | 38.4 | 5.74% | 40.20% | 82.87% | 71.00% | 79.64% |
| 7 | 0 | 0.0 | 8.50% | 41.36% | 70.56% | 65.28% | 75.12% |
| 8 | 7 | 1.3 | 24.01% | 50.99% | 61.35% | 66.70% | 76.84% |
| 9 | 60 | 32.2 | 18.39% | 63.44% | 59.45% | 77.68% | 84.12% |
| 10 | 91 | 464.8 | 81.83% | 78.20% | 78.05% | 80.35% | 82.68% |

On frame 7, increasing the penalty at weak observations helped the
solver use neighboring frames. It still did worse than the fixed
strong penalty there. On frame 9 the adaptive result was worse than
the middle setting. These six frames motivated the experiment, so they
cannot establish a general advantage.

## How the solver uses evidence

Each refit starts with the same shoulder retries and gap correction.
At that starting pose the solver measures how a small rotation of each
joint would move the outline along its normals. Other joints may explain
the same movement. It projects the wrist response onto the other nine
responses and keeps the squared magnitude of the unexplained part.
This is the Schur complement of the other angles in the weighted
Gauss–Newton matrix. Least squares handles invisible joints.

Call that value `I`. We set `weakness = 1 / (1 + (I / 100)²)` once per
frame, before the final 24 steps. The midpoint of 100 is a heuristic
chosen after inspecting the rising motion at 576 × 576. It is sensitive
to image scale and contour sampling. It is not a calibrated probability.

| Method | Wrist penalty relative to the other joints |
| --- | --- |
| `joint` | Fixed acceleration weight 0.2 |
| `uniform` | Fixed acceleration weight 1 |
| `steady` | Fixed acceleration weight 20 |
| `adaptive` | Acceleration weight 1 + 19 × weakness at the middle frame of each triple |
| `pooled` | Same mean acceleration weight as adaptive, constant within the clip |
| `jerk` | Acceleration weight 1 plus a third-difference penalty weighted by 5 × mean weakness of the two middle frames |
| `pooled_jerk` | Same mean third-difference weight as jerk, constant within the clip |

The first control for `adaptive` is `uniform`. The `pooled` control tests
whether it matters *where* we apply extra smoothing. The third difference
measures changes in angular acceleration. A smoothly turning wrist can
reverse direction at constant acceleration without paying an extra jerk
penalty. The time step is one frame. The solver assumes evenly spaced
samples and uses the entire clip, including later frames.

## Replay on existing clips

The [replay](benchmarks/blender-adaptive-replay.json) checks the fixed
weight 1 result against every saved aggregate metric before accepting
each comparison. All methods use the same ten free angles. The first
three groups use the same parametric solids and visibility model as
before. The last two use affine projection. The first two share the
same poses, so they count as 16 clips together. The five rows cover
144 clips and 2,160 frame positions, including repeated motion prefixes.

| Group | Layers | Fixed 1 | Clip mean | Adaptive | Jerk | Clip mean jerk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Six added designs | 1440 | 88.62% | 88.53% | 88.36% | 88.69% | 88.74% |
| First two designs | 480 | 88.24% | 88.00% | 87.74% | 88.24% | 88.32% |
| Elbow study | 960 | 84.81% | 85.69% | 84.56% | 85.35% | 85.19% |
| Hook and sweep | 1440 | 65.42% | 64.85% | 64.26% | 65.17% | 65.25% |
| Dip, reach and rise | 1440 | 64.19% | 64.54% | 64.40% | 65.08% | 65.41% |

The [third-difference control](benchmarks/blender-adaptive-jerk-control.json)
is a follow-up on these clips. It replaces the local jerk coefficients
by their mean within each clip, leaving the unit acceleration cost
untouched. This improved four row means by 0.05 to 0.33 points and
cost 0.16 points on the elbow study. The first two rows reuse poses.
On this evidence, any benefit of the jerk penalty does not require
placing it at specific frames. The clip mean jerk control has only
been evaluated on these older clips.

The sensitivity is useful as a warning. Counting each frame position
once, with the first two designs representing the shared poses,
676 of 2,160 had sensitivity below 100. Their fixed-weight mean
direction error was 2.24°, compared with 0.30° in the remaining
1,484. The jerk variant reduced 2.24° to 1.98°. The adaptive
acceleration variant increased it to 2.35°.

On dip, reach and rise, the fixed middle weight left five layers below
10% overlap. All three alternatives in the initial comparison cleared
them. On the elbow study those counts were six for fixed, six for
adaptive, four for the clip mean and six for jerk. All four settings
preserved zero misses across the five groups. On hook and sweep,
jerk improved 22 of 48 clip means and worsened 26.

## New paired motions

The [new test](benchmarks/blender-adaptive-confirm.json) used two new
body profiles, two cameras and two weapons. Each 15-frame pair shares
all rotations except wrist roll. The two clips start identically, then
one wrist turns gradually and the other flicks. The
[configuration](../configs/blender-adaptive-wrist.json) specifies the
primary comparison and motion timing. All estimates were frozen before
reading the equipment targets. The two weapons share the same pose,
so the 240 layers represent 120 frame positions in eight clips.

| Method | Visible IoU | Grip | Direction | Axis endpoint | Below 10% | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `joint` | 75.11% | 0.23 px | 2.16° | 4.35 px | 0 | 0 |
| `smoother` | 75.44% | 0.25 px | 2.09° | 4.20 px | 0 | 0 |
| `uniform` | 75.86% | 0.26 px | 1.98° | 3.96 px | 0 | 0 |
| `steady` | 77.64% | 0.28 px | 2.09° | 4.18 px | 0 | 0 |
| `pooled` | 78.26% | 0.27 px | 1.96° | 3.92 px | 0 | 0 |
| `adaptive` | 77.04% | 0.28 px | 2.11° | 4.21 px | 0 | 0 |
| `jerk` | 77.69% | 0.24 px | 1.85° | 3.69 px | 0 | 0 |

| Motion | Fixed 1 | Clip mean | Adaptive | Jerk |
| --- | ---: | ---: | ---: | ---: |
| flick | 71.25% | 69.83% | 70.36% | 71.12% |
| glide | 80.47% | 86.70% | 83.72% | 84.25% |

The primary comparison gained 1.18 percentage points in mean IoU
while direction error rose from 1.98° to 2.11°. Four clip means improved
and four declined. The clip mean control gained 2.41 points overall,
with a 6.24-point gain on the glide and a 1.42-point loss on the flick.
The jerk variant gave the smallest direction error and improved five
clips. Its worst layer lost 21.52 points relative to fixed weight 1.
These results give little support to the idea that low sensitivity
alone tells us when the wrist is turning slowly.

Across the 38 weak frame positions, fixed-weight direction error
averaged 5.70° against 0.26° in the 82 stronger ones. That separation
also appears on the older clips, but even high sensitivity can occur
at an incorrect starting pose.

## Earlier reversals

The [reversal replay](benchmarks/blender-adaptive-reversal.json)
regenerates the four clips that exposed oversmoothing previously.
It checks all reported metrics for the four fixed controls against
the previous run.

| Method | Visible IoU | Grip | Direction | Axis endpoint | Below 10% | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `joint` | 87.13% | 0.15 px | 0.38° | 0.86 px | 0 | 0 |
| `smoother` | 88.16% | 0.14 px | 0.29° | 0.68 px | 0 | 0 |
| `uniform` | 87.79% | 0.13 px | 0.32° | 0.71 px | 0 | 0 |
| `steady` | 80.29% | 0.21 px | 2.38° | 4.62 px | 6 | 0 |
| `pooled` | 83.48% | 0.20 px | 2.65° | 4.97 px | 7 | 0 |
| `adaptive` | 86.68% | 0.13 px | 0.41° | 0.91 px | 0 | 0 |
| `jerk` | 88.32% | 0.13 px | 0.26° | 0.60 px | 0 | 0 |

The clip mean acceleration setting won on the eight new clips but
produced seven severe errors here, all on the far-view circle.
The jerk setting reached 84.54% on that clip. Relative to fixed
weight 1, all four clip means increased, though one increase was
less than 0.01 percentage points. At layer level 35 improved, 35
worsened and 50 tied. These clips were used during earlier development.
All experiments use compatible synthetic bodies and exact neutral
marks. They do not establish an accuracy estimate for hand-drawn art.

## Running it

In the [single-clip example](JOINT_REFIT.md#use-the-refit), use
`--method jerk` for both commands. The other options are `adaptive`,
`pooled` and `pooled_jerk`. All four save `wrist_information` for each
input frame. The defaults are unchanged.

The reports identify the source at `43fbf32`, before both pooled
controls became selectable on the command line. The four methods
reproduced that revision's guides and sensitivity values exactly on
the 15-frame front thrust example.

For reproduction, use the [joint refit inputs](JOINT_REFIT.md#reproduction).
Blender, cached MPFB 2.0.18 and RAM-backed `/tmp` are needed for the
two rendering scripts. They remove their private profiles and temporary
renders on exit. Only compact reports are saved.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python3 -B scripts/probe_wrist_twist.py
python3 -B scripts/probe_wrist.py
python3 -B scripts/probe_jerk_control.py
python3 -B scripts/confirm_wrist.py
python3 -B -m pytest -q
```
