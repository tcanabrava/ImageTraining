# Recovering weapon direction from a moving skeleton

The [mesh comparison](PROPORTIONS.md) left 72 layers completely outside
the target. Those layers reuse **nine body poses**. On three bodies the
left-view lunge failed at frames 6, 7 and 8, counting from zero. Each
failed pose carried eight weapons. One wrong hand estimate moved all
eight weapons together.

## What changes in the solver

1. Start with the [shoulder retries](ELBOW.md). Check for consecutive
   flagged frames between two accepted retries. In the lunge, frames
   5 and 9 provided the endpoints. Interpolate the shoulder pitch,
   sweep and elbow bend. Preserve wrist twist because it can change
   independently. Refine the arm across the clip and keep the result
   only if the total bidirectional contour cost including the wrist
   prior decreases. This reproduces the earlier gap correction, called
   `bridge` in the reports.
2. Run 24 damped Gauss–Newton iterations on the clip, including clips
   without a gap. Each iteration matches the projected outline and
   the observed silhouette in both directions. Each residual measures
   displacement along the contour normal. Distant matches have less
   influence. Keep camera, proportions and bone lengths fixed.
3. Penalize the second difference of each joint angle over time. The
   weight falls from 1,000 to 5. The previous arm refinement used fixed
   penalties on acceleration, speed and resting wrist angle. This pass
   drops the last two. The wrist multiplier controls how readily the
   solver accepts a local twist. Project the palm and its three axes
   through the fitted camera, then attach the neutral weapon as before.

This is inverse kinematics with a smoothness cost. It does not simulate
forces, collisions or the weight of an item. The solver sees body alpha
and the earlier body fit. Target weapons, rig labels and mattes enter
only during evaluation.

## Which change helped?

The [first replay](benchmarks/blender-joint-refit.json) uses the same
body tracks, neutral solids, visibility model and targets as the
[depth study](DEPTH.md). The six additional weapons cover 1,440
layers from four bodies, two cameras and two motions. The gap column
covers 12 poses shared by six designs. This group overlaps the original
mesh comparison but differs in both bodies and designs.

| Pass | Wrist weight | All IoU | Misses | Gap IoU | Gap grip | Gap direction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shoulder retries | – | 78.85% | 72 | 0.00% | 61.96 px | 23.34° |
| Direct, whole body | 0.2 | 82.13% | 72 | 0.00% | 49.43 px | 38.93° |
| Gap correction | – | 79.70% | 0 | 28.83% | 0.98 px | 10.84° |
| Arm only | 0.2 | 86.78% | 0 | 85.06% | 0.04 px | 0.75° |
| Whole body | 0.2 | 87.43% | 0 | 87.44% | 0.07 px | 0.22° |
| Arm only | 1 | 88.53% | 0 | 85.15% | 0.04 px | 0.74° |
| Whole body | 1 | 88.62% | 0 | 87.43% | 0.07 px | 0.22° |
| Whole body | 20 | 87.92% | 0 | 86.98% | 0.07 px | 0.27° |

The direct refit starts from the shoulder track without filling the
gap. It still missed all 72 gap layers. Interpolation gives the solver
a starting pose on the correct side of the silhouette. The subsequent
refit matters even outside the gap. On those 1,368 layers, the earlier
gap correction averaged 82.38% and the whole-body refit with a light
wrist penalty averaged 87.43%.

The arm control frees four parameters. The full refit also frees the
opposite shoulder and elbow, spine lean and turn, and stride. Both
use the same 24 steps, damping, joint limits and contour scale. Compare
them at the same wrist multiplier. A regression test checks that the
restricted solver with all ten parameters active reproduces the
existing trajectory solver on a quadratic problem.

## The original mesh comparison

The [matched replay](benchmarks/blender-remesh-refit.json) covers the
same three bodies, two cameras, two motions and eight designs as the
original mesh comparison. We regenerated the corrected meshes in memory.
Their mean, miss count and count below 10% matched the previous report.
For the parametric solids, both the shoulder and gap controls reproduced
every saved layer's visible IoU. A miss means zero visible overlap.

| Pass | Parametric | Rebuilt | Rebuilt on 72 | Rebuilt below 10% | Rebuilt misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shoulder retries | 78.38% | 78.90% | 0.00% | 73 | 72 |
| Gap correction | 79.48% | 80.00% | 31.06% | 1 | 0 |
| Whole body, 0.2 | 86.92% | 87.43% | 88.87% | 0 | 0 |
| Whole body, 20 | 87.57% | 88.24% | 87.82% | 0 | 0 |

On the 72 original misses, the gap correction alone placed the grip
within 0.85 px on average, yet it left 8.89° of direction error. The
light refit reduced those errors to 0.08 px and 0.25°. Relative to the
gap correction, 1,121 rebuilt layers improved and 290 worsened. The
worst loss was 62.70 points on the curved falchion in frame 5 of
`fresh-2/left/return`. Stronger smoothing reduced the worst loss to
15.00 points. We evaluated only the two whole-body settings shown
above on rebuilt meshes.

## A wrist flip in the older clips

On frame 6 of `fresh-0/front/risecontinue`, the Blender rotation was
−4.6°. The shoulder estimate was −5.4°. The whole-body pass with wrist
multiplier 0.2 moved it to −36.3° while changing the elbow bend by
less than a degree. An almost hidden hand can turn substantially without
moving much of the outline. The estimated palm then turns the entire
weapon. Increasing the multiplier to 20 brought the wrist to −6.1°.

I tried 1, 5, 20 and 60 on this example before selecting 20 for the
[stronger smoothing replay](benchmarks/blender-steady-refit.json).
Treat this choice as exploratory. The following comparisons keep the
renderer fixed within each row. The two oldest studies used the original
affine projection. Their IoUs include a different rendering error.

| Study | Layers | Previous | 0.2 | 1 | 20 | Below 10% in order |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Six added designs | 1440 | 79.70% | 87.43% | 88.62% | 87.92% | 4 / 0 / 0 / 0 |
| First two designs | 480 | 76.57% | 86.96% | 88.24% | 86.73% | 4 / 0 / 0 / 0 |
| Elbow study | 960 | 81.06% | 84.56% | 84.81% | 85.08% | 3 / 4 / 6 / 4 |
| Hook and sweep | 1440 | 62.65% | 65.70% | 65.42% | 64.48% | 0 / 0 / 0 / 0 |
| Dip, reach and rise | 1440 | 62.41% | 63.38% | 64.19% | 64.22% | 0 / 11 / 5 / 0 |

Previous means gap correction where accepted and the shoulder estimate
elsewhere. The three wrist columns are whole-body refits. All preserved
zero misses. The light refit introduced 11 severe errors on rising
motions. The stronger setting cleared them but still left one more
severe error than the previous method in the elbow study.

## New motions

The [new comparison](benchmarks/blender-joint-confirm.json) uses one
new MakeHuman profile, two cameras, two motions, 15 frames and two
weapons. The [motion definitions](../configs/blender-refit.json) include
a recoil and a change of direction with separately timed wrist turns.
The first whole-body setting was fixed before rendering. The matched
controls and stronger smoothing are follow-up analyses of the same
clips. Each clip was fitted independently. The four clips represent
60 poses and 120 layers, with no qualifying gaps.

| Pass | Wrist weight | IoU | Grip | Direction | Axis endpoint | Below 10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shoulder retries | – | 73.93% | 0.79 px | 2.05° | 4.65 px | 6 |
| Arm only | 0.2 | 87.49% | 0.14 px | 0.34° | 0.79 px | 0 |
| Whole body | 0.2 | 87.13% | 0.15 px | 0.38° | 0.86 px | 0 |
| Arm only | 1 | 88.16% | 0.14 px | 0.29° | 0.68 px | 0 |
| Whole body | 1 | 87.79% | 0.13 px | 0.32° | 0.71 px | 0 |
| Whole body | 20 | 80.29% | 0.21 px | 2.38° | 4.62 px | 6 |

The light refit improved 104 layers and worsened 16. All four clip
means improved. The far-view circle went from 56.50% to 81.34%.
Increasing the wrist multiplier to 20 reduced that clip to 62.94%
and raised its direction error from 0.75° to 8.18°. All six severe
errors with that setting came from this clip.

The arm-only setting with wrist multiplier 1 was within 0.09 points
of the full refit on the six designs and led by 0.37 points here.
The evidence supports another pass over the arm trajectory. It gives
little reason to expect a large additional gain from freeing the torso.
In the reports `arm` and `smoother` use wrist multipliers 0.2 and 1
with four free angles. `joint`, `uniform` and `steady` use 0.2, 1 and
20 with all ten angles free.

All tests use compatible synthetic characters, known attachment
conventions, precise neutral marks and an orthographic camera.
Several designs share each pose. Per-layer means describe these clips
and cannot establish a success rate for independent characters. The
results do not measure texture quality, hand-drawn sprites or generated
meshes. The original projector default remains `shoulder`.

## Use the refit

Start with the track and body frames in the
[projection example](DEPTH.md#project-a-clip). Use a new output file.
The refit verifies the ordered alpha hashes before solving and keeps
the previous estimates. Select the same method in both commands.
The example uses `smoother`, the arm-only setting with wrist weight 1.
Use `joint` for the light whole-body pass evaluated on the rebuilt meshes.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
base=runs/blender-elbow/fresh-test/flat/fresh-1/front
python3 -B scripts/joint_refit.py --track runs/blender-depth/track.json \
    --frames "$base"/thrust-{0..14}/base.png --method smoother --output /tmp/refit-track.json
python3 -B scripts/project_weapon.py --track /tmp/refit-track.json --method smoother \
    --category axe --grip 169.88445854187012 279.58642959594727 \
    --axis-point 119.91068172454834 217.8383560180664 \
    --art runs/blender-elbow/fresh/fresh-1/front/neutral/double-crescent-axe/unoccluded.png \
    --bodies "$base"/thrust-{0..14}/base.png --output /tmp/refit-example
```

## Reproduction

Prepare the [depth study inputs](DEPTH.md#reproduce-the-comparisons)
and [mesh comparison](PROPORTIONS.md#reproduction). Use the cached MPFB
2.0.18 source and Blender on PATH. The fresh render requires Linux
with `/tmp` mounted as tmpfs. The temporary Blender profile and images
are removed on exit. The replays reuse local inputs and keep new tracks
and mesh candidates in memory. The benchmark scripts write JSON
summaries with hashes under `docs/benchmarks`.
The reports record the solver at `c4f5d1e`, before the single-clip
command exposed the remaining controls. The five selectable methods
reproduced that revision's guides exactly on the front thrust example.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python3 -B scripts/probe_joint_refit.py
python3 -B scripts/probe_joint_refit.py --steady
python3 -B scripts/replay_refit_mesh.py
python3 -B scripts/confirm_joint_refit.py
python3 -B -m pytest -q
```
