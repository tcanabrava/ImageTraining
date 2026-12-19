# Turning boots from one drawing

**One neutral drawing recovered about 63% of the gap to three drawings**
on a fresh synthetic turn. The [moving fitter](MOVING_LEGS.md) scored
66.36% visible IoU, the new blend 70.67% and the three-view selector
73.16%. The blend won on 161 of 216 layers and lost on 55 against the
moving fitter. Its worst loss was 30.50 points on the last sprinter
frame at left 16° with ankle boots. All three methods had zero complete
misses and zero layers below 10%.

## Why two estimates help

On a turn, the outlines of the shin and foot change even if their joint
positions are known. A warp based on bones preserves details but can
stretch them in the wrong direction. A mesh can approximate a change of
view but has to guess depth, clearance and hidden surfaces. We give both
methods the **same** neutral bare body, neutral landmarks, aligned pair
of boots and ordered bare target silhouettes. Only the three-view
comparison gets two more neutral bodies, landmark sets and drawings.

1. [Estimate the turn](../scripts/turn_pose.py) by aligning the neutral
   landmarks with a generic MakeHuman template. Project its upper body
   at 25 rotations from −48° to +48°. Compare alpha above the hips
   after searching over translation. Choose a sequence minimizing the
   sum of squared pixel errors, 0.012 times squared yaw and 0.1 times
   squared second differences of yaw in degrees. This lets adjacent
   frames disambiguate a swinging arm. If the entire path stays within
   8° of neutral, return the original moving fit.
2. Rotate both legs about the hip midpoint. Estimate translation from
   the waist and crown. Rank 315 bends per leg against each aligned
   silhouette, retain 32 per side, score their 1,024 unions and keep
   16 pairs. Choose a path across the clip and refine each pose twice.
3. [Fit a surface](../scripts/turn_boot.py) to the neutral boot alpha.
   Search six shaft cuts, four offsets along surface normals and three
   symmetric offsets away from the center. Deform that surface with
   the leg. For each output pixel, use the displacements of the nearest
   48 projected vertices to find where to sample the original drawing.
   This approximates the flow of pixels without an explicit depth test.
4. Near profile, the ankle spacing on the horizontal axis is at most
   the mean projected foot length. Here we give a quarter of the weight
   to the projected shell with colors extended from the nearest visible
   artwork. The more opaque boot wins where the legs overlap.
5. Average this result at 60% with the moving fitter at 40% in
   premultiplied RGBA. The earlier fit independently estimates the legs
   without rotating the body. The two fits can disagree about a pixel
   or even the identity of a foot.

## Which part helped?

Mean visible IoU thresholds alpha at 0.5 and scores the pair per layer.
**Joints** changes the pose solver but keeps the older warp. **Flow**
uses the surface displacement instead. **Surface** adds the profile
correction. **Blend** combines Surface with Single. **Three** selects
among three supplied drawings. The linked reports contain each
body, view, clip and style separately.

| Clip | Layers | Single | Joints | Flow | Surface | Blend | Three |
|---|---:|---:|---:|---:|---:|---:|---:|
| [No turn](benchmarks/turn-control.json) | 48 | 77.17% | 77.17% | 77.17% | 77.17% | 77.17% | 77.17% |
| [Positive replay](benchmarks/turn-turn.json) | 48 | 69.21% | 70.80% | 72.09% | 72.09% | 75.01% | 74.69% |
| [Reverse replay](benchmarks/turn-pivot.json) | 54 | 63.99% | 67.70% | 73.52% | 73.97% | 73.46% | 76.02% |
| [Blend development](benchmarks/turn-holdout.json) | 180 | 66.66% | 67.62% | 67.13% | 67.52% | 70.71% | 73.47% |
| [Confirmation](benchmarks/turn-confirm.json) | 216 | 66.36% | 64.86% | 66.92% | 67.49% | **70.67%** | 73.16% |

The [180-layer clip](../configs/blender-turn-holdout.json) began as a
test of Surface. It gained only 0.87 points and worsened normalized
alpha change error from 0.665 to 0.706. We used those results to
explore blending, including weights from 50% to 75%. This made the clip
development data for the blend. The [confirmation
clip](../configs/blender-turn-confirm.json) reverses the turn, changes
the motion, cameras and bodies and fixes the weights before scoring.
Its 12 poses × 2 bodies × 3 cameras give 72 body frames, each reused
with three familiar designs. The 216 measurements are correlated.

| Confirmation slice | Single | Blend | Three |
|---|---:|---:|---:|
| Left 16° | 67.60% | 69.70% | 74.89% |
| Right 39° | 64.30% | 69.16% | 74.30% |
| Left 76° | 67.19% | 73.15% | 70.30% |
| Ankle boots | 59.72% | 64.83% | 68.01% |
| Mid boots | 71.28% | 75.68% | 76.91% |
| Tall boots | 68.09% | 71.50% | 74.57% |

All six body and camera combinations improved over Single on average.
Three won on 122 layers against Blend, lost on 93 and tied on one.

## Are the edges and motion better?

| Confirmation metric | Single | Surface | Blend | Three |
|---|---:|---:|---:|---:|
| Soft IoU, higher is better | 66.37% | 66.37% | 68.24% | 72.42% |
| Exact boundary F1, higher is better | 51.83% | 52.80% | 56.46% | 61.44% |
| Premultiplied RGB error | 0.2291 | 0.2353 | 0.2145 | 0.1884 |
| Alpha change error | 0.6627 | 0.6937 | 0.6214 | 0.5272 |
| Centroid velocity error, px/frame | 0.6939 | 0.9605 | 0.6847 | 0.7643 |
| Centroid acceleration error, px/frame² | 1.0238 | 1.4557 | 1.0230 | 1.2436 |

Soft IoU divides summed alpha minima by summed maxima. RGB error uses
absolute channel errors normalized by target alpha mass and channel
count. For consecutive frames we compare predicted changes in alpha
with actual changes, sum absolute error and divide by the mean target
alpha mass of the pair. This penalizes a frozen image of a moving boot.
The last two rows average the lengths of first and second differences
of the pair's alpha-weighted centroid error. The blend improved alpha
changes by about 6% and barely changed centroid acceleration. These
metrics cannot tell us whether an artist would see flicker.

## When the feet trade places

Mean yaw error on confirmation was 6.25°. Mean ankle error went from
0.78 to 1.35 pixels and toe error from 1.78 to 1.87 with the new pose
solver. At left 76° the solver put the wrong label on the feet in the
last two sprinter frames and first two walker frames according to
nearest assignment. The labeled mean error across both ankles and toes
in this view rose from 0.85 to 2.74 pixels. Allowing an evaluator to
exchange the feet together per frame reduced the latter to 0.68.
Across all views the new solver scored 1.61 labeled and 0.92 unordered.
The images use the predicted poses throughout. The assignment using
true joints is a diagnostic only.

### Can motion recover identity?

We tested two [assignment rules](../scripts/foot_identity.py) on the
frozen joints. Each frame has two ways to label the pair. **Smooth**
minimizes summed squared accelerations of both projected ankles and
toes across the clip. Exchanging every label gives the same cost.
We choose the orientation requiring fewer exchanges, keeping the
solver's choice on a tie. **Agreed** accepts a proposed exchange only
if it also reduces squared distance to the earlier moving fit.
Neither changes the images or uses true target joints to choose.

| Mean labeled error in pixels | Frames | Moving | Turning | Smooth | Agreed |
|---|---:|---:|---:|---:|---:|
| No turn | 16 | 0.403 | 0.403 | 0.768 | 0.403 |
| Positive replay | 16 | 1.039 | 0.510 | 0.915 | 0.510 |
| Reverse replay | 18 | 1.298 | 0.538 | 0.539 | 0.538 |
| Blend development | 60 | 1.175 | 0.766 | 0.756 | 0.766 |
| Blend confirmation, identity development | 72 | 1.278 | 1.609 | 2.243 | 0.923 |
| [Fresh identity test](benchmarks/foot-identity.json) | 96 | 1.945 | 3.327 | 0.520 | 1.611 |

Smooth fixed the four profile frames on the 72-frame replay but reversed
half the walker's clip at left 16°. Agreed caught that failure. We then
fixed both rules and tested [12 new steps](../configs/blender-turn-identity.json)
on two bodies and four cameras. Smooth improved 13 frames, worsened none
and left 83 unchanged. Agreed improved eight. Both input fits had
exchanged the same five frames on the runner at left 84°, so agreement
kept those mistakes. These improvements come from just three stretches
of motion. The different winners across clips are why the assignment
rules remain diagnostic. Neither establishes that we can place different
left and right designs reliably.

The [leg identity follow-up](LEG_IDENTITY.md) tracks whole legs,
tests boots with a different color on each side and measures what
one known ankle can resolve.

## Running the fitter

Use the repository root, Blender with cached MPFB 2.0.18, g++, NumPy,
Pillow and SciPy as in [the moving fitter](MOVING_LEGS.md). Supply aligned
96 × 96 tiles with alpha and the same neutral landmark JSON. Order the
bare targets in playback order within one continuous fixed-camera shot.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/project_boot_turn.py \
  --source neutral/base.png --joints neutral/joints.json \
  --art neutral/boots.png --output turn-output poses/*.png
```

The [command](../scripts/project_boot_turn.py) creates a new directory
with numbered transparent PNG layers and estimated angles in
`yaw.json`. Use `--surface-only` for the Surface column on turning
clips. The standard inference path is unchanged.

Reproduction also needs the expanded MakeClothes cache and RAM-backed
`/tmp`. The evaluators build the template, render temporary data and
freeze predictions before comparing against target labels. The
[image evaluator](../scripts/score_boot_turn.py) checks the earlier
scores exactly on replays. The [identity evaluator](../scripts/score_foot_identity.py)
uses four workers and checks joint predictions alone.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for study in control turn pivot holdout confirm; do
  python3 -B scripts/score_boot_turn.py "$study"
done
python3 -B scripts/score_foot_identity.py
python3 -B -m pytest -q
```

The template and benchmark share the MakeHuman body family. New poses
and body proportions do not establish transfer to hand-drawn sprites,
unfamiliar footwear, camera motion or extreme turns. A drawing that
hides a buckle supplies no evidence for what that buckle looks like.
