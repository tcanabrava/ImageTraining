# Which foot poses survive fitting?

On two new grounded motions the optional `--refine-feet` pass improved
both boot IoUs in all 20 clips. Mean foot error fell 31%. The main
gain came from refining several competing poses. A floor constraint
and extra smoothing made little difference on these motions.

The [visibility follow-up](BOOT_ORACLE.md) holds this fitter fixed
and measures how much IoU remains sensitive to skeleton errors.

## What went wrong

In the [overlap study](LEG_SHADING.md), the three worst losses came
from one pose, `glare/jumper/left-39/step-01`. The old turn solver
keeps 16 coarse pairs, chooses a trajectory, then adjusts only the
chosen bends. Inspecting the candidates revealed a promising right leg
in the tenth pair. Its hip, knee, foot and lateral angles were
−8°, −36°, 0° and 0°. The old final fit was 8°, −36°, 12° and −16°.
The actual rig used −6°, −38°, −1° and −3°. The error started above
the ankle.

| Mid boots on that frame | Right toe error | Pair IoU | Side IoU | Wrong side |
|---|---:|---:|---:|---:|
| Original with overlap | 5.12 px | 83.59% | 49.17% | 45 px |
| Wider foot pitch only | 5.12 px | 83.59% | 48.55% | 46 px |
| Several poses through refinement | 0.05 px | 88.94% | 73.27% | 18 px |

In a preliminary 2× rasterization test, adjusting only foot pitch
increased toe error to 6.09 px. The 3× control above left it unchanged.
A better silhouette alone cannot tell us whether the joint is right.

## How we tested it

Every method gets the same neutral landmarks, body, aligned pair of
boots and ordered bare silhouettes at 96 × 96. We retain estimated yaw
and translation, the [60/40 transfer](BOOT_TURN.md), guarded leg
tracking and the same near-leg preference. Colors identifying the two
boots are removed from the reference. The scorer hashes the predicted
joints and side masks before comparing them with target labels.

- **Original** runs the existing turning solver and overlap rule.
- **Pitch** tests 17 foot angle offsets from −24° through 24° with the
  ankles fixed. **Local** tests 81 adjustments around the chosen leg
  in all four angles. Both controls score pairs at 3× sampling.
- **Independent** projects the meshes into the original image instead
  of shifting and interpolating the observation. Each round keeps the
  previous fit among 32 options per leg and ranks pairs by squared error
  of the union against the lower body. Expand six distinct bends per
  leg at 2× sampling and then three at 3×. Choose the best pair per frame.
  Yaw, translation and the starting fit still use the original solver.
- **Refined** keeps 24 final pairs per frame. A second sequence pass
  penalizes squared angular acceleration with weight 0.0005, selected
  on the glare replay. This is the option available in the CLI.
- **Floor** adds the squared estimated height of the lowest bare foot
  in pixels. The estimate uses the generic mesh scale and the vertical
  image translation, ignoring motion in depth.

Foot error is the frame mean Euclidean distance across both labeled
ankles and both big-toe bases. Pair IoU ignores side. Side IoU counts
a wrong-side pixel as a miss for one boot and a spill for the other.
We threshold alpha at 128 and average IoU over layers. Each motion uses
12 poses, five cameras, two bodies and three boot cuts unless specified.
Cameras and designs repeat poses. These measurements describe synthetic
MakeHuman sequences and cannot establish performance on artist sprites.

## Two new grounded motions

The lower bare foot on the two replays ranged from 4.77 cm below the
nominal floor to 4.45 cm above it. In 36 of 48 body poses the offset
exceeded 1 cm. For [Planted](../configs/blender-turn-planted.json) and
[Push](../configs/blender-turn-push.json) we moved the root vertically
until the lowest evaluated bare foot vertex reached zero. In 38 of 48
poses the other foot was more than 2 cm higher. Push also bends the
toes. This setup controls height only. It allows sliding and does
not enforce balance or boot-sole contact.

| 240 frames and 720 layers | Foot px | Lower foot px | Higher foot px | Frames >4 px | Pair IoU | Side IoU |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0.859 | 0.903 | 0.815 | 3 | 71.37% | 67.45% |
| Pitch | 0.802 | 0.856 | 0.747 | 3 | 71.96% | 68.11% |
| Local | 0.762 | 0.802 | 0.723 | 3 | 72.24% | 68.35% |
| Independent | 0.589 | 0.606 | 0.573 | 1 | 73.56% | 69.72% |
| Refined | 0.593 | 0.607 | 0.578 | 1 | 73.55% | 69.68% |
| Floor | 0.593 | 0.607 | 0.578 | 1 | 73.60% | 69.73% |

Refinement improved 207 frames, hurt 28 and tied five on foot error.
Side IoU rose on 532 layers and fell on 161. The worst frame drop
averaged 20.68 points over three designs at `push/dancer2/right-85/push-03`.
On the older Glare and Shadow replays, pair IoU went from 69.92% to
71.09% and side IoU from 66.13% to 67.15%. Four frames remained over
4 px on those replays.

## What does the toe landmark measure?

The [paired Blender probe](../configs/blender-turn-curl.json) holds the
legs fixed and rotates all five toe bases on each foot by 25° in
opposite directions. The projected head of `toe1-1` is the hinge.
Its displacement was zero in both directions. The visible boot pairs
still changed, averaging 96.59% and 97.59% IoU against rest across
three views and three cuts. Rotating the whole foot instead left the
ankle fixed, moved the toe landmark 2.65 px and gave 72.78% IoU.
This is sensitivity to a controlled change, separate from fit accuracy.

## Two follow-up checks

These were designed after inspecting errors. The following comparisons
reuse the same clips.

1. **Neighbor retry.** At `push/stroller/left-12/push-08` even the
   best of the final 24 candidates by true foot error missed by
   4.84 px. Reopen frames whose minimum silhouette error exceeds
   1.5 times the clip median. Seed the search with the current and
   adjacent poses, their mean and the old fit. Merge candidates and
   solve the trajectory again. The miss fell to 0.42 px and average
   side IoU on that frame rose from 62.03% to 83.47%. Across Planted
   and Push this gave 0.549 px, zero frames above 4 px, 73.84% pair
   IoU and 69.99% side IoU.
2. **Endpoint check.** At `shadow/traveler/right-77/arc-00` refinement
   swapped the feet. Labeled error went from 0.43 to 19.67 px and
   side IoU fell from 75.26% to zero. Allowing an isolated exchange at
   an endpoint reduced error to 0.32 px and restored 63.95% side IoU.
   Across both replays, removing the guard reduced large errors from
   four to two. The [earlier crossing tests](LEG_IDENTITY.md) also
   showed cases where removing the guard hurt.

## Confirmation on a hop

We froze all eight methods before rendering a [hop](../configs/blender-turn-hop.json)
with one new body, five cameras, 60 frames and 180 layers. Five poses
had both bare feet more than 2 cm above the floor, giving 25 airborne
frames. The pose sequence is scripted. The lowest foot dips 1.24 cm
below zero during preparation.

| Method | Foot px | Airborne foot px | Pair IoU | Side IoU |
|---|---:|---:|---:|---:|
| Original | 0.742 | 0.614 | 74.55% | 69.67% |
| Independent | 0.469 | 0.410 | 76.20% | 71.66% |
| Refined | 0.468 | 0.418 | 76.28% | 71.70% |
| Floor | 0.500 | 0.475 | 76.29% | 71.71% |
| Neighbor retry | 0.455 | 0.418 | 76.30% | 71.65% |

Both IoUs improved with refinement in all five clips. Removing the
endpoint check changed no scores. The retry improved mean joint error
a little, but lost 0.05 points of side IoU. No method had a frame
over 4 px here, so this motion cannot confirm the retry's effect on
large misses. The floor penalty hurt airborne foot accuracy. We keep
the retry, floor and unguarded tracks as benchmark controls.

## Reproduce and inspect

Use the [turn fitter setup](BOOT_TURN.md). The optional extra search
adds rasterization work to turning clips. The fallback for estimated
turns no larger than 8° and default inference are unchanged.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/project_boot_turn.py --refine-feet --leg-occlusion \
  --source neutral/base.png --joints neutral/joints.json \
  --art neutral/boots.png --output tracked poses/*.png
python3 -B scripts/score_foot_refinement.py
python3 -B -m pytest -q
```

The [evaluator](../scripts/score_foot_refinement.py) generates the
[report](benchmarks/foot-refinement.json) and an offline viewer at
`runs/foot-refinement/review.html`. It uses one temporary motion at a
time. Select **glare**, **jumper/left-39**, **boots-mid** and the
second frame for the original failure. Choose **shadow** and **Worst
loss** to see how a nearly correct pair can score zero on side IoU.
The fourth panel shows the neighbor retry. The report calls the
original fit `turn`, local adjustment `fine`, refinement `beam`
and unguarded refinement `linked`.
