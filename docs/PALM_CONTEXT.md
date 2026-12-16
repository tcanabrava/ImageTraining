# Which image regions help correct a palm fit?

**Learning how to compare poses improved overlap. Separate corrections
for grip and direction gave no clear advantage over one shared model.**
The shared model reached 47.74% visible IoU on the new clips. All six
variants completely missed the same three frames across two designs.

## Results on 1,152 new layers

| Correction | Visible IoU | Zero | Below 10% | Grip | Direction |
|---|---:|---:|---:|---:|---:|
| Previous model | 45.47% | 6 | 59 | 2.58 px | 3.89° |
| Previous settings with more data | 46.50% | 6 | 48 | 2.46 px | 3.68° |
| Learned shared model | 47.74% | 6 | 45 | 2.42 px | 3.23° |
| Separate corrections with original crops | 47.41% | 6 | 45 | 2.42 px | 3.33° |
| Separate corrections with extra crops | 47.52% | 6 | 47 | 2.40 px | 3.30° |
| Also correct width and shear | 47.75% | 6 | 46 | 2.40 px | 3.30° |

Adding 576 training frames accounted for 1.03 points of the gain and
11 fewer low-overlap layers. Learning one shared similarity measure with
the new crops added 1.24 points over that refit. The separate model had
the smallest mean grip error. Adding width and shear to that model gave
only 0.01 points more overlap than the shared model.

The separate model improved 68 of 96 clips over the previous model. It
lifted 23 layers above the 10% threshold and pushed 11 below it. On
linear paths it improved IoU from 48.24% to 51.98% and reduced low
overlaps from 38 to 22. On quadratic paths it moved from 42.70% to
43.07% while low overlaps **increased from 21 to 25**. The loop motion
alone accounted for 24 of those 25. All 576 new alpha images were
distinct and none matched a training silhouette exactly.

We checked 288 PNGs per method on the first new profile. The largest
absolute transform difference between the clip command and the batched
benchmark was 0.000634 for `shared` and 0.002265 for `context`. The latter
exceeded the earlier 0.001 tolerance. Comparing thresholded masks showed
one differing pixel on each of two shared and three separate-model layers.
Both methods reproduced their benchmark miss counts. The difference in
mean overlap was below 0.0002 percentage points for each.

## What happened at the pause

Every zero came from the fifth frame of a front-facing stall. The
silhouette changed much less than on the previous step, yet three
predicted grips jumped far enough to miss both layers. The existing
reviewer flagged only one of those frames. Using the previous correction
on all flagged frames still gave six misses and reduced IoU to 46.90%.

The [forecast replay](../scripts/check_context.py) isolates the effect
of letting a curve forecast override the image estimate. On the 62
affected layers the forecast averaged 23.84% versus 33.81% for the
image estimate. Removing the forecast retrospectively raised overall
IoU to 48.06%, with four misses and 47 low overlaps.

We then [tested a slowdown rule](../scripts/measure_pause.py). After two
substantial steps in similar directions, it checks whether the sum of
absolute alpha changes falls below 35% of the preceding two-step average.
When the predicted grip still jumps, it scales the previous displacement
and turn by the change ratio. It reverses the sign if the new silhouette
is closer to the one two frames earlier. The rule acts once, then waits
for two more steps. On the clips that inspired it, the rule changed 12
layers, rescued all six misses above 10% and raised IoU to 47.74%.
This is a retrospective result.

### Separate test on 324 new layers

We froze the rule before scoring a [targeted challenge](benchmarks/blender-palm-pause.json)
with three new profiles, three views and three kinds of slowdown. The
162 body frames shared no exact alpha matches with training. The motion
mix differs from the main test, so compare methods within each table.

| Method | Visible IoU | Zero | Below 10% | Grip | Direction |
|---|---:|---:|---:|---:|---:|
| Separate corrections with forecasts | 52.57% | 8 | 24 | 2.90 px | 3.08° |
| Same corrections without forecasts | 52.61% | 6 | 24 | 2.69 px | 2.99° |
| Forecasts plus slowdown rule | 52.82% | 4 | 19 | 2.46 px | 2.81° |

The rule helped seven frames and hurt three. It recovered four missed
layers, three to at least 10%, and introduced no new zeros. One reversal
exposed a serious failure. The previous grip was already wrong and
propagating it cost 52.20 IoU points averaged over both designs on the
next frame. The slowdown rule remains an offline experiment.

## What changes in the fitter

The [earlier correction](PALM_RESIDUAL.md) looks for examples with a similar
outline, pose and pair of neutral marks. Its Gaussian kernel uses the same
distances for every error. A difference in predicted angle reduces an
example's influence equally for position, direction and length.

The [new model](../scripts/palm_context.py) learns how to measure similarity
separately for those three corrections. It also reads a wider crop spanning
30% of the canvas around the grip and a close crop spanning 9% rotated to
the predicted direction. The wide crop can reveal a forearm when the hand
lies entirely inside the body outline. Rotation puts hand contours into
a common coordinate system.

We used the five earlier flat studies, including the previous test set, as
training data. At each optimization step we held out one study, solved
kernel ridge regression on 512 random frames from the others, and measured
error on 192 frames of the held-out study. Gradients through that solve
adjusted the ten feature scales, regularization and correction strength.
We averaged the last 30 of 100 steps in log space and refit the regressions
on all 2,820 body frames. The targets were grip displacement as a fraction
of canvas width, signed angle in radians and log projected length ratio.

The learned model applies about 92% of the predicted grip change, 86% of
the turn and 75% of the log length change. The training objective weights
the three absolute errors by 200, 14 and 15 respectively, using Euclidean
distance for the grip. We chose these weights to put typical errors on
comparable scales.

## Comparison design

The [new set](../configs/blender-palm-context.json) uses four profiles,
four cameras and six motions. Each clip has six frames and two item layers
per frame. Reach, stall and high interpolate joint parameters between two
poses. Loop, lift and recoil follow quadratic curves through joint space.
Stall nearly stops before the last frame. Recoil reverses. These are
synthetic flat silhouettes using the same rig and two familiar designs.
The 1,152 layers share 576 character frames and 96 clips.

The [benchmark](benchmarks/blender-palm-context.json) compares predictions
frozen before scoring. Every variant receives the same blended pose,
short motion forecasts and visibility processing.

- `residual` uses the frozen 2,244-frame model.
- `refit` uses the same fixed settings with all 2,820 training frames.
- `shared` learns one similarity measure and gain for all three errors.
- `original_crops` learns separate corrections using the earlier inputs.
- `context` learns separate corrections with both additional crops.
- `shape` is a secondary offline test. It adds shear and signed width
  corrections to `context` using the fixed kernel from `refit`. Its
  training targets come from the projected rig axes and a nominal
  thickness-to-width ratio of 0.21.

## Older 384-pixel replay

The optional method raised flat IoU from 42.75% to 43.34% and hard-edge
IoU from 48.91% to 49.14%. Each style has only 32 layers. Both had zero
complete misses with the earlier correction and one with the new method.
The two new misses previously scored 0.40% and 0.29%. Both were flagged
for review. Counts below 10% rose from two to three on flat and stayed
at three on hard edges.

The shared model reached 42.38% on flat and 48.74% on hard edges, with
one and two misses respectively. Both learned methods remain optional.

## Reproduction

Start with the outputs from the [residual study](PALM_RESIDUAL.md#reproduction).
Run from the root with a fresh `runs/blender-palm-context` directory.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
python3 scripts/measure_context.py develop
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --context-profile "$profile"
done
python3 scripts/measure_context.py confirm
python3 scripts/check_temporal_palm.py --context
python3 scripts/check_temporal_palm.py --shared
python3 scripts/check_context.py
python3 scripts/report_context.py
python3 scripts/review_arm.py --context
for profile in 0 1 2; do
    sh scripts/blender_palm.sh --pause-profile "$profile"
done
python3 scripts/measure_pause.py
python3 scripts/report_pause.py
python3 -m pytest -q
```

Use `--style flat --method shared` or `--style flat --method context` with the
[clip command](../scripts/fit_temporal_palm.py). Open
`runs/blender-palm-context/review.html` for the paired masks sorted by
frame, review priority or change in overlap.
