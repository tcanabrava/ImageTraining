# What motion tells us about a grip

The [slowdown study](PALM_RESTART.md) found three curved frames where
extending the last reliable step improved overlap while moving the grip
farther from its target. We tested the first slow step as a warning,
then trained a model to correct the remaining position and direction
errors. Two paths got worse. A second experiment changes just the wrist
to find out why.

Both studies use Blender, a single rig, four new body profiles per
study, three views and six seven-frame clips per view. The input is an
ordered sequence of flat silhouettes on a 576-pixel canvas with two
marks on a neutral reference. We save predictions and their hash before
scoring against rendered targets. Each study has 72 clips and 504 body
frames. Two familiar designs share each pose, giving 1,008 visible
equipment layers. We report mean visible mask IoU, zero overlap, IoU
below 10% (including zeros), grip distance in pixels and absolute
projected direction error in degrees. The layers are correlated.

## Can a direction check prevent bad extrapolation?

The first study uses four quadratic joint trajectories and two linear
controls. Linear interpolation in joint space can still give a curved
screen path. Reach and lift share their start, endpoint and timing,
as do drift and sweep. That accounts for 24 repeated starting frames.
The 480 distinct test body alphas had no exact match in the earlier
studies checked. See the [design](../configs/blender-palm-bend.json)
and [complete results](benchmarks/blender-palm-bend.json).

The primary measure was grip error on the four quadratic paths. On the
previous study, one poorly located first slow step suggested a 35° turn
on a path with almost no turn. So we tested three rules on frames
changed by the cap.

- `first` returns to bounded pace if the first slow displacement turns
  at least 10° from the approach.
- `consistent` requires a turn of at least 10° between the two preceding
  displacements, a first slow turn in the same direction and a review
  score below 1.35 on that slow frame.
- `arc` uses that same check and rotates the extrapolated displacement by
  the turn estimated from the two approach chords and silhouette travel.

| Method | Curved grip | Curved IoU | Overall IoU | Zero | Below 10% | Overall grip | Angle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bounded pace | 2.103 | 43.16% | 46.18% | 0 | 51 | 2.11 | 3.86° |
| Cap | 2.582 | 42.62% | 46.21% | 0 | 47 | 2.30 | 3.98° |
| First step | 2.350 | 42.57% | 46.18% | 0 | 52 | 2.15 | 3.87° |
| Consistent turn | 2.216 | 43.17% | 46.57% | 0 | 39 | 2.06 | 3.87° |
| Arc | 2.219 | 43.28% | 46.65% | 0 | 35 | 2.06 | 3.87° |
| History on four older studies | 2.776 | 44.80% | 48.70% | 0 | 41 | 2.20 | 3.42° |
| Current frame features | 1.530 | 49.40% | 52.21% | 0 | 24 | 1.28 | 3.33° |
| History on six studies | 1.484 | 50.56% | 54.85% | 0 | 12 | 1.24 | 2.75° |
| History grip only | 1.484 | 44.88% | 48.51% | 0 | 30 | 1.24 | 3.98° |
| History axis only | 2.582 | 45.80% | 50.85% | 1 | 42 | 2.30 | 2.75° |

None of the three guards beat bounded pace on curved grip distance.
The first guard also increased the count below 10%. The axis-only
control changes both direction and projected length. It created a
complete miss. Correcting grip and axis together gave the best result.

### How much did history add?

We trained on 1,842 earlier body frames from pause, bidirectional,
pace, bounded, restart (short prefix) and cap, using one example per
body frame. The labels are the remaining normalized grip displacement,
signed angle and log length ratio after the capped fit. Three Gaussian
kernel ridge regressions learn separate feature scales, regularization
and gain. Each of 100 tuning steps holds out one whole study and
samples from the others. We then fit on all included frames.

The current-frame control has 1,199 features covering the estimated
pose, neutral marks, body, hand, forearm and rotated hand crop.
[History](../scripts/palm_history.py) adds the last three changes in
normalized grip and unit direction, plus 324 signed alpha differences
from an 18 by 18 window spanning 30% of the canvas. We center both
crops on the current estimate and repeat the first observation at
clip boundaries. The additional features look backward. Both models
still use an offline tracker that sees the clip.

**The matched comparison is 52.21% to 54.85%.** History helped 55 of
72 clips versus the current-frame control and halved the count below
10%. Much of the gain over cap was already available from the current
pose and image. Removing restart and cap from training left 1,254
examples and reduced IoU to 48.70%. That changes both motion coverage
and training size.

Compared with cap, history raised all 47 low layers to at least 10%,
but 12 others fell below it. Only two of the 12 affected frames
triggered review. Grip improved on 365 of 504 frames. On 46 frames
overlap rose while grip got worse, including five where the error
increased by more than two pixels.

| Path | Cap IoU | History IoU | Cap angle | History angle |
|---|---:|---:|---:|---:|
| Reach | 55.28% | 64.61% | 1.85° | 0.69° |
| Drift | 51.49% | 62.27% | 3.39° | 1.21° |
| Lift | 41.95% | 55.01% | 5.46° | 1.51° |
| Arc | 42.27% | 66.51% | 5.07° | 0.72° |
| Sweep | 45.35% | 42.71% | 3.68° | 5.31° |
| Curl | 40.90% | 38.01% | 4.45° | 7.05° |

Sweep and curl improved in grip but lost in direction. Their wrist
parameters turn the opposite way from lift and arc. The arm paths
also differ, so this alone cannot isolate a wrist effect.

## Can the fitter distinguish opposite turns?

We rendered [opposite wrist examples](../configs/blender-palm-counterturn.json)
for lift, sweep and curl. Each refit adds 504 training rows to the
same 1,842 original examples. We hold all additions out together during
tuning, keeping both members of every pair on the same side of a split.

- `broad` adds all six trajectories from the first study.
- `repeat` adds the original 252 lift, sweep and curl frames twice.
- `paired` adds those 252 frames once and their 252 opposite turns.

This spends the first test as training data. The [new test](../configs/blender-palm-wristpair.json)
uses three new paths, each rendered twice. Only the sign of the right
wrist parameter changes, including at the quadratic control point.
The code checks timing, views, body profiles and other joints. A starts
with a negative wrist parameter and B with a positive one. The primary
measure is mean absolute direction error across the 672 curved layers.
See the [full paired results](benchmarks/blender-palm-wristpair.json).

| Method | Curved angle | All angles | Grip | IoU | Zero | Below 10% | A angle | B angle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cap | 4.63° | 3.82° | 1.98 | 47.29% | 0 | 49 | 3.80° | 3.85° |
| History | 4.49° | 3.39° | 1.04 | 51.15% | 0 | 31 | 1.56° | 5.21° |
| Broad | 3.58° | 2.77° | 0.80 | 54.65% | 0 | 4 | 2.73° | 2.81° |
| Repeat | 3.70° | 2.86° | 0.86 | 53.95% | 0 | 8 | 2.85° | 2.86° |
| Paired | 2.55° | 2.15° | 0.75 | 57.16% | 0 | 0 | 1.66° | 2.64° |

**Pairing improved direction even at equal training size.** Compared
with broad training, pairing gained 2.51 points of overall IoU and
reduced curved angle error by 1.03°. Compared with history, pairing
improved 49 clips and hurt 23. The hardest sign improved by 2.57°,
while the easier sign lost 0.10°. Linear controls fell from 62.49% to
61.72% IoU. The worst remaining layer scored 10.37%, barely clearing
the threshold. There were still 36 layers below 20%. The original
reviewer flagged 99 of 504 frames.

### What distinguishes the two wrists?

For each of 252 matched body frames we measured the signed angular
change from A to B in screen space. The mean absolute change was
10.72° on the rig. History predicted 4.81° and paired predicted 7.53°.
The mean absolute error of the signed change, wrapped at 180°, fell
from 6.24° to 3.67°. Paired recovered the sign on 242 of 252 pairs.
This measures the difference between two predictions. The table above
measures the error of each individual direction.

The test contained 472 distinct body alphas. None matched earlier
studies or the extra training renders. **32 pairs had byte-identical
body alphas** with the same neutral reference. Every match came at
the end of a clip, with different earlier silhouettes. Each body
contributed three final frames of diagonal cross, two each of diagonal
high and wide, and the final frame of frontal cross.

The two target directions on these indistinguishable frames differed
by 10.58° on average. By the triangle inequality, a single prediction
shared by each pair must average at least 5.29° absolute error over
these 64 poses. The paired clip model reached 4.62°, and broad training
did slightly better at 4.57°. Paired still underestimated the turn,
predicting just 3.04° of separation on average.

As a diagnostic after scoring, we held the paired model and current
capped poses fixed. We swapped selected features of each identical
pair, reproduced the original transforms before the swap, then
remeasured absolute direction error.

| Features exchanged between A and B | Direction error |
|---|---:|
| None | 4.617° |
| Outline difference | 4.624° |
| Three changes of grip | 4.662° |
| Three changes of direction | 6.615° |
| Both pose histories | 6.697° |
| Both pose histories and outline difference | 6.697° |

The direction history carried useful information through these short
hidden endings. The swap can produce inconsistent features and the
upstream tracker also uses neighboring frames. This test measures
sensitivity of the fitted model. It cannot establish how a model
trained without those features would perform.

## Transfer and export checks

On the older 384-pixel replay each style has only 32 layers. Both new
methods lost overlap against cap. We keep them optional.

| Method | Flat IoU | Flat zeros | Hard-edge IoU | Hard-edge zeros |
|---|---:|---:|---:|---:|
| Cap | 43.34% | 1 | 49.69% | 2 |
| History | 36.81% | 0 | 48.18% | 2 |
| Paired | 35.74% | 0 | 47.70% | 2 |

The clip command exported 252 layers per study on the first profile,
covering every view, motion and design. Both checks reproduced review
decisions and zero complete misses. **Both exceeded the 0.001 transform
tolerance.** Five history exports exceeded it, with a maximum absolute
component difference of 0.002161. Twelve paired exports exceeded it,
with a maximum of 0.002523. Rerendering the frozen poses found two
thresholded pixels changed across two history layers and ten across
nine paired layers. Mean IoU differed by less than 0.001 percentage
points in each check. The reports list each discrepancy.

These tests cover related synthetic motions. They do not establish
transfer to unrelated poses, new rigs or hand-drawn art. A follow-up
should vary the duration of identical endings, include reversals while
the hand is hidden and hold out another motion family.

## Reproduction

Start from the [slowdown study outputs](PALM_RESTART.md#reproduction).
Run from the root with fresh output directories for bend, counterturn
and wristpair. Training refuses to replace a frozen model.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
python3 scripts/train_palm_history.py
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --bend-profile "$profile"
done
python3 scripts/measure_bend.py
python3 scripts/check_temporal_palm.py --history
python3 scripts/review_arm.py --history
python3 scripts/report_bend.py bend
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --counterturn-profile "$profile"
done
python3 scripts/train_wristpair.py
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --wristpair-profile "$profile"
done
python3 scripts/measure_wristpair.py
python3 scripts/check_temporal_palm.py --paired
python3 scripts/review_arm.py --paired
python3 scripts/report_bend.py wristpair
python3 -m pytest -q
```

Open `runs/blender-palm-bend/review.html` and
`runs/blender-palm-wristpair/review.html` to inspect the paired masks.
Use `--style flat` with `--method history` or `--method paired` on the
[clip fitter](../scripts/fit_temporal_palm.py). The review score still
describes the fit before temporal correction. The motion repair flag
records changes by the capped pass before learned correction.
