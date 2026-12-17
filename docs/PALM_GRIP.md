# Keeping the grip while correcting wrist direction

In the [lookahead study](PALM_LOOKAHEAD.md), a hidden wrist could have
two different orientations after an identical approach. Seeing it
emerge improved direction. The grip sometimes moved farther from the
target, especially on the higher arm path. Keeping the grip estimated
before the first visible difference helped, but locating that cut
required a second clip.

## What one clip can tell us

On the previous 64 hidden body frames, the full fit placed the grip
3.45 pixels too far left on average. Even with the true target available
to choose the best point along the segment between forward and backward
estimates, mean distance could only fall from 4.18 to 2.82 pixels.
A blend cannot fix a shared error perpendicular to that segment.

We tested [six alternatives](../scripts/palm_gripgate.py) on the same
two-way track. Every method receives a single clip. Only the evaluator
uses the matched exit to locate hidden frames. All methods use the
same angle, length, width and shear. The report checks that these
four transform components agree exactly.

- **Lookahead** keeps the original two-way fit.
- **Forward** keeps the forward grip on the shared offline track.
- **Learned blend** scores the two grip candidates separately with
  the same 16-unit network. It uses outline coverage, recent motion,
  review risk and each candidate's disagreement with the fused pose.
  The two softmax weights minimize grip distance over 160 AdamW steps.
- **Current frame** learns the remaining horizontal and vertical
  error using the 1,199 features of the [context model](PALM_CONTEXT.md).
  Its input pose already includes temporal corrections.
- **Grip residual** adds the offset from the fused grip to the
  midpoint of the two guesses, their absolute disagreement and
  motion evidence averaged across playback directions. Reversing the
  clip exchanges the two candidates and preserves this representation.
- **Geometry** omits the body and hand crops and scales down the pose
  and neutral marks. It retains outline coverage and motion evidence.

The last three models use Gaussian kernel ridge regression with the
existing regularization of 0.1 and gain of 0.7. They predict signed
offsets as fractions of the canvas width. The correction may move
outside the segment between the two candidates.

## Training and transfer check

We [trained](../scripts/train_palm_gripgate.py) on frozen lookahead
outputs for 832 previous body frames, using one example per pose
across the two designs. Before refitting on both arm paths we held
each path out in turn. The hidden frames on the held-out path gave
these mean grip errors in pixels.

| Held out | Lookahead | Forward | Learned blend | Current frame | Grip residual | Geometry |
|---|---:|---:|---:|---:|---:|---:|
| Cross | 3.42 | 3.88 | 3.53 | 3.48 | 3.48 | 4.80 |
| High | 4.94 | 3.00 | 4.41 | 4.88 | 4.88 | 5.34 |

The learned blend helped on high and hurt cross. The two models
using crops changed little. We added the geometry control after
seeing this weak transfer and before evaluating the new test.

## New test

The [design](../configs/blender-palm-gripgate.json) specifies four
new body profiles, two cameras, three arm paths and two wrist exits.
Each of 48 clips lasts 15 frames. A sword and an axe share each of
720 body frames, giving 1,440 visible layers. Reach and rise vary the
previous paths and timing. Dip takes a lower path with different
elbow movement. Both exits start with the same approach and reach
zero wrist rotation at frame eight. The wrist then reverses direction
or continues through zero while the arm moves back.

The primary measure is grip distance after the wrist branches and
before the first differing alpha pixel, provided the target directions
differ and the silhouettes eventually separate. We report later
identical silhouettes separately because an earlier frame has already
revealed the exit. Predictions are frozen before target masks are scored.

## Results

The hidden set contains 32 matched pairs of body frames from 30 clips,
each rendered with both designs. These give 64 grip estimates and 128
layers. Counting each layer as an independent trial would overstate
the evidence. The 720 body frames contain 485 distinct alpha masks.
None matched the 6,798 distinct masks checked from previous studies.

| Grip method | Hidden px | Hidden IoU | All px | All IoU | All below 10% |
|---|---:|---:|---:|---:|---:|
| Lookahead | 4.17 | 39.16% | 2.00 | 52.51% | 10 |
| Forward | 3.89 | 40.65% | 2.12 | 52.14% | 13 |
| Learned blend | 3.58 | 40.66% | 1.96 | 53.17% | 9 |
| Current frame | 2.85 | 42.26% | 1.69 | 53.08% | 9 |
| Grip residual | 2.92 | 42.13% | 1.69 | 53.06% | 9 |
| Geometry | 2.69 | 43.07% | 1.67 | 53.40% | 6 |

IoU measures the visible layer. Every method had zero complete misses
and no hidden layers below 10%. Direction error stayed at 3.27° on the
hidden frames and 2.16° across the test. The additional motion features
in grip residual brought no clear gain over the current frame correction.

The best possible blend of the two grip guesses, choosing the closest
point to the target separately for each hidden frame, still missed by
3.12 pixels on average. Geometry came closer than this point on 33 of
64 frames. It reduced the average leftward bias from 2.71 to 0.54 pixels.
This explains why choosing a better playback direction alone falls short.

| Hidden path | Layers | Lookahead px | Geometry px | Lookahead IoU | Geometry IoU |
|---|---:|---:|---:|---:|---:|
| Reach | 64 | 2.85 | 2.38 | 45.12% | 46.21% |
| Rise | 48 | 5.77 | 2.60 | 31.67% | 39.51% |
| Dip | 16 | 4.61 | 4.23 | 37.76% | 41.19% |

Most of the gain came from rise. On the new dip path, only eight
body frames in the frontal view qualified. Across all 480 dip layers
IoU rose from 50.08% to 50.49%. On the 44 layers whose silhouettes
became identical again, IoU rose from 37.96% to 38.93%.

We selected grip residual for the clip command before scoring and
added geometry as an option after comparing the results. Both were
trained and frozen before scoring. The comparisons use one synthetic
rig and two familiar designs. The small dip sample and the earlier
held-out results leave transfer to unfamiliar movement unresolved.

Geometry improved mean IoU on 35 of 48 clips and hurt 13. The worst
clip lost 1.79 percentage points. Among the 64 hidden poses it improved
IoU on 53 and grip distance on 47. Nine poses gained overlap despite
a worse grip and three lost overlap with a better grip. A position
metric alone misses these tradeoffs.

## What else limits IoU?

We [rendered the hidden layers again](../scripts/report_gripgate.py)
after replacing selected predictions with measurements from the rig.
These measurements require target information and are available only
for diagnosis. The starting fit is grip residual. Replacing direction
rotates the axis while retaining its predicted length and the predicted
width and shear in the local frame.

| Supplied measurements | Sword IoU | Axe IoU | Combined IoU |
|---|---:|---:|---:|
| Grip | 43.07% | 51.28% | 47.17% |
| Direction | 49.17% | 52.19% | 50.68% |
| Grip and direction | 56.59% | 57.10% | 56.85% |
| Grip, direction and length | 56.10% | 56.56% | 56.33% |
| Full relative projection | 64.72% | 60.30% | 62.51% |

From 42.13% IoU, fixing direction helped more than fixing the grip.
The difference was larger on the sword. Starting from geometry instead,
fixing only direction raised IoU from 43.07% to 51.33%. The full rig
projection maps the neutral basis to the target, changing width and
shear as well. This gained 6.18 points over exact endpoints. It still
warps a single view of the artwork and uses predicted visibility, so
62.51% is neither a deployable result nor a ceiling on possible IoU.

## Checks and reproduction

On the older 384-pixel replay with 32 layers per style, lookahead,
grip residual and geometry scored 41.33%, 41.38% and 40.89% on flat
inputs, and 48.43%, 48.45% and 49.16% on hard edges. All three had
zero flat misses and two hard-edge misses.

The [frozen report](benchmarks/blender-palm-gripgate.json) includes
the training, prediction and diagnostic hashes, matched windows, scores
and export differences. We checked 360 layers of the first new profile
for each option. Review decisions matched. The maximum absolute transform
difference was 0.004845 for both methods. Grip residual exceeded the
0.001 tolerance on 16 layers and changed four thresholded pixels across
four layers. Geometry exceeded it on 19 layers and changed 18 pixels
across 12 layers. The mean IoU difference in each case was below 0.001
percentage points. The cause of the numerical differences remains open.

Start with the [lookahead outputs](PALM_LOOKAHEAD.md#checks-and-reproduction)
and a fresh `runs/blender-palm-gripgate` directory.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
python3 scripts/train_palm_gripgate.py
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --gripgate-profile "$profile"
done
python3 scripts/measure_gripgate.py
python3 scripts/check_temporal_palm.py --grip-residual
python3 scripts/check_temporal_palm.py --geometry
python3 scripts/review_arm.py --grip-residual
python3 scripts/review_arm.py --geometry
python3 scripts/report_gripgate.py
python3 -m pytest -q
```

Open `geometry-hidden.html` or `geometry.html` in the run directory to
compare geometry with lookahead. The corresponding grip residual views
are `hidden.html` and `review.html`. The [clip command](../scripts/fit_temporal_palm.py)
takes `--style flat --method geometry` or `--style flat --method grip_residual`
for one uninterrupted clip. The default remains unchanged.
