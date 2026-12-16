# Does seeing the wrist reappear resolve a hidden turn?

The [paired wrist study](PALM_HISTORY.md) found 32 pairs of identical
body silhouettes with different correct directions. All came at the
end of a clip. We now move the ambiguity into the middle, keep the
approach fixed and change how the wrist emerges.

## Design

The [new clips](../configs/blender-palm-lookahead.json) use four new
body profiles, two cameras, two arm paths and all four combinations
of wrist motion on entry and exit. Each clip has 13 frames. The arm
moves out and back with slightly different timing. The wrist reaches
zero at the midpoint. The last two letters of each clip name identify
the entry and exit curves. Matching letters mean the wrist reverses
direction at the midpoint. Different letters mean it continues through
zero. Both cases include the arm turning back.

For each body, view, arm path and entry, compare exits A and B. Find
the first pixel difference in the two body alpha sequences. The primary
test uses frames after the common midpoint and before that difference.
Both the current image and every earlier image must be identical.
We check that the projected target directions differ. Only the evaluator
uses the matched pair to locate the cut. The fitter sees a single clip.

The primary measure is mean absolute direction error on those hidden
frames. We also measure grip distance, visible IoU, zero overlap and
overlap below 10%, including zeros. Two familiar designs share a body
pose, so the 1,664 layers represent 832 body frames across 64 clips.
The controlled branches also repeat images and some poses.

## Fitter and controls

The [new pass](../scripts/palm_lookahead.py) starts from the shared
offline track. It runs bounded pace, capped continuation and the
paired wrist correction once in each playback direction. Reversing
the second result restores the frame order. The upstream track can
use the whole available clip even for the forward correction.

A shared 16-unit network scores each direction. It sees outline coverage
at three radii around the grip, review risk, disagreement between fits
and motion over one, two and three frames. The two scores compete
separately for grip, direction and projected length. We interpolate the
grip linearly, take the shorter angular path and interpolate log length.
The same scorer handles either playback order.

We trained only this scorer. The previous wrist study supplies 504
body frames across 72 clips. Each approach appears alone and with the
last six frames of either exit played back toward the start, excluding
the duplicated turn frame. That gives 216 sequences and 2,376 frame
occurrences. Splicing opposite turns can produce abrupt changes.
The new evaluation clips use explicitly rendered wrist trajectories.
The loss combines grip distance in pixels, absolute wrapped angular
error in radians times 35 and absolute log length error times 25.
Training uses 220 AdamW steps and a fixed seed.

- `short` and `cut` see only the shared prefix, ending immediately before
  the first distinguishing frame. Each pair gets the same prediction.
  Short uses the forward correction and cut uses learned fusion.
- `paired` and `backward` use the full track and one direction each.
- `equal` uses both directions with equal weights for all components.
- `lookahead` uses both directions and the learned weights.
- Separate runs give the fusion model one, two or three frames from
  the distinguishing suffix. The tracker restarts for each window.

## Results on hidden frames

The first nine frames of each matched diagonal pair were byte-identical
in alpha. The two wrist directions separated on the rig before the
silhouettes diverged in frame ten. That left frames eight and nine
(zero-based phases 7 and 8) for the primary test. The frontal pairs
differed immediately after the midpoint. The 32 matched frame pairs
give 64 body frames and 128 equipment layers. No method had a layer
below 10% in this subset.

| Available input and correction | Angle error | Grip error | Visible IoU |
|---|---:|---:|---:|
| Prefix, forward | 6.29° | 3.32 px | 34.25% |
| Prefix, fusion | 6.63° | 3.34 px | 33.25% |
| One more frame, fusion | 5.99° | 3.48 px | 34.66% |
| Two more frames, fusion | 5.39° | 3.87 px | 35.79% |
| Three more frames, fusion | 4.21° | 4.19 px | 34.89% |
| Full clip, fusion | 4.20° | 4.18 px | 34.98% |
| Full clip, forward | 6.19° | 3.44 px | 33.99% |
| Full clip, backward | 4.22° | 4.43 px | 33.86% |
| Full clip, equal weights | 4.91° | 3.82 px | 35.48% |

**The later frames carry information missing from the entire prefix.**
The true projected angles differed by 9.47° on average. A prediction
shared by both exits must average at least half that distance (4.73°)
in absolute error. Fusion with three or four more frames beat this
bound. The backward pass alone reached 4.22°. Simply letting the
upstream tracker see the rest of the clip changed forward error from
6.29° to 6.19°.

The full forward pass predicted the correct sign of the difference
between exits on 16 of 32 pairs. The backward pass did so on 30,
and fusion on 28. Fusion predicted only 3.27° of separation on average.
Reversing and continuing turns both averaged 4.20° absolute direction
error with fusion. These conditions share the same exit paths and
need to be interpreted together.

**Position and direction need different treatment.** Fusion with
the complete clip improved overlap on 38 of the 64 hidden body frames
compared with the prefix. On the cross path IoU rose from 30.16% to
38.25%. On the high path it fell from 36.34% to 31.72%, even though
angle error fell from 5.81° to 4.90°. Grip error on high rose from
3.15 to 4.94 pixels. Fusion gave the backward grip about 86% of the
weight on the hidden high frames.

### Component swaps after scoring

We [rerendered the hidden frames](../scripts/probe_palm_lookahead.py)
with components exchanged between the frozen estimates. This is an
exploratory diagnostic chosen after seeing the grip regression.

| Change to the prefix fit | Visible IoU |
|---|---:|
| None | 33.25% |
| Replace only grip with full fusion | 32.13% |
| Replace only angle with full fusion | 37.82% |
| Keep prefix grip and take everything else from full fusion | 38.14% |
| Use full forward grip and the rest from full fusion | 37.57% |
| Use average grip and the rest from full fusion | 36.14% |
| Replace the entire pose with full fusion | 34.98% |

The prefix cut is known from comparing the two exits. A single clip
does not supply this boundary. The 38.14% result is a diagnostic of
where the error comes from. It is not a deployable selection rule.

## Results across complete clips

| Correction | Angle error | Grip error | Visible IoU | Zero | Below 10% |
|---|---:|---:|---:|---:|---:|
| Forward | 2.68° | 1.51 px | 52.29% | 0 | 10 |
| Backward | 2.77° | 1.41 px | 52.34% | 0 | 2 |
| Equal weights | 2.57° | 1.32 px | 52.33% | 0 | 0 |
| Learned fusion | 1.94° | 1.32 px | 56.31% | 0 | 0 |

Learned fusion improved 60 clips over forward correction and hurt four.
The largest clip loss was 0.93 percentage points. The worst individual
body frame lost 20.43 points. The lowest remaining layer IoU was 10.89%.
There were 250 review flags on 832 frames. Equal weighting also cleared
the 10% threshold on every layer. Fusion improved 57 clips over equal
weighting and hurt seven.

On the older 384-pixel replay the forward and fused methods both had
zero misses on flat bodies and two on hard edges. Flat IoU rose from
35.74% to 41.33% and hard-edge IoU from 47.70% to 48.43%. The older
cap method scored 43.34% and 49.69% respectively, with one flat miss.
There are only 32 layers per style. The main test uses one synthetic
rig, familiar designs and two related arm paths. These observations
cannot establish performance on independent hand-drawn animations.

## Checks and reproduction

The [benchmark](benchmarks/blender-palm-lookahead.json) records model
and prediction hashes, matched pairs, method comparisons, weights
and component swaps. The 832 body frames contained 369 distinct
alphas. None matched the 6,429 distinct alphas in the prior studies
checked. We saved the full and matched predictions before evaluating
their masks. Each additional window and the component swaps have
their own frozen predictions.

The clip command exported 416 layers on the first body profile. It
reproduced the review decisions, thresholded masks and visible IoU
exactly. Two exports exceeded the 0.001 transform tolerance. The
maximum absolute component difference was 0.002066.

Start from the [paired study outputs](PALM_HISTORY.md#reproduction),
including its flat input images, with a fresh lookahead directory.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
python3 scripts/train_palm_lookahead.py
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --lookahead-profile "$profile"
done
python3 scripts/measure_lookahead.py
python3 scripts/measure_lookahead.py --horizons
python3 scripts/probe_palm_lookahead.py
python3 scripts/check_temporal_palm.py --lookahead
python3 scripts/review_arm.py --lookahead
python3 scripts/review_arm.py --hidden
python3 scripts/report_lookahead.py
python3 -m pytest -q
```

Open `runs/blender-palm-lookahead/hidden.html` to compare the same
hidden frames with and without the later images. The full comparison
of forward and fused predictions is in `runs/blender-palm-lookahead/review.html`.
The [clip fitter](../scripts/fit_temporal_palm.py) accepts
`--style flat --method lookahead` on an uninterrupted clip. The default
is unchanged. Review scores still precede the motion passes, and the
motion repair flag covers repairs in either direction before fusion.
