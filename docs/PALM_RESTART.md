# Does seeing a restart fix the preceding slowdown?

## Matched clips

The [previous timing study](BIDIRECTIONAL_PALM.md) left eight complete
misses. They occurred on six body frames, all near the end of a slowdown.
We tested two explanations. The tracker might recover the earlier pose
if it could see the hand move again. Alternatively, the last reliable
approach might already contain enough information to carry the grip
through the slowdown.

The [new set](../configs/blender-palm-restart.json) contains 48 clips
from four profiles, three cameras and four motions. Each clip has ten
frames. The first seven end with three slow steps. The remaining three
continue the motion on two straight paths and one curve, or reverse
direction on a fourth path. Each pair of conditions uses exactly the
same first seven images. We score only these 336 body frames with two
familiar designs each, for 672 layers per condition.

The [experiment](../scripts/measure_restart.py) keeps image batches
identical. A cut after frame seven isolates the short tracker's path
selection and motion features. The long tracker sees all ten frames.
We cross the two sets of direct estimates with two ways of running the
[bounded pace correction](../scripts/measure_bounded.py).

- **Short** uses the first seven frames throughout.
- **Correction only** keeps the seven short estimates and appends the
  last three long estimates for the correction pass.
- **Tracker only** uses the first seven long estimates and gives the
  correction pass no later frames.
- **Both** uses the full clip throughout, scoring the same seven frames.

We froze all poses before rendering the predictions for scoring. We
also saved the direct estimates on the continuation for a diagnostic.
We counted a later pose as accurate if the grip was within four pixels
and the direction within five degrees of the rig. The fitter never
receives this information.

## An alternative when the clip ends

On the earlier test, the first short step on one missed frame was
about 41% of the preceding pace. The earlier rule stopped at 40% and
considered only two short steps. In another clip a bad grip carried
over from a nearby frame could make the prediction much worse.

The [new pass](../scripts/palm_coast.py) starts from bounded pace.
It looks for two comparable steps of silhouette change with consistent
grip motion, followed by at least two steps no larger than half the
last large step. It requires the last two approach poses to have review
scores at most 1.1. These scores rank risk and have no probability
interpretation. We chose the cutoffs using the earlier study.

Each slow step contributes the sum of absolute alpha changes divided
by that sum on the last large step. We scale the last grip displacement
by cumulative progress and stop after three steps, one full stride of
progress or a direction reversal, whichever comes first. The model
always starts from the original approach pose. It replaces a fit only
when its review score is at least 1.35 and the proposed displacement
from the bounded estimate is between 2% and 9% of canvas width.

The main variant carries half of the previous angular velocity per
unit of progress. It preserves the target frame's projected length,
width and shear. Controls retain the bounded direction or carry the
full angular velocity. On a replay of the 672 earlier layers, the
half-turn variant changed nine body frames, raised mean IoU from
52.06% to 53.28% and recovered all eight misses to at least 10% IoU.
This replay was part of development.

## Results on 672 new layers

[Benchmark and paired comparisons](benchmarks/blender-palm-restart.json).
Zero means no visible overlap. Below 10% includes zeros. Grip and angle
are mean errors in pixels and degrees at 576 × 576 pixels.

| Tracker and correction | Visible IoU | Zero | Below 10% | Grip | Angle |
|---|---:|---:|---:|---:|---:|
| Short, direct estimate | 48.32% | 17 | 62 | 3.19 | 3.70° |
| Long, direct estimate | 48.05% | 17 | 67 | 3.27 | 3.64° |
| Short, bounded pace | 48.80% | 6 | 47 | 2.60 | 3.33° |
| Give the correction later frames | 48.59% | 4 | 53 | 2.70 | 3.36° |
| Give the tracker later frames | 48.49% | 7 | 52 | 2.70 | 3.30° |
| Give both later frames | 48.38% | 4 | 52 | 2.68 | 3.23° |
| Short, continue grip alone | 49.34% | 2 | 31 | 2.19 | 3.33° |
| Short, continue grip and full turn | 49.30% | 2 | 33 | 2.19 | 3.41° |
| Short, continue grip and half the turn | **49.92%** | **2** | **30** | **2.19** | 3.14° |
| Long, continue grip and half the turn | 49.55% | 2 | 35 | 2.36 | 3.07° |

**Seeing the restart reduced complete misses but hurt mean overlap.**
With both stages using the later frames, two misses gained overlap,
only one to at least 10%. Thirteen layers reached that threshold and
18 fell below it. On the final three shared frames alone, mean IoU
fell from 32.86% to 31.90%. Holding the seven direct estimates fixed
and giving the correction the extra frames recovered two zeros, both
still below 10%, and pushed six more layers below 10%.

Only 67 of 144 later estimates met both accuracy limits. In 28 clips
with at least one such pose, letting both stages see later frames
added 0.44 points on average. In the other 20 it cost 1.60 points.
This split uses ground truth after scoring. Path and camera affect
which clips land in each group, so this association cannot establish
a causal effect of pose accuracy.

**Continuing from the approach helped on short clips.** Compared with
short bounded pace, the half-turn rule changed 12 of 336 frames. Ten
improved and two got worse. It moved 17 layers to at least 10%,
including all four recovered zeros, and pushed none below. On the
final three shared frames, IoU rose from 32.86% to 35.49%. Position
alone gave 34.14%. Continuing the entire turn overestimated rotation
on some paths and yielded 34.03%.

| Path | Short bounded | Long bounded | Short half turn | Long half turn |
|---|---:|---:|---:|---:|
| Ease | 49.95% | 48.30% | 51.19% | 50.79% |
| Drift | 51.85% | 50.42% | 52.79% | 51.37% |
| Backstep | 50.60% | 51.67% | 53.06% | 53.03% |
| Arc | 42.78% | 43.14% | 42.65% | 43.02% |

The largest loss under the short half-turn rule was 8.88 points
averaged across both designs on `fresh-3/near/arc-6`. The grip was
already within 2.42 pixels. The straight extrapolation increased its
error to 11.53 pixels. The unchanged reviewer flagged 105 body frames,
including the only one with a remaining miss, and caught 12 of 22
frames with a layer below 10%.

## What happens just past the distance limit?

Both remaining zeros were on `fresh-2/near/drift-6`. The fitted grip
was 38.09 pixels from its target. The last three steps together changed
the silhouette by 1.061 times the preceding stride. The rule stopped
at one and left the bad prediction untouched. We tried clamping progress
to one while retaining all other checks. On replay this changed four
frames and recovered both misses above 10%. Mean IoU reached 50.25%
with 26 layers below 10%. This result is retrospective.

We then froze predictions for a [separate set](../configs/blender-palm-cap.json)
of four fresh profiles, three views and three slowdowns, one curved.
The [second benchmark](benchmarks/blender-palm-cap.json) has 36 clips
and 504 layers. Each ends at the slowdown.

| Method | Visible IoU | Zero | Below 10% | Grip | Angle |
|---|---:|---:|---:|---:|---:|
| Bounded pace | 47.62% | 5 | 48 | 2.78 | 3.54° |
| Stop at one stride | 48.39% | 3 | 40 | 2.45 | 3.30° |
| Cap at one stride | **49.79%** | **0** | **26** | **2.13** | **3.08°** |

Compared with bounded pace, the capped method improved 16 body frames,
hurt one and left 235 unchanged. It lifted 23 layers to at least 10%,
including all five misses, and pushed one below. The minimum IoU was
1.95%. The reviewer flagged 70 of 252 frames and caught only six of
the 22 with at least one layer below 10%.

**On the curved path, overlap hid worse placement.** The three affected
body frames had mean grip error of 5.43 pixels before correction and
15.85 afterwards. Direction error rose from 10.16° to 14.11°. Mean
visible IoU nevertheless rose from 16.21% to 19.73% across their six
layers. Two frames improved in overlap. The third, `fresh-3/front/arc-6`,
lost 8.85 points. All three grips moved farther from the target.
A useful next control is to check the direction of the first slow
displacement before extending a straight path.

## Checks and limitations

Both tests use the same synthetic rig, 576-pixel flat body silhouettes
and familiar designs. The 480 body silhouettes in the first test
(including the continuation) and the 252 in the second were all distinct
and had no exact matches in the preceding studies used for development.
The layers share body frames and the paths repeat across views. These
tests emphasize gradual slowdowns and do not establish accuracy on
unrelated drawings or arbitrary motions.

We ran the clip command on the first profile in each study. For the
first study we supplied just the seven prefix files. Maximum absolute
transform differences were 0.000759 for 168 `coast` layers and 0.000765
for 126 `cap` layers, both within 0.001. Each comparison found a
single thresholded pixel difference and reproduced the miss count.
On the older 384-pixel replay both methods matched bounded pace at
43.34% with one miss on flat bodies and 49.69% with two misses on
hard edges. Each style has only 32 layers.

## Reproduction

Start from the [bounded pace outputs](BIDIRECTIONAL_PALM.md#reproduction).
Run from the root with fresh output directories for the two studies.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --restart-profile "$profile"
done
python3 scripts/report_restart.py replay
python3 scripts/measure_restart.py
python3 scripts/check_temporal_palm.py --coast
python3 scripts/review_arm.py --coast
python3 scripts/report_restart.py report
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --cap-profile "$profile"
done
python3 scripts/measure_cap.py
python3 scripts/check_temporal_palm.py --cap
python3 scripts/review_arm.py --cap
python3 scripts/report_restart.py cap
python3 -m pytest -q
```

Open `runs/blender-palm-restart/review.html` and
`runs/blender-palm-cap/review.html` for paired masks. With the
[clip fitter](../scripts/fit_temporal_palm.py) use `--style flat`
and either `--method coast` or `--method cap`. Both are optional and
leave the default unchanged. The review score still describes the fit
before temporal correction.
