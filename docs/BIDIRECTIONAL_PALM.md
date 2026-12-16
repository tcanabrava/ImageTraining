# Which end of a grip jump is wrong?

The [earlier slowdown rule](PALM_CONTEXT.md#what-happened-at-the-pause)
trusted the earlier grip. In one reversal it copied a 34-pixel error
onto a frame whose grip had been within a pixel of the target. That
cost 52.20 IoU points averaged over both designs. We tested whether
the surrounding frames can tell us which end of a jump to keep.

All three tests use synthetic 576-pixel flat silhouettes, the same
rig, two familiar designs and the frozen model for separate grip,
direction and length corrections. A frame contributes two layers.
Each study has four new body profiles, three cameras and seven frames
per clip. We froze predictions before scoring. Each study changes the
motions or views, so compare methods within a table. Zero means no
visible overlap. Below 10% includes zeros. Grip and direction columns
give mean absolute errors in pixels and degrees.

## Pauses, reversals and curved paths

[First test](benchmarks/blender-palm-bidirectional.json) on 72 clips,
504 frames and 1,008 layers.

| Method | Visible IoU | Zero | Below 10% | Grip | Direction |
|---|---:|---:|---:|---:|---:|
| Context with short forecasts | 48.01% | 8 | 47 | 2.87 | 3.58° |
| Earlier pause rule | 48.08% | 0 | 40 | 2.70 | 3.44° |
| Direct context estimate | 48.05% | 8 | 45 | 2.78 | 3.53° |
| Forward fit | 48.01% | 2 | 43 | 2.66 | 3.47° |
| Bidirectional fit | 48.41% | 2 | 36 | 2.54 | 3.45° |

The bidirectional rule changed eight frames relative to the direct
estimate. Six improved and two got worse. Three front-facing pauses
accounted for all six rescued layers, each reaching at least 10% IoU.
Both losses were backsteps. The worst was frame 3 of the diagonal
backstep on profile 3, where mean IoU fell from 49.32% to 22.87%.
The earlier pause rule still had the fewest complete misses.

### How the fit works

The [bidirectional fitter](../scripts/bidirectional_palm.py) takes the
learned pose before short forecasts. It measures each step by summing
the absolute alpha differences between consecutive body images. If
two steps together change the outline less than the larger step alone,
it treats the second as a reversal. Accumulating signed steps gives a
coordinate along the path. This lets a pose occupy nearly the same
place on the path over several frames.

1. Look for an interior step no larger than 40% of the local median
   with a grip jump between 2.2% and 10% of canvas width.
2. Exclude both ends of the step. Use up to three neighbors on each
   side and require at least three with enough spread. Fit a weighted
   quadratic to grip position and the unit direction vector, with
   a penalty on curvature. Scaling the direction by 9% of canvas width
   keeps the comparison independent of artwork length.
3. Trust the end closest to the curve. Apply the fitted displacement
   and signed rotation to that pose to reconstruct the other end.
   Keep the trusted length and shape. Reject extreme changes and
   always draw evidence from the original estimates.

The forward comparison uses preceding observations only for the curve,
keeps the first end and allows a final step. The upstream tracker can
still see the whole clip. Both comparisons use offline tracking.

We developed this rule on the two earlier studies. On the 1,152-layer
context replay, the pause rule scored 47.74% and the bidirectional fit
48.33%, both with zero misses and 39 below 10%. On the 324-layer pause
replay those scores were 52.82% and 53.26%, with four and zero misses.
Those are retrospective measurements.

## Several slow steps in a row

The two remaining misses on the first test came from a single frame,
`fresh-0/front/ease-4`. Its six step sizes were approximately 2632,
2334, 2172, 719, 366 and 531 opaque pixels of change. The three short
steps pulled the median down to 1445.5. The first slowdown therefore
looked like 50% of normal, above the 40% cutoff.

The [pace rule](../scripts/palm_pace.py) checks for two substantial steps
with similar directions followed by two short ones. It measures progress
against the first two steps and scales the most recent displacement and
turn. It also scans backwards for restarts, skips ambiguous proposals
and preserves any bidirectional repair.

[Second test](benchmarks/blender-palm-pace.json) on 36 clips, 252 frames
and 504 layers.

| Method | Visible IoU | Zero | Below 10% | Grip | Direction |
|---|---:|---:|---:|---:|---:|
| Direct context estimate | 49.90% | 3 | 38 | 2.53 | 3.07° |
| Earlier pause rule | 50.36% | 2 | 36 | 2.44 | 2.95° |
| Bidirectional fit | 49.79% | 3 | 38 | 2.53 | 3.09° |
| Bidirectional plus pace | 50.89% | 6 | 29 | 2.31 | 3.01° |

Seven of the nine changed frames improved. The pace rule recovered one
miss on a slowdown and introduced four on a single restart. At
`fresh-3/front/resume-3`, the grip was already off by 32.2 pixels and
the angle by 15°. Propagating that pose backwards raised the grip errors
at frames 1 and 2 from 14.8 and 14.6 pixels to 45.9 and 40.8 pixels.
Both designs missed on both frames.

## Can neighboring grips rule out a bad extrapolation?

The [guard](../scripts/measure_bounded.py) projects the nearby direct
grip estimates onto the proposed shift. It only accepts a pace correction
if a grip within two frames reaches at least that far in that direction.
It leaves the underlying bidirectional decisions intact.

On the second test, the guard rejected all four new misses and one
useful diagonal correction. That retrospective replay scored 50.88%
with two misses and 27 layers below 10%.

[Third test](benchmarks/blender-palm-bounded.json) on 48 new clips,
336 frames and 672 layers. The test emphasizes restarts, with two
restart paths, one slowdown and a reversal per view.

| Method | Visible IoU | Zero | Below 10% | Grip | Direction |
|---|---:|---:|---:|---:|---:|
| Context with short forecasts | 51.12% | 21 | 60 | 3.48 | 3.20° |
| Earlier pause rule | 51.26% | 19 | 55 | 3.34 | 3.04° |
| Direct context estimate | 51.43% | 17 | 55 | 3.24 | 3.14° |
| Forward fit | 51.33% | 12 | 52 | 3.07 | 2.98° |
| Bidirectional fit | 51.52% | 17 | 54 | 3.19 | 3.10° |
| Bidirectional plus pace | 51.99% | 8 | 40 | 2.64 | 2.77° |
| Bounded pace | **52.06%** | **8** | **39** | **2.61** | **2.75°** |

Compared with the earlier pause rule, bounded pace recovered 11 misses,
nine to at least 10% IoU, and introduced no new zeros. It improved
16 clips and hurt three. Most of the gain came from estimating pace.
The guard changed just one frame, a diagonal slowdown where it restored
mean overlap from 7.98% to 31.31%. The new test gives little evidence
about how often the guard will prevent a complete miss.

The two restart paths behaved differently. On `restart`, complete misses
fell from six to zero and low overlaps from 22 to 10. On `resume`,
mean overlap fell from 43.87% to 43.60%. One diagonal frame lost 42.71
points. Every remaining miss came from the last three frames of
`ease`. The existing reviewer flagged five of the six affected body
frames. The next question is how to recover a run of bad predictions
when there is no reliable pose on the far side of the slowdown.

## Checks and limitations

Across these studies all 1,092 test silhouettes were distinct, with
no exact matches in the earlier training and development studies.
Reversing the input images and direct poses together, running the
correction and reversing its output changed no pose component by more
than 4e-12 on these clips. This checks only the motion pass. It says
nothing about reversing the upstream tracker.

Both optional methods scored 43.34% with one miss on the older flat
replay and 49.69% with two misses on hard edges. The earlier context
model scored 43.34% and 49.14% with one miss on each. There are only
32 layers per style. The synthetic timing studies do not establish
performance on hand-drawn sprites or new designs.

We verified command exports on profile 0 of each applicable study.
The maximum absolute transform differences were 0.001744 for
bidirectional (252 layers) and 0.001281 for bounded (168 layers).
Both exceeded the earlier 0.001 tolerance. In each comparison three
thresholded masks differed by one pixel each. Both miss counts agreed
with the benchmark and mean overlap differed by less than 0.0004
percentage points.

## Reproduction

Start with the outputs from the [context and pause studies](PALM_CONTEXT.md#reproduction).
Run from the root with fresh output directories for the three new tests.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --bidirectional-profile "$profile"
done
python3 scripts/measure_bidirectional.py
python3 scripts/check_bidirectional.py
python3 scripts/check_temporal_palm.py --bidirectional
python3 scripts/report_bidirectional.py primary
python3 scripts/review_arm.py --bidirectional
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --pace-profile "$profile"
done
python3 scripts/measure_pace.py
python3 scripts/report_bidirectional.py secondary
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --bounded-profile "$profile"
done
python3 scripts/measure_bounded.py
python3 scripts/check_temporal_palm.py --bounded
python3 scripts/report_bidirectional.py bounded
python3 scripts/review_arm.py --bounded
python3 -m pytest -q
```

With the [clip command](../scripts/fit_temporal_palm.py), use
`--style flat --method bidirectional` or `--style flat --method bounded`.
Give it one uninterrupted clip. Both leave the default unchanged,
set `arc_applied` to false and report `motion_repaired` in
`placements.json`. Review scores still describe the input to the
correction. Open `runs/blender-palm-bidirectional/review.html` or
`runs/blender-palm-bounded/review.html` for the paired masks.
