# Which elbow bend fits the motion?

The [first skeleton experiment](SKELETON.md) found a diagonal hook
with 98.79% body overlap and zero weapon overlap. The recovered elbow
bent too far. An earlier dip failed in the opposite direction. We tested
whether fitting alternative bends could recover both and whether
choosing the bends over the whole clip added anything.

## What changes in the solver

The [search](../scripts/elbow_fit.py) starts from the previous
wrist-constrained skeleton. Body proportions, camera, spine, left arm
and stride stay fixed. Its only image inputs are the original alpha
channels. The prior skeleton already uses the whole clip.

1. Keep the existing pose. Also move its elbow by −24°, −11°, 0°,
   +11° and +24° within the joint limits. Start those five alternatives
   with the wrist relaxed. Refine both shoulder controls, bend and roll
   together for 13 iterations per alternative. Several starting points
   can converge to the same pose.
2. Measure nearest outline distances in both directions. Sum
   `log(1 + distance²)` over the samples plus a weak squared wrist roll
   penalty. The logarithm limits the influence of a few distant edges.
3. **Local** picks the lowest cost separately at each frame.
   **Sequence** uses dynamic programming. Its state remembers the last
   two choices so it can penalize both speed and acceleration. Backtracking
   from the final frame lets a later silhouette change an earlier choice.
   This finds the minimum for the discrete proposals and cost function.
4. Refine the chosen angles over the entire clip for 16 more iterations.
   Both selectors and the **refinement only** control use this same
   step. The control starts from the old fit without generating alternatives.
   All three use a weaker neutral wrist penalty and a stronger elbow
   acceleration penalty than the previous solver. The extra comparisons
   before refinement isolate the effect of discrete selection.

All angles in the objective are radians. The roll weight is 5. Speed
weights are 28 for bend and 12 for roll. Acceleration weights are 85
for each shoulder control, 850 for bend and 420 for roll. The solver
assumes equal frame durations. A unit test compares the dynamic program
with exhaustive enumeration. Another confirms that changing just the
last frame can change the preferred earlier poses.

## Previously examined motions

Each comparison reuses 48 clips and 1,440 equipment layers. We checked
that the earlier geometry and wrist-constrained scores match on every
layer. The two designs share a body pose. Several motions share a prefix.
The paired counts describe these particular clips.

| Fit | Hook and sweep IoU | Below 10% | Reach, rise and dip IoU | Below 10% |
|---|---:|---:|---:|---:|
| Geometry | 39.26% | 291 | 53.40% | 6 |
| Previous skeleton | 60.19% | 24 | 59.46% | 26 |
| Refinement only | 59.84% | 19 | 58.80% | 29 |
| Local before refinement | 61.60% | 1 | 61.78% | 0 |
| Sequence before refinement | 62.28% | 0 | 62.30% | 0 |
| Local + refinement | 62.65% | 0 | 62.41% | 0 |
| Sequence + refinement | 62.50% | 0 | 62.41% | 0 |

Both searches recovered all five previous complete misses. Refinement
alone lowered mean IoU on both sets. Sequence selection helped before
the shared refinement. After refinement, local selection led by 0.149
and 0.003 percentage points respectively. Both methods always use later
images during the initial skeleton fit and final refinement.

On the failed reversing hook, the true elbow bend was 13.24°. The old
fit estimated 34.38°. Extra refinement alone reached 27.54°. Sequence
search reached 13.53°, reducing the grip error from 25.49 to 0.09 px
and raising sword IoU from zero to 56.20%. On dip the estimate moved
from 0.98° to 15.95° against 16.06°. In both cases the corrected
candidate was already favored by the single-frame outline cost.

Sequence search improved 35 of 48 clip averages on the first set and
36 of 48 on the second. It hurt rise, where IoU fell from 60.63% to
59.84%. The largest frame regression on the first set lost 50.51 points
averaged across both weapons. At that turn in sweep, the sword grip
was within a pixel but the direction error grew from 0.1° to 8.1°.

## Reserved motions

We fixed the [test design](../configs/blender-elbow.json) before
starting the search and froze its implementation before fitting the
new clips. The primary comparison is sequence search with refinement
against the previous wrist-constrained skeleton on mean visible IoU.
We rendered four different body profiles, two cameras and four new
paths including a feint with two changes of direction. Wrist roll reaches
0.41 radians (23.5°). Each of the 32 clips has 15 poses and two designs
for 960 layers. We use both arms and the whole body during the original
fit, then refine only the right arm.

The same MakeHuman rig, closed grip, known neutral stance, orthographic
camera model and weapon artwork are shared with the development sets.
This tests new motions and proportions inside that family. The experiment
does not measure performance on another rig or hand-drawn sprites.

| Fit | Visible IoU | Grip | Direction | Below 10% | Misses |
|---|---:|---:|---:|---:|---:|
| Geometry | 33.42% | 5.31 px | 5.78° | 190 | 17 |
| Previous skeleton | 55.42% | 4.31 px | 4.48° | 117 | 63 |
| Refinement only | 56.69% | 3.78 px | 4.71° | 114 | 52 |
| Local before refinement | 60.61% | 3.00 px | 3.91° | 60 | 28 |
| Sequence before refinement | 58.93% | 3.06 px | 3.53° | 85 | 26 |
| Local + refinement | 61.82% | 2.41 px | 2.52° | 51 | 13 |
| Sequence + refinement | 60.80% | 2.54 px | 3.08° | 78 | 14 |

Sequence search gained **5.38 percentage points** over the previous
skeleton and improved 24 of 32 clip averages. Local search gained
**6.39 points** and improved 26. Mean absolute elbow error fell from
3.93° to 1.64° with sequence search and 0.91° with local search.

The sequence selector can propagate a bad estimate. On the first
body's oblique thrust at frame 13, the original fit bent the elbow
31.0°. A 10.6° candidate had a lower outline cost (102 versus 227).
The motion penalty kept the original estimate. After refinement, the
two fits reached 27.0° and 11.5° respectively against a 10.5° target.
The sequence version missed the axe. On the other hand, it avoided
all eight local misses in front view. Its 14 misses were all oblique.

The before-refinement scores are a separate measurement using the
frozen candidates. See [hook and sweep](benchmarks/blender-elbow-radial-raw.json),
[reach, rise and dip](benchmarks/blender-elbow-gripgate-raw.json) and
[the four new paths](benchmarks/blender-elbow-reserved-raw.json).

## What if Blender tells us the pose?

We intervened on the sequence result after scoring. Each row uses
ground truth for the named quantities. None is a blind prediction.
We retained the same visibility model for all six controls.

| Blender information supplied | Visible IoU | Below 10% | Misses |
|---|---:|---:|---:|
| Grip | 62.08% | 28 | 0 |
| Direction | 66.79% | 41 | 1 |
| Grip and direction | 71.32% | 0 | 0 |
| Grip, direction and length | 71.78% | 0 | 0 |
| Full relative projected basis | 72.95% | 0 | 0 |
| Actual unoccluded rendering of the weapon at each pose | 95.69% | 0 | 0 |

The [diagnostic](benchmarks/blender-elbow-diagnostic.json) shows why
improving pose alone can leave a substantial error. Even with the exact
rig basis, transforming the neutral artwork gives 74.20% overlap before
occlusion. A single affine transform cannot reveal the side of the blade
or reconstruct details missing in the neutral view. The measured gap
also includes resampling and the particular width approximation. It
does not establish an upper bound for other renderers. Using the full
rendering without trimming reached 94.33%, so visibility accounts for
a much smaller change under that condition.

## Shoulder retry

All 13 local misses occurred on thrust. On body 1, front view, frame
10, the elbow was within 1.1° and the wrist roll within 1°. Shoulder
pitch and sweep were both wrong by over 20°. The grip missed by 59.6 px.

We designed this [follow-up](../scripts/shoulder_fit.py) after seeing
those failures. Flag a frame when the cheapest elbow candidate costs
more than twice the clip median. Try six combinations of shoulder
offsets of 20° and elbow bends of 5° and 35°, starting at zero roll.
The trials allow the whole pose to move, then restore the other six
controls before rescoring. Accept only if the new cost beats the
refined local fit by more than 25%. Refine the clip again when any
retry succeeds.

On the [exploratory replay](benchmarks/blender-elbow-shoulder.json),
36 of 480 frames triggered retries and 34 were accepted. IoU rose from
61.82% to 66.42%, mean grip error fell from 2.41 to 0.36 px and direction
error fell from 2.52° to 1.12°. All 13 misses cleared 10% and one other
layer remained below 10%. Nineteen clip averages improved, thirteen
were unchanged and 60 individual frame averages worsened. No retries
were accepted on the two earlier sets.

## Separate shoulder confirmation

We fixed the shoulder and elbow code before rendering
[lunge and return](../configs/blender-shoulder.json). The test uses
four further body profiles, two different camera positions, 16 clips
and the same two weapon designs. The [comparison](benchmarks/blender-shoulder.json)
uses all 480 layers. The two camera names denote camera positions.

| Fit | Visible IoU | Grip | Direction | Below 10% | Misses |
|---|---:|---:|---:|---:|---:|
| Previous skeleton | 53.77% | 12.63 px | 8.02° | 95 | 81 |
| Local + refinement | 53.46% | 9.87 px | 5.83° | 83 | 82 |
| Local with shoulder retry | 63.07% | 3.33 px | 1.98° | 25 | 24 |

Elbow search alone lost 0.32 points on this test. Of 240 frames,
52 triggered shoulder retries and 38 were accepted. The retry improved
12 clip averages and left four unchanged. It recovered 58 misses
without introducing new ones. Of the 240 frame averages, 107 improved
and 46 declined. The largest frame loss was 3.73 points.

All 24 remaining misses come from frames 7–9 of lunge from the left
camera, repeated across four bodies and two designs. In all four
clips, frames 6–10 triggered retries. Only frames 6 and 10 accepted
them. On body 0, the grip errors in frames 6–10 were 0.6, 50.5, 66.3,
52.5 and 0.4 pixels. The three consecutive failures suggest another
way to initialize the estimate from neighboring frames.

### Exploratory replay of the missing interval

After inspecting the lunge failures, we [tested](../scripts/probe_shoulder_gap.py)
a rule for adjacent flagged frames. Between two accepted shoulder
retries, interpolate shoulder pitch, sweep and elbow bend if every
intervening retry failed. Keep the existing wrist roll. Refine the whole
clip and accept only a lower total outline cost including the wrist
penalty. The rule reads the frozen predictions and body silhouettes.

On this [replay](benchmarks/blender-shoulder-gap.json) it changed four
clips. All 24 misses gained overlap, 21 reached at least 10% and two
other layers fell below 10%. Across all 480 layers the mean grip error
fell from 3.33 to 0.28 px, direction error fell from 1.98° to 1.45°
and IoU rose from 63.07% to 63.65%. Five layers remained below 10%.
Three clip averages rose and one fell by 1.02 points. The result
motivates a new test with other occlusions. This rule is confined to
the probe and has no independent confirmation.

## Running the experiment

Start from the [skeleton study](SKELETON.md#reproduction), including its
two sets of frozen predictions and the previous geometry checkpoints.
Use a fresh `runs/blender-elbow` directory. Blender shards may run in
parallel. The [report](benchmarks/blender-elbow.json) includes the
prediction hashes, individual failures, true elbow and wrist errors,
paired changes and results by view, body, motion and weapon.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
mkdir -p runs/blender-elbow
for i in 0 1 2 3; do sh scripts/blender_palm.sh --elbow-profile "$i"; done
python3 scripts/measure_elbow.py prepare
python3 scripts/fit_elbow.py --reserved-base
for study in radial gripgate reserved; do
    python3 scripts/solve_elbow.py "$study"
    python3 scripts/measure_elbow.py "$study"
    python3 scripts/ablate_elbow.py "$study"
done
python3 scripts/report_elbow.py
python3 scripts/probe_elbow.py
python3 scripts/solve_shoulder.py
python3 scripts/measure_shoulder.py
for study in radial gripgate reserved; do python3 scripts/review_elbow.py "$study"; done
for i in 0 1 2 3; do sh scripts/blender_palm.sh --shoulder-profile "$i"; done
python3 scripts/confirm_shoulder.py
python3 scripts/review_arm.py --shoulder
python3 scripts/probe_shoulder_gap.py
python3 -m pytest -q
```

Open `runs/blender-shoulder/review.html` to compare the 480 confirmation
masks. Open `runs/blender-elbow/reserved/review.html` to scrub frames and jump
to the largest gain or loss for each weapon and method. The chart shows
the fitted elbow bend and all candidate angles. White marks use Blender
labels for evaluation only. The `radial` and `gripgate` folders contain
equivalent reviews of the two earlier sets.

For a separate compatible clip use
`python3 scripts/fit_elbow.py --reference neutral.png --frames 01.png 02.png 03.png --output poses.json`.
Supply the complete ordered sequence on one square RGBA canvas. This
writes all original skeleton estimates plus `polish`, `local`, `path` and `shoulder`
and the chosen candidate indices. It requires the template library and
compiled contour helper but no training checkpoints or target poses.
