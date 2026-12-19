# Which boot belongs to which leg?

The [turning fitter](BOOT_TURN.md) estimates two projected legs from
bare silhouettes. Both estimates can land on real legs and still
exchange left and right. A pair of matching boots hides this failure.
To expose it, Blender now optionally colors the left boot red and the
right boot blue on the neutral mesh. The colors travel with the
geometry through crossings and occlusion.

## Isolating side from shape

Each method receives the same boot alpha from the existing 60/40
one-view blend. The predictor receives no color information from the
markers. We replace the neutral RGB with white, keep its alpha and
fit from bare target silhouettes. The evaluator assigns each predicted
foreground pixel to a side using the existing soft weights for the
two shins and feet. For the target, the stronger of red and blue
determines the visible side. Both masks threshold alpha at 0.5.

**Pair IoU** ignores color. **Side IoU** sums intersections across
the two anatomical classes and divides by the sum of their unions for
each layer. A wrong side contributes a missing pixel for one class and
a spill for the other. We average layer scores. This test measures
which leg owns the visible pixels. It does not evaluate new texture
synthesis, different boot shapes or recovery of an occluded design.

**Foot error** averages Euclidean distance over both labeled ankles
and both labeled toes, in pixels on a 96 × 96 tile. **Knee error**
averages the two knees separately. We count the skeleton once per
body frame. Each frame has three boot designs. Repeated poses,
cameras and bodies are correlated observations.

## Methods and test order

- **Turn** takes the original labels from the turning solver. **Single**
  uses the earlier moving fitter's joints for side assignment.
- **Smooth** minimizes ankle and toe acceleration, choosing the path
  orientation with fewer exchanges. **Agreed** accepts exchanges only
  if they bring those joints closer to Single. Both keep Turn's knees.
- **Chain** exchanges a knee, ankle and toe together with their opposite
  numbers. Both hips stay fixed. A dynamic program minimizes the sum of
  squared second differences of the six projected joints. A complete
  reversal of the labels gives exactly the same motion cost.
- **Linked** adds a cost of four times squared projected hip separation
  for each exchanged frame. When the hips are well separated, the
  original solver has more evidence for which thigh belongs where.
  We tried several weights and constant penalties on the six replays.
  These 278 frames are development data.
- **Guarded** rejects a lone exchange at the beginning or end unless
  the neighboring frame also changes. An endpoint contributes to only
  one second difference. We added this rule after seeing the first
  new crossing and before scoring the stop and reversal.
- **Height** tests a global orientation cue after seeing the reversal.
  In a downward view the nearer hip tends to be lower. When the absolute
  mean vertical hip difference exceeds 15% of mean projected hip
  separation, reverse the whole path if the mean knee difference has
  the opposite sign. Apply the endpoint check last.
- **One label** asks which ankle is anatomically left in the frame with
  the largest projected ankle separation. We simulate that answer with
  the true left ankle in this frame only, after freezing all automatic
  predictions. Select the nearer path as left, then apply the endpoint
  check except at the supplied frame. No joint moves to the supplied
  location. This is an assisted diagnostic. A person could choose the
  wrong ankle.

## What the replays missed

| Mean labeled error, 278 replay frames | Foot | Knee |
|---|---:|---:|
| Turn | 1.818 | 1.141 |
| Smooth | 1.056 | 1.141 |
| Agreed | 1.048 | 1.141 |
| Chain | 0.693 | 0.693 |
| Linked | 0.669 | 0.666 |

Linked corrected the 13 frames on the previous identity test and
avoided the six-frame reversal at left 16° on the earlier turn.
Two individual frames still had worse mean knee error. The evaluator
checks all four earlier baselines for each replay against the recorded
scores before accepting the report.

On the [first crossing](../configs/blender-turn-crossing.json),
Linked changed only the final frame at left 79° on each of two bodies.
Both changes were wrong. On the [stop and reversal](../configs/blender-turn-challenge.json),
it corrected a stretch of errors at left 61° but reversed **every
frame** at left 88° for both bodies. The resulting paths were smooth.
Side IoU at left 88° fell below 1% on both bodies. This is the global
ambiguity in the motion cost.

## Results on four new motions

Each motion has two bodies and five camera views. The [longer
stride](../configs/blender-turn-stride.json) and [sustained knee
lift](../configs/blender-turn-bias.json) were scored after all variants
were fixed. The first two motions were fresh for Linked and informed
later variants.

| Motion | Frames | Turn | Smooth | Agreed | Linked | Guarded | Height | One label |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Crossing | 140 | 0.659 | 1.071 | 0.654 | 0.758 | 0.659 | 0.659 | 0.659 |
| Stop and reverse | 140 | 4.491 | 4.606 | 3.105 | 4.109 | 3.971 | 0.922 | 0.922 |
| Stride | 120 | 1.213 | 0.727 | 0.598 | 0.598 | 0.769 | 0.769 | 0.769 |
| Knee lift | 120 | 1.198 | 0.821 | 1.198 | 0.821 | 0.821 | 0.821 | 0.821 |

The table shows mean foot error in pixels. On the first 280 frames,
Linked reduced error from 2.575 to 2.433 but **lowered side IoU from
59.83% to 58.69%** over 840 layers. Guarded reached 59.74%. Height
and One label reached 65.52% on these same development sequences.

| Final two motions | Foot px | Knee px | Frames over 4 px foot error | Side IoU, 720 layers |
|---|---:|---:|---:|---:|
| Turn | 1.205 | 0.979 | 13 | 61.41% |
| Smooth | 0.774 | 0.979 | 5 | 63.11% |
| Agreed | 0.898 | 0.979 | 7 | 62.89% |
| Chain | 0.709 | 0.738 | 3 | 63.67% |
| Linked | 0.709 | 0.738 | 3 | 63.67% |
| Guarded | 0.795 | 0.755 | 5 | 63.12% |
| Height | 0.795 | 0.755 | 5 | 63.12% |
| One label | 0.795 | 0.755 | 5 | 63.12% |

Linked helped ten frames and hurt none on these two motions. The
endpoint rule blocked two real corrections on the stride. Guarded
helped eight frames and left 232 unchanged. It improved side IoU on
24 layers with 696 ties. Wrong-side pixels among 114,831 shared
foreground pixels fell from 11,599 to 8,409. **Pair IoU stayed at
71.48%** throughout. Both extra orientation cues left the guarded
result unchanged. These clips provide no independent evidence of an
incremental benefit from the extra cues during normal use.

### Deliberately reversing a whole track

We then exchanged both knees, ankles and toes in every predicted
frame while keeping the hips fixed. This tests the specific global
failure in isolation. We exclude the selected annotation frame from
every score in this table.

| Foot error, 110 other frames per motion | Original guarded | Reversed guarded | Reversed with height | Reversed with one label | Original with wrong label |
|---|---:|---:|---:|---:|---:|
| Stride | 0.77 | 16.13 | 4.31 | 0.59 | 16.32 |
| Knee lift | 0.85 | 11.23 | 4.25 | 0.85 | 11.23 |

A single correct label can resolve a global reversal. A wrong label
can cause one. The endpoint check depends on which frames the original
solver exchanged, so reversing the input can change its decisions even
after restoring orientation. This is an injected error experiment,
separate from the observed failure rates. Height remains experimental.
A prolonged lift can change mean knee heights, and frontal cameras
provide little vertical separation.

## Inspecting a clip

Use the [turn fitter setup](BOOT_TURN.md). The optional flag uses
Guarded and keeps the normal boot layers. It also writes numbered
binary side masks in `sides/` and projected knee, ankle and toe
coordinates in `legs.json`. Frame numbers start at zero.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/project_boot_turn.py --leg-identity \
  --source neutral/base.png --joints neutral/joints.json \
  --art neutral/boots.png --output tracked poses/*.png
```

If the paths are reversed, inspect the bare pose at `anchor_frame`
and choose the anatomical left ankle from `anchor_candidates`.
The candidates are in pixels from the top left. For example, if
the left ankle is at (66, 79), rerun on the same poses in the same
order with `--left-ankle 66 79` and a new output directory. The
assisted mode changes labels only. The optional CLI omits the
automatic height cue because of its dependence on view and pose.

## Reproduction

The [evaluator](../scripts/score_leg_identity.py) needs the same
Blender, MakeHuman and MakeClothes cache as the turn study, plus
RAM-backed `/tmp` to avoid writing renders to disk. Run from the
repository root with the environment above.

```sh
python3 -B scripts/score_leg_identity.py
python3 -B -m pytest -q
```

The [report](benchmarks/leg-identity.json) records aggregates,
per-clip scores, prediction hashes and input file hashes. The keys
`linked`, `guarded`, `depth` and `assisted` correspond to Linked,
Guarded, Height and One label. Gains and losses compare each method
with Turn. Results cover synthetic fixed-camera clips and three
familiar boot shapes. The side masks are diagnostics for the tracks.
They do not change the main equipment renderer.

The [shading and overlap follow-up](LEG_SHADING.md) tests whether
bare body brightness helps orient the tracks, then measures which
boot should own pixels shared by both projected legs.
