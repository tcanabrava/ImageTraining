# Reading boot identity from shading and overlap

Two separate decisions affect side IoU. Which leg is the character's
left leg over the clip? Which leg owns a pixel where the two boots
overlap? A mistake in the first can reverse an entire track. A mistake
in the second can spoil a few pixels even if the labels are right.

## What the optional pass reads

The [one-view turn fitter](BOOT_TURN.md) supplies the projected legs
and boot alpha. Its original inputs include an aligned neutral body,
landmarks, one boot drawing and a continuous sequence of bare target
tiles. The new pass reads RGB from the **bare targets**. It sees no
colored boot targets, true joints, camera values or lighting parameters.

1. Run the [whole-leg tracker](LEG_IDENTITY.md) before the endpoint
   check. For a slightly downward view, the hip lower on the canvas
   is usually nearer. A stride can move the feet in front of one
   another, so this is a prior for the legs.
2. On each thigh and shin, sample ten positions from 15% to 85% of
   the bone. Compare the mean RGB byte values of corresponding points
   on opposite legs. Interpolate at pixel centers. Discard a pair if
   either interpolated alpha is at most 200 out of 255.
3. Keep pairs between 2 and 9 pixels apart. At very small separations
   both samples can land on the same visible limb. At large separations
   the light direction can dominate. A negative mean difference says
   the supposedly nearer track is darker. Reverse the two paths only
   below −5 intensity levels and only when the absolute mean vertical
   hip difference exceeds 15% of mean projected hip separation. Run
   the endpoint check after this decision.
4. For the [side mask](../scripts/leg_shading.py), the earlier rule
   gave each pixel to the leg with more than half of the shin and foot
   weight. Favor the nearer leg if it has about a quarter of that
   support. Keep the original split when the vertical difference is
   below 4% of hip separation. The threshold is evaluated per frame.

The heights and intensity thresholds assume the existing 96 × 96
tiles and camera convention. The method has no depth buffer and no
physical model of the lights. It can fail with dark clothing, a low
camera, backlighting, or a shadow cast across one leg.

## Controls

We reused four motions for development and checked their earlier
joint, side and pair scores against the [saved report](benchmarks/leg-identity.json).
The 88° stop and reversal was the known failure. We compared sampling
all pairs, separated pairs at least 9 pixels apart and close pairs.
For overlap we tried radii of 2 to 6 pixels around the nearer bones
and several thresholds on the existing skinning weights. We chose the
quarter-weight rule before scoring the two new motions.

Each motion uses two bodies and five views. Each target has three
boot designs. The red and blue materials travel with the original
Blender geometry and are only used by the evaluator. Side IoU sums
the two anatomical intersections and divides by the sum of their
unions per layer, then averages layers. All methods use the same
predicted foreground. We count each body frame only once for foot
error, the mean pixel distance over both labeled ankles and toes.

We rerendered each bare body with a lower key light on the opposite
side and a weaker fill and rim. We varied RGB alone by retaining the
original alpha, projected joints and boot masks. A separate constant
RGB control must reproduce the original guarded track exactly. The
overlap rule remains independent of RGB. The assisted comparison uses
one true left ankle on the frame with the widest projected ankle
separation. All automatic predictions are frozen first.

## Results

The two new motions reverse the direction of travel and turn, with
four new body settings and a total of 20 clips. Each clip contains
12 frames. Scores below are means over three familiar designs per
frame. These are correlated synthetic observations.

| Side IoU | Layers | Guarded | Shading only | Overlap only | Both | Both, relit |
|---|---:|---:|---:|---:|---:|---:|
| Stop and reverse, replay | 420 | 53.07% | 64.63% | 55.02% | 66.35% | 66.35% |
| Crossing, replay | 420 | 66.40% | 66.40% | 68.12% | 68.12% | 68.12% |
| Long stride, replay | 360 | 62.63% | 62.63% | 64.97% | 64.97% | 64.97% |
| Knee lift, replay | 360 | 63.61% | 63.61% | 67.12% | 67.12% | 67.12% |
| [Shadow](../configs/blender-turn-shadow.json) | 360 | 62.61% | 62.61% | 65.38% | 65.38% | 65.38% |
| [Glare](../configs/blender-turn-glare.json) | 360 | 65.35% | 65.35% | 66.87% | 66.87% | 66.87% |
| **New motions** | **720** | **63.98%** | **63.98%** | **66.13%** | **66.13%** | **66.13%** |

**Overlap explains the entire gain on the new motions.** The number
of wrong-side pixels among 115,667 shared foreground pixels fell
from 6,569 to 4,268, a 35.0% reduction. There were 150 improved
layers, 42 losses and 528 ties. Pair IoU stayed at 69.92%. Mean
labeled foot error stayed at 0.899 pixels. Shading changed no paths
on these clips. Neither the height cue nor a simulated correct ankle
label changed them either.

On the development motions, shading reversed two paths, both at left
88° on the stop and reversal. It matched the earlier height cue and
the single-label result. The lighting change preserved both decisions.
On the new motions using every sample instead lowered side IoU to
61.54%. Using separated samples alone gave 51.61%. The close samples
help avoid false reversals. These results do not establish that
shading improves normal tracking over the existing height cue.

### What happens if every label is wrong?

As in the [identity test](LEG_IDENTITY.md), we exchanged both knees,
ankles and toes on every frame before tracking. We excluded the
annotation frame from each clip for all methods. The remaining 220
frames on the new motions gave these mean labeled foot errors.

| Injected reversal | Error in pixels |
|---|---:|
| Guarded | 17.87 |
| Hip and knee height | 6.30 |
| Shading | 8.68 |
| Shading, relit | 10.71 |
| One simulated left ankle | 0.82 |

Shading recovered some reversed tracks but was less effective than
the height cue here. Its sensitivity to the light is visible in this
stress test even though normal scores were identical under both lights.

### Where the overlap rule fails

The three worst losses were all designs on the same frame,
`glare/jumper/left-39/step-01`. The right toe landed 5.12 pixels
from the true position. The mid boots had 83.59% pair IoU, yet
the near-leg preference increased wrong-side pixels from 17 to 45
and reduced side IoU from 68.87% to 49.17%.

We kept the same alpha and replaced only the predicted right toe with
its true location for diagnosis. Wrong-side pixels fell to 29.
Replacing both right ankle and toe reduced them to 17. This isolates
a dependence on the projected foot pose. The substitution uses labels
after scoring and never runs in the fitter.

The [foot refinement follow-up](FOOT_REFINEMENT.md) revisits this
frame using only the bare silhouettes and the neutral reference.
It brings the toe error to 0.05 pixels and leaves 18 wrong-side
pixels on the mid boots.

## Usage and review

Use the [turn fitter setup](BOOT_TURN.md). For the change supported
by both new tests, add `--leg-occlusion`. It keeps the guarded
tracks and changes how overlapping pixels are assigned. It can also
be used with `--left-ankle X Y`. The experimental `--leg-shading`
option adds the RGB orientation test to the overlap rule and excludes
a manual ankle input. Both write `legs.json` and `sides/*.png`.
The original equipment PNGs and default inference stay unchanged.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/project_boot_turn.py --leg-occlusion \
  --source neutral/base.png --joints neutral/joints.json \
  --art neutral/boots.png --output tracked poses/*.png
python3 -B scripts/score_leg_shading.py
python3 -B -m pytest -q
```

The [evaluator](../scripts/score_leg_shading.py) regenerates the
[report](benchmarks/leg-shading.json) and `runs/leg-shading/review.html`.
It needs the expanded clothing cache, Blender with MPFB and temporary
space for one motion. Use RAM-backed `/tmp` to avoid writing renders
to disk. Open the viewer locally and select **Glare → Worst loss**
to inspect the failure above. **Shadow → Best gain** shows an ankle
boot example at left 67° where wrong-side pixels fell from 52 to one.
The chart compares both cues against Guarded. Only the scorer uses
the colored Blender targets.
