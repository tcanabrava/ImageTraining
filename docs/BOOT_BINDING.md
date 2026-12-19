# Does the fitter need to know how a boot bends?

The [shape experiment](BOOT_SHAPE.md) changed both the mesh and the way
it followed the body. Here we isolate the second change. The question is
how much we could gain by correctly identifying the ankle binding from
a single drawing.

## Matched renders

We gave each [Blender mesh](../scripts/loft_boots.py) three sets of
vertex weights. The rigid version attaches the shoe to the foot and
the shaft to the shin. The other versions blend those two transforms.
For a 40 cm shin the blend extends 4 cm (narrow) or 12 cm (broad)
on either side of a plane 2 cm above the ankle. That plane slopes up
toward the toe beyond 4.5 cm forward of the ankle, keeping the toe on
the foot. All lengths scale with shin height. Even the armor plates
get flexible variants to separate shape from binding.

We rendered all four designs on Bank, Planted and Hop with five
cameras, four bodies in total and 12 frames per clip. Each of the 80
design and view combinations has three bindings, for **960 matched
triples or 2,880 layers**. The cameras, poses and designs repeat.
The frames are correlated. The [previous 600 rigid layers](BOOT_SHAPE.md)
are a subset. The evaluator checks their original transfer and
selected pair and side IoUs against the saved results for each motion.

The fitter receives one shared neutral alpha image for each triple,
the aligned bare body and joints, and the bare animation. We estimate
a single skeleton and fit the same [rounded solids](../scripts/boot_solids.py)
once per reference. Each candidate uses the same weight rule as its
Blender counterpart on a different mesh. We retain the 50/50 blend
of depth coverage and the earlier transfer. We score visible pair
IoU at alpha ≥128 on a 96 × 96 grid, averaging layers equally.

## Results

All 80 sets of neutral alpha images were identical across bindings.
There is no cue to the correct label in these inputs. The earlier
shape selector picked solids for all 80 references. The 84.54%
reported previously covers a smaller set of rigid layers. We compare
every intervention with the rigid fit on the same expanded set.

| Rendered binding | Rigid fit | Narrow fit | Broad fit |
|---|---:|---:|---:|
| Rigid | 84.662% | 84.696% | 84.695% |
| Narrow | 84.650% | 84.695% | 84.712% |
| Broad | 84.566% | 84.632% | 84.734% |
| All | 84.626% | 84.674% | 84.714% |

Giving the fitter the **true binding** takes the diagonal of this
table. Pair IoU reached **84.697%**, a gain of **0.071 percentage
points** over rigid fitting. On 1,920 flexible layers the gain was
0.106 points, with 680 improvements, 323 losses and 917 ties. The
rigid layers tie by construction. Side IoU on all layers moved from
79.66% to 79.73%. IoU within five pixels of either projected ankle
moved from 95.07% to 95.13%.

| Motion | Layers | Rigid fit | True binding | Always broad |
|---|---:|---:|---:|---:|
| Bank | 720 | 83.788% | 83.907% | 83.993% |
| Planted | 1,440 | 84.465% | 84.535% | 84.537% |
| Hop | 720 | 85.788% | 85.811% | 85.787% |

**Where are the errors?** Relative to the rendered rigid silhouette,
narrow and broad binding changed an average of 1.31 and 3.60 pixels.
The rigid fit missed 34.64 visible pixels and added 16.73 per layer.
Of these, 33.60 misses and 15.89 extras were wrong against all three
targets. That is **96.35% of its pixel errors**. This measures agreement
between targets. It cannot assign the remaining errors to a particular
cause. A flexible fit can compensate for other errors even on rigid boots.

**What if we could pick the best candidate?** Using all target masks
to pick one common fit per design and camera clip reached 84.746%.
Allowing a separate choice for each binding reached 84.757%. Thus
even these two hindsight choices differ by just 0.011 points. Both
use privileged information. This comparison applies only to the
three candidates tested. We would defer training a material classifier
for these boots.

## Does a second drawing help?

For each sequence we request the frame where the most pixels differ
among the three predicted masks. We use its Blender target to select
the candidate with the highest pair IoU, breaking ties in favor of
the first candidate in the table. We then exclude that frame from
every method. The baseline uses the same 11 remaining frames.

On those 2,640 layers, rigid fitting scored 84.615%, choosing with
the extra reference scored 84.672%, and fixed broad flex scored
84.690%. This test uses the extra drawing solely to choose a binding.
It leaves open whether a second drawing helps recover toe shape,
depth or hidden surfaces.

## Stress test with large bends

The [ankle sweep](../configs/blender-turn-ankle.json) holds the body
still at a 20° turn and varies only the two foot angles. It includes
repeated poses, three views and a separate body. Its 432 layers are
excluded from the main totals. We designed it after examining Bank.

At zero pitch, all three bindings produced identical binary targets.
At peak pitch (+45° on one foot, −25° on the other), narrow and broad
flex changed 5.04 and 13.21 pixels per layer relative to rigid.
Knowing the binding raised IoU from 85.08% to 85.16%. Always using
narrow flex reached 85.19%.

The previous shape selector scored 84.07% here. It chose the shell
for the armor at left-80, where the shell scored 72.22% and the rigid
solids scored 84.35%. Comparing against that selector would credit
a shape correction to the binding.

## The ankle angle search can run out of range

The [initial search](../scripts/turn_pose.py) starts at zero pitch.
[Two refinements](../scripts/moving_legs.py) can each add 6°, then
[foot refinement](../scripts/foot_refinement.py) can add 9° and 4°.
The resulting limit is ±25°. All six instances of +45° in the sweep
hit +25°.

As an exploratory test we tried another 5° to 25° in steps of 5°
in the same direction only for feet at that limit. The current angle
remains eligible. We score both leg silhouettes together against
the bare frame. A separate control supplies Blender's pitch to both
feet. Both interventions change only the rigid solids and the legs
used for depth testing. They leave the source transfer, yaw and all
other angles fixed.

| Inputs | Rigid fit | Wider search | Supplied pitch |
|---|---:|---:|---:|
| Main motions | 84.626% | 84.629% | 83.204% |
| Ankle sweep | 85.081% | 85.914% | 85.487% |

On the sweep the wider search changed 16 of 72 foot estimates and
reduced mean absolute pitch error from 6.64° to 5.04°. On the main
motions it changed only three of 480 estimates and increased error
from 6.36° to 6.44°. Inserting exact pitch alone can lower IoU when
the other pose and shape estimates stay fixed. The sweep exposed the
limit and informed the retry, so we need fresh high-bend motions to
validate it. Neither experiment changes the default fitter.

This is a test of silhouette coverage. Skinning weights approximate
bending. They omit cloth mechanics, collisions and material properties.
The results cannot establish how real boots crease or whether a painted
detail would stretch. The tests use known synthetic motions and clean
masks. They do not measure performance on artist-drawn characters.

The [projection study](BOOT_PROJECTION.md) isolates the effect of
shape, camera, rotation and ankle placement, then tests simultaneous
adjustments to both ankles on a new motion.

## Reproduce and inspect

Use the [boot shape setup](BOOT_SHAPE.md#reproduce). The
[evaluator](../scripts/score_boot_binding.py) needs the expanded
clothing cache, Blender with MPFB and a C++ compiler. It uses
temporary storage one motion at a time.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/score_boot_binding.py
python3 -B -m pytest -q
```

Open `runs/boot-binding/review.html`, choose **ankle** and click
**Largest change in this motion**. Switch **Vary** to **Foot angle**
to compare the search with the Blender control. The [JSON report](benchmarks/boot-binding.json)
orders bindings as rigid, narrow and broad. Pitch IoUs are original,
wider search and supplied pitch. Angle errors use the first two.
