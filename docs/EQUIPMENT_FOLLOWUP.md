# Garment fitting, reconstructed meshes and wrist dynamics

The most useful result was combining a fitted 2D skeleton with the existing
garment model. It improved all four category means. Helmet motion also
transferred to two public sprite sets. Keep the existing parametric weapons
and retain the original wrist fits. Neither replacing the weapon mesh nor
penalizing wrist acceleration consistently improved those results.

## A projected skeleton for clothing

The [boot follow-up](BOOT_FIT.md) tests ankle correction, independent
motion for each foot and a fallback when the feet cross in projection.

The [garment projector](../scripts/project_garment.py) starts with 16
normalized joint positions on the **neutral** body, an aligned equipment
layer and an unmarked target body. It adds a crown and pelvis, assigns
outline points to nearby bones, and fits translations of their endpoints.
Each iteration matches contours in both directions. Distant matches lose
weight and adjacent endpoints resist relative displacement. Bone lengths
can change in projection. A reverse map samples the neutral garment at
each destination pixel using only the relevant bones. This is a 2D fit
with no cloth simulation or explicit depth ordering.

The combined option averages that projection with a saved image-only
U-Net output in premultiplied RGBA. No training was done here.
[All 288 layers](benchmarks/garment-skeleton.json) come from the
[expanded MakeClothes study](MPFB-CLOTHES-PILOT.md). Two bodies, two
views and six poses give 24 target bodies, each with 12 garments. We
average the mask IoU at alpha 128 per layer. All scores below use the
same images and threshold, including the saved U-Net predictions.

| Garment | Static copy | Fitted joints | True target joints | U-Net | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boots | 53.00% | 69.77% | 78.08% | 73.63% | 75.87% |
| Hat | 49.26% | 74.35% | 68.00% | 73.13% | 75.03% |
| Jacket | 68.59% | 77.96% | 76.46% | 81.95% | 82.44% |
| Pants | 79.45% | 87.63% | 89.34% | 87.95% | 88.92% |
| All | 62.57% | 77.43% | 77.97% | 79.17% | **80.57%** |
| Held-out body and designs, 48 layers | 63.88% | 77.08% | 77.79% | 78.05% | **79.45%** |

The held-out body and designs refer to the U-Net training split. These
are known evaluation poses. The combined method uses extra information
in the form of neutral landmarks. Mixing the U-Net with the static
garment instead scored 67.25%. The actual combination improved 199
layers and hurt 89, with a worst loss of 35.01 points. Both it and the
U-Net had zero misses and zero layers below 10%. On the held-out
combination it improved 34 and hurt 14. Two of six pose means declined.

The exported RGBA silhouettes reproduced all mixed scores. Boundary F1
rose from 55.95% to 59.93% using one-pixel inner edges. Absolute error
in premultiplied RGB fell from 0.2295 to 0.2125, summing over the whole
canvas and dividing by three times the target alpha mass per frame.

Joint estimates were frozen before reading target joints. Mean joint
error fell from 3.92 px for the neutral skeleton to 1.62 px on a 96 px
canvas. Replacing estimates with ground truth in the same warp helped
boots substantially. True joints are a diagnostic, not an upper bound
on garment quality. A bone center can track a brim poorly, and the warp
cannot recover surfaces hidden in the reference. Some slender-body
references also clip the top of the head.

## Helmets in two pixel-art styles

For rigid headwear the new projector needs no landmarks. It compares
the upper 22% of the occupied body height against nearby regions of the
target, penalizing large displacements. The chosen integer translation
preserves the helmet drawing. We tested alpha alone and then added
premultiplied body color after inspecting the alpha results.

| Body and sequence | Layers | Static | Alpha | RGBA |
| --- | ---: | ---: | ---: | ---: |
| LPC walk | 84 | 94.03% | 100.00% | 100.00% |
| Mana World walk | 24 | 93.98% | 85.05% | 95.40% |
| Mana World attack | 16 | 67.31% | 73.23% | 75.04% |
| Mana World chop | 16 | 63.76% | 68.01% | 74.18% |
| Mana World spear | 16 | 59.84% | 73.40% | 81.14% |
| Mana World all | 72 | 73.75% | 76.05% | **82.99%** |

[The style report](benchmarks/helmet-styles.json) includes the subset
where the helmet alpha differs from its reference. RGBA scored 100%
on 48 such LPC layers and 80.16% on 58 Mana World layers. These are
**translation tests** with one aligned reference per facing. The three
[LPC helmets](../configs/lpc-helmet-probe.json) share one walk cycle
and reuse drawings. The [Mana World helmet](https://github.com/themanaworld/tmwa-client-data/blob/fe76a0ca87ba41034c4aba4faa3e13650d57c540/graphics/sprites/equipment/head/desert-helmet.xml)
uses authored offsets. We align the equipment and body timelines by
duration, give each body cel equal weight and use the standing pose as
reference. We use the original body sheet colors before palette changes.
Both tests measure mask overlap, with no claims about unseen rotations,
artistic quality, other bodies or independent redraws.

## TripoSR on Iris

We ran the [pinned pilot](../hpc/README.md#triposr-geometry-pilot-on-iris)
on an Iris CPU node after the GPU queue gave no start time. Job 6550939
completed in 5 minutes 36 seconds. We released the pending GPU request
6550914 and ran audit 6550943 on the saved meshes. No meshes or model
weights were returned to the workstation. All six meshes were nonempty.

The [180 moving masks](benchmarks/iris-triposr.json) cover six swords
and axes, one body, one camera and two 15-frame motions. All methods use
the same **true grip and axes**. IoU is measured before body occlusion.
It isolates shape and attachment from motion estimation. This is a
different metric from the visible clothing and wrist scores.

| Shape and attachment | Neutral IoU | Moving IoU |
| --- | ---: | ---: |
| Parametric fitter | — | **92.97%** |
| TripoSR, original attachment | 86.15% | 13.30% |
| Fit the neutral outline | 92.39% | 13.86% |
| Align the broad face | 90.24% | 20.57% |
| Search 24 axis rotations | 86.15% | 13.30% |
| Reduce palm-normal depth to 10% | 86.15% | 54.96% |
| Flatten completely | 86.15% | 57.24% |

The [audit](benchmarks/iris-triposr-audit.json) reproduced the original,
aligned and face-corrected moving scores. No proper signed permutation
of the three axes beat the original neutral overlap. The depth test
scaled the component normal to the palm plane, adjusting the other two
coordinates to preserve each vertex's neutral projection. Flattening
recovered 43.95 points with unchanged neutral overlap. The remaining
35.73-point gap to the parametric fit means that depth compression
alone is insufficient. The result is specific to these narrow cutouts,
this model, the conditioning and the tested registrations. It says
little about bulkier props or models supplied with more views.

## Angular acceleration and selection

We added a quadratic cost on the mean squared second difference of
the fitted roll, including the reversal. It uses a 3° acceleration
scale per squared step at 15 evenly spaced samples over the clip.
We retain the [ridge penalty](WRIST_CONSENSUS.md) and 50% mixing.
This is a smoothness prior in normalized time. Physical torque, mass
and actual elapsed time are unknown.

The selective heuristic leaves the jerk fit alone when all eligible
gaps are shorter than three frames. Otherwise it uses the acceleration
fit when both families pass the 2° test and the original blend elsewhere.
The [new test](../configs/blender-wrist-dynamics.json) used fixed rules,
two profiles, two cameras, two designs and three exits on one arm motion.

| Sample | Layers | Jerk | Blend | Ridge | Acceleration | Selective |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Older replay | 5,760 | 76.31% | 76.98% | 77.06% | 76.66% | 76.75% |
| Hidden subset | 264 | 53.73% | 61.07% | 60.86% | 58.60% | 58.59% |
| Selected hook failure | 7 | 46.84% | 58.65% | 30.53% | 56.83% | 56.83% |
| New glide | 120 | 80.74% | 82.86% | 82.92% | 82.93% | 82.86% |
| New bounce | 120 | 76.10% | 70.64% | 69.36% | 70.49% | 70.49% |
| New flick | 120 | 75.33% | 74.88% | 74.89% | 74.92% | 74.88% |
| All new | 360 | **77.39%** | 76.12% | 75.72% | 76.11% | 76.07% |

The [replay](benchmarks/blender-wrist-dynamics.json) reproduced all three
baselines. The acceleration penalty recovered much of the selected hook
failure but hurt the broader hidden subset. The [new clips](benchmarks/blender-wrist-dynamics-confirm.json)
had no misses or layers below 10% for any method. Direction error was
1.27° for jerk and 1.46° with acceleration. Keep both new methods optional.

## Reproduce

Use the expanded MakeClothes renders and saved image-only sheets, the
three LPC helmet folds, and the [wrist study inputs](WRIST_CONSENSUS.md#use-and-reproduce).
The helmet evaluator fetches missing pinned Mana World files into
memory and checks their hashes. See the [Iris instructions](../hpc/README.md#triposr-geometry-pilot-on-iris)
for remote-only reconstruction.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/score_garment_skeleton.py
python3 -B scripts/score_helmet_styles.py
python3 -B scripts/score_wrist_dynamics.py
python3 -B scripts/confirm_wrist_dynamics.py
python3 -B -m pytest -q
```

For one aligned layer, supply a new output path. Use `--learned` with
one aligned U-Net tile to reproduce the combination. For pixel-art
helmets use `--category helmet` and omit `--joints`.

```sh
root=runs/mpfb-clothes-expanded/renders/slender
ref=$root/reference/neutral/front
PYTHONPATH=src python3 -B scripts/project_garment.py --category boots \
  --source "$ref/base.png" --joints "$ref/joints.json" --art "$ref/boots-mid.png" \
  --target "$root/holdout/crouch/front/base.png" --output /tmp/boots-crouch.png
```
