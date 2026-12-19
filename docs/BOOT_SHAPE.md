# Which boot model fits the drawing?

The [depth shell](BOOT_ORACLE.md) worked well on boots made from the
body mesh. It failed on footwear with its own geometry. On 600 synthetic
layers from four new designs, the shell missed **67.09 visible pixels
per layer**. Choosing between the shell and two rounded solids reduced
this to **34.18**. The choice uses only the neutral drawing and its
aligned body. The predicted joints are unchanged.

## Why the comparison changed

The earlier boots were displaced sections of a MakeHuman surface.
The shell fitter has a similar construction. A thick sole or an
upturned toe can extend beyond anything it predicts. Averaging that
undersized silhouette with a good transfer can erase visible edges.

For the new test we built footwear from [independent meshes](../scripts/loft_boots.py).
The first three designs use cross sections to form a square toe with
a thick sole, an upturned point and a flared cuff. The fourth uses
overlapping chamfered armor plates. The shoe follows the foot and the
shaft follows the shin. The renderer uses the same bodies, cameras,
poses, lighting and side labels as the [previous study](BOOT_ORACLE.md).
It does not enforce contact between the soles and a floor.

We used Bank to develop the new model. Planted repeats the three
designs on a different motion and two bodies. The armor test on Hop
uses a different construction. We fixed the selection rule before
looking at the armor scores. The motions were known from earlier
experiments. There are 12 frames per clip, five cameras per body and
multiple designs per pose. The layers are correlated.

## Methods and visible pair IoU

All methods share the [refined leg poses](FOOT_REFINEMENT.md).
The first column is the earlier 60/40 transfer before adding depth.
Each subsequent model averages its depth-tested coverage with that
transfer at equal weights.

| Inputs | Before depth | Previous shell | Allow zero offset | Flexible shell | Rounded solids | Selected |
|---|---:|---:|---:|---:|---:|---:|
| Original boots, 720 layers | 74.19% | 78.45% | 78.35% | 79.02% | 71.52% | **78.45%** |
| Bank, 180 new layers | 80.07% | 73.78% | 75.15% | 81.28% | 84.01% | **84.01%** |
| Planted, 360 new layers | 81.09% | 73.57% | 75.43% | 82.35% | 84.61% | **84.61%** |
| Hop, 60 armor layers | 84.17% | 76.24% | 76.12% | 81.68% | 85.68% | **85.68%** |
| Four new designs, 600 layers | 81.09% | 73.90% | 75.42% | 81.96% | 84.54% | **84.54%** |

- **Previous shell.** Fit a displaced surface at least 2 cm outward
  from each leg. Including zero in that search recovers only part
  of the loss.
- **Flexible shell.** The [diagnostic fitter](../scripts/boot_shape.py)
  can also reshape toe length, toe lift, sole depth, upper shaft
  width and forefoot width. It did well on the original boot family
  but fell below the pre-depth result on armor.
- **Rounded solids.** The [new fitter](../scripts/boot_solids.py)
  rounds two subdivided cubes into superellipsoids. It rotates the
  shoe about the ankle and aligns the shaft with the shin. Three
  rounds of coordinate descent fit ten shared parameters to the
  neutral silhouette. The search adjusts dimensions, toe lift, flare,
  lateral offset and roundness.
- **Selected.** Compare squared neutral alpha error after depth
  testing. The solid model also pays 0.15 times the sum of squared
  changes from its initialization in units of its initial step sizes.
  Ties favor the previous shell. Keep the decision fixed for every
  frame. The flexible shell and zero-offset controls are excluded.
  The fitter receives no design identifier, true angles or target
  equipment.

The selector chose the shell for all 60 original references and
the solids for all 50 new ones. The selected model had the higher
clip-average pair IoU for 57 of the 60 original references and
50 of the 50 new references. Scores use alpha at least 128 on a
96 × 96 canvas. Pair IoU ignores side. Side IoU counts an incorrect
label as an error for both boots.

## Gains and regressions

| Four new designs | Pair IoU | Side IoU | Missed px per layer | Extra px per layer |
|---|---:|---:|---:|---:|
| Before depth | 81.09% | 76.27% | 39.26 | 23.30 |
| Previous shell | 73.90% | 70.01% | 67.09 | 17.71 |
| Selected | 84.54% | 79.48% | 34.18 | 15.81 |

The previous shell was a weak baseline on this family. The selected
fit beat it on 598 layers and lost on two. Against the stronger
pre-depth transfer it improved 466 layers and hurt 134. Armor gained
only 1.51 points over that transfer, with 34 gains and 26 losses.
The original 720 layers reproduced the previous pair and side IoUs
and kept the original shell output.

## Stress tests

**Placement.** We moved each new Bank boot outward by 4 cm in the
bind pose, then rendered the same 180 layers. The selector still chose
solids in all 15 references. Pair IoU was 82.68%, compared with 75.47%
for the shell and 80.55% before depth. This weakens the explanation
that lateral placement alone caused the result. We exclude this
repeat from the main totals.

**Coarse reference art.** We replaced the neutral boot alpha with
a binary mask. At 48 × 48 we averaged each 2 × 2 block, thresholded
at 0.5 and repeated each result to return to the original grid.
The bare motion, landmarks and evaluation targets stayed at 96 × 96.

| Reference | Before depth | Previous shell | Selected | Changed choices vs clean |
|---|---:|---:|---:|---:|
| Original designs, binary 96 | 73.22% | 78.20% | 78.17% | 2/60 |
| Original designs, binary 48 | 68.35% | 74.34% | 74.06% | 6/60 |
| New designs, binary 96 | 80.49% | 75.99% | 84.15% | 0/50 |
| New designs, binary 48 | 77.79% | 75.16% | 81.60% | 0/50 |

Both shape and rig binding changed between the two design families.
The new solids share the rigid foot and shin assumption of the new
meshes. We have no evidence yet for soft boots, mismatched pairs,
artist-drawn silhouettes or texture fidelity. Binary downsampling
only tests sensitivity to edge resolution.

The [ankle binding follow-up](BOOT_BINDING.md) holds geometry fixed
and varies the weights attaching each boot to the foot and shin.

## Reproduce

Use the [turn fitter setup](BOOT_TURN.md). The optional `--boot-shape`
includes foot refinement and the full depth blend. It replaces
`--boot-depth` on the command line. The default and no-turn fallback
are unchanged. For a turning clip, `shape.json` records the decision
and the two neutral fit costs. The costs are specific to the drawing.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/project_boot_turn.py --boot-shape --leg-occlusion \
  --source neutral/base.png --joints neutral/joints.json \
  --art neutral/boots.png --output tracked poses/*.png
python3 -B scripts/score_boot_shape.py
python3 -B -m pytest -q
```

The [evaluator](../scripts/score_boot_shape.py) writes the [report](benchmarks/boot-shape.json)
and `runs/boot-shape/review.html`. It needs the expanded clothing cache,
Blender with MPFB and a C++ compiler. Renders use temporary space for
one motion at a time. In the viewer, choose **planted → Worst loss**
to inspect the cuff error in frame 06. Turn off **Show errors** to
see left and right labels.
