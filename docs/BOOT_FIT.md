# When the boots change sides

A boot can follow the wrong leg even when both ankles are close to
their true locations. In a projected stride the ankles can exchange
horizontal order. The original outline fit can keep the toes in their
starting order, and correcting just the ankles can stretch a boot across
the gap. We tested the ankle estimates, the pixel motion and the choice
of when to trust the image model separately.

The [next experiment](LEG_TRACK.md) fits two articulated 3D legs,
compares independent fits with tracking and tests how to separate
boots that overlap in the reference.

## Which joints matter?

On the [original 72 layers](benchmarks/boot-fit.json), the
[garment projector](EQUIPMENT_FOLLOWUP.md) scored 69.77% visible IoU.
Replacing just the fitted knee pair with the Blender coordinates gave
71.13%, the ankles 76.27% and the toes 70.13%. Using all true joints
gave 78.08%. Moving the two boots separately with those same true
joints gave 81.46%. These substitutions are diagnostic. Only the
neutral reference needs landmarks at prediction time.

With estimated joints, splitting alone scored 73.79%, correcting joints
alone 73.51%, and doing both 77.60%. Mean ankle error fell from 1.145
to 0.556 pixels at 96 × 96. We tried kernel widths 5, 10 and 20 and
selected width 5 and knee plus ankle correction during development
on known mid-height boots. The replay is a development result.

[Calibration](../scripts/boot_fit.py) uses two legs, two training
profiles, two views and 18 training poses plus neutral, giving 152 leg
examples. We collect 21 × 21 alpha patches around the reference and
estimated ankle, the estimated motion of knee, ankle and toe scaled
by 0.35, and the neutral foot vector scaled by 0.7. Kernel ridge
regression with a Gaussian kernel and penalty 0.05 predicts knee and
ankle offsets from training joints. It uses no garment pixels. We
leave toe positions unchanged. At inference each reference pixel
belongs to the leg with the larger total bone weight. For each
destination pixel, we sample each boot separately using its ankle
translation and the changing shin and foot vectors. Where both
samples contribute, we take the more opaque RGBA sample.

## Comparing the choices

Visible IoU is the mean per-layer intersection over union of alpha
masks at 0.5. Each frame has the same ankle, mid and tall designs.
The U-Net was trained on ankle and tall boots. All three are familiar
from earlier evaluations. The old blend averages the original warp
and U-Net in premultiplied RGBA. The new blend substitutes the
corrected independent projection. Routing chooses one entire layer.

| Study | Frames | Layers | Old blend | U-Net | Corrected projection | New blend | Routing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Replay](benchmarks/boot-fit.json) | 24 | 72 | 75.87% | 73.63% | 77.60% | **79.28%** | 77.60% |
| [New poses](benchmarks/boot-fit-confirm.json) | 36 | 108 | 60.28% | 61.26% | 66.91% | 65.60% | **70.04%** |
| [Mirrored motions](benchmarks/boot-fit-mirror.json) | 8 | 24 | 56.23% | 53.39% | 57.71% | 57.62% | **59.63%** |
| [Paired steps](benchmarks/boot-crossing.json) | 24 | 72 | 43.40% | 52.79% | 45.78% | 49.74% | **57.86%** |
| [Wider camera test](benchmarks/boot-views.json) | 64 | 192 | **59.49%** | 52.71% | 57.55% | 59.03% | 57.85% |

**Order of experiments matters.** The [first new test](../configs/blender-boot-fit.json)
specified the new blend versus the old one. It improved 79 layers
and worsened 29. Boundary F1 rose from 46.63% to 50.38%. Mean ankle
error fell from 3.826 to 2.152 pixels. Reflecting the inputs for
rightward neutral feet only during joint correction reduced that
error to 1.663 pixels, yet projection IoU slipped from 66.91% to
66.34%. On a [separate set](../configs/blender-boot-mirror.json)
reflection helped, from 57.71% to 58.82%.

In the 108-layer test the corrected projection beat the U-Net
73.80% to 61.54% when the true ankles kept their order. When they
changed sides it lost 42.79% to 60.26%. This observation motivated
[routing](../scripts/boot_crossing.py). Its first three rows above
are retrospective. It chose the U-Net on all eight crossed frames
and two of the other 28 frames in the 108-layer test. On the small
mirrored set one layer lost 28.00 points against the old blend.

## A separate test of the fallback

We fixed the [paired-step protocol](../configs/blender-boot-crossing.json)
before scoring. If either the usual correction or its camera-normalized
version predicts signed horizontal ankle spacing at most 25% of the
neutral spacing, including reversed order, use the U-Net. Otherwise use
the usual corrected projection. Only the normalized check reflects
inputs, and only if the mean reference toe is more than one pixel to
the right of its ankle. We froze all predictions before loading target
joints and target clothing. True crossing means the sign of the ankle
x difference changed from the reference.

| True order | Frames | Old blend | U-Net | Corrected projection | Routing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reversed | 12 | 35.07% | 56.17% | 32.02% | 56.17% |
| Preserved | 12 | 51.73% | 49.41% | 59.55% | 59.55% |

The rule chose the U-Net on exactly the 12 reversed frames. A simpler
repair, swapping the initial toes if that minimized the distance
between initial and corrected ankles after camera normalization,
scored 51.32%. The normalized projection alone scored 49.10%.

Routing beat the old blend on 67 layers and lost on five, by at most
5.46 points. Layers below 10% fell from four to zero. Both had zero
complete misses. Boundary F1 rose from 33.39% to 42.04%, and absolute
premultiplied RGB error normalized by foreground fell from 0.4224 to
0.2905. Versus the U-Net alone, routing gained on 26, lost on 10 and
tied on 36. On the right oblique view it trailed the U-Net 58.68%
to 59.12%. The 72 layers share body frames and six poses. These are
synthetic tests of placement with aligned art and a marked reference.

## Where the rule failed

We kept the rule unchanged for [eight new leg poses](../configs/blender-boot-views.json)
on two more bodies. Each camera contributes 48 layers. The rule found
only 2 of 14 reversed frames, with zero false alarms. Routing lost to
the old blend on 101 layers and won on 91. The worst loss was 34.00
points for ankle boots in the second pose from the left at 70°. No
method had a layer below 10%. Boundary F1 slipped from 43.13% to 42.13%
even as normalized RGB error fell from 0.3337 to 0.2701.

| Camera | Old blend | U-Net | New blend | Routing |
| --- | ---: | ---: | ---: | ---: |
| Left 20° | 65.07% | 46.42% | 63.37% | **69.88%** |
| Right 20° | **68.26%** | 56.00% | 64.20% | 65.15% |
| Left 70° | 51.05% | 49.15% | **52.89%** | 49.43% |
| Right 70° | 53.57% | **59.26%** | 55.64% | 46.93% |

Would perfect crossing detection solve this? Using the true order to
select the U-Net on all 42 crossed layers and the corrected projection
on the other 150 gives 59.45% using the unrounded subgroup means.
That essentially ties the old blend. This diagnostic uses target
labels. It shows why improving ankle order alone is insufficient on
these views. Keep routing optional. A useful next test would compare
the two foot assignments over adjacent frames and score temporal
stability alongside mask overlap.

## Use and reproduce

From the repository root, use the [expanded MakeClothes inputs](MPFB-CLOTHES-PILOT.md),
including the training renders, evaluation sheets, MakeClothes files,
MPFB 2.0.18 cache and expanded image-only checkpoint. The confirmation
scripts use Blender and a RAM-backed `/tmp`. They discard new renders
and write only the JSON reports. The replay verifies previous mean
scores and checks each saved U-Net tile against fresh inference.
Every alpha byte matched. Five RGB channel values differed by one
level, so we used the saved tiles for that comparison.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/score_boot_fit.py
python3 -B scripts/confirm_boot_fit.py
python3 -B scripts/confirm_boot_fit.py --mirror
python3 -B scripts/confirm_boot_crossing.py
python3 -B scripts/confirm_boot_crossing.py --views
python3 -B -m pytest -q
```

For one layer, supply an aligned 96 × 96 U-Net prediction for this
pose and design as `$tile` and choose a new output file.

```sh
root=runs/mpfb-clothes-expanded/renders/slender
ref=$root/reference/neutral/front
PYTHONPATH=src python3 -B scripts/project_garment.py --category boots \
  --source "$ref/base.png" --joints "$ref/joints.json" --art "$ref/boots-mid.png" \
  --target "$root/holdout/crouch/front/base.png" --learned "$tile" \
  --boot-fit route --output /tmp/boots-routed.png
```

Use `--boot-fit split` for independent projection without calibration.
The `calibrated`, `canonical` and `route` modes require 96 × 96 tiles
and fit the correction once per process from the training renders.
Use `calibrated` with `--learned` for the new blend or omit `--learned`
for pure projection. The `canonical` option applies the camera correction
to the projection itself. Omitting `--boot-fit` keeps the original
projector. The standard inference command is unchanged.
