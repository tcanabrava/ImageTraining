# Joint grip and direction prediction with a local heatmap

**The selected model raised mean visible IoU from 20.49% to 37.37% on new Blender clips.** The paired difference was +16.89 percentage points before rounding. Mean grip error fell from 8.07 to 2.02 pixels, and mean absolute direction error fell from 12.99° to 5.44°. All results here concern right-palm attachments. Production inference is unchanged.

## Confirmation on new bodies and motions

The [confirmation protocol](../configs/blender-palm-dense.json) uses three new body profiles, three camera positions, seven motions and four phases. The 252 clean frames each carry two existing designs and are scored with both model seeds. This gives 1,008 observations with substantial repetition. All rows use the same reference artwork, affine renderer, secondary-axis prior and learned visibility. The table shows visible alpha IoU at threshold 128, pixel errors at 576 × 576, angular error per frame and complete misses.

| Training and prediction | IoU | Grip | Perpendicular grip | Direction | Zero overlap |
|---|---:|---:|---:|---:|---:|
| Original paired model, 800 updates | 20.49% | 8.07 | 6.16 | 12.99° | 48 |
| Repeat wrist poses in studio, 800 | 20.21% | 7.20 | 5.20 | 12.69° | 16 |
| Pooled, original data, 2,000 | 22.29% | 6.13 | 4.46 | 11.47° | 15 |
| Spatial, original data, 2,000 | 31.29% | 2.95 | 2.03 | 7.76° | 1 |
| Pooled, expanded data, 2,000 | 28.19% | 4.50 | 3.03 | 8.31° | 5 |
| **Spatial, expanded data, 2,000** | **37.37%** | **2.02** | **1.14** | **5.44°** | **0** |

* The paired gain was +14.94 points for seed 42 and +18.83 for seed 43. Leaving out one motion at a time gives gains from +15.80 to +17.47 points. The two seed scores are averaged after scoring each prediction individually.
* Averaging over the two designs and seeds, overlap improved on 218 of 252 clean frames and 62 of 63 body, view and motion combinations. The exception was the low sweep on the second body in the reverse view, down 2.00 points. Its third phase lost 20.41 points.
* The new model improved 826 individual observations and hurt 182. Scores below 10% fell from 277 to 26. Only 217 reached 50%, up from 52. The minimum score was 1.62%. Zero complete misses still leaves many poor fits.
* On the new diagonal motion, overlap rose from 16.27% to 29.81%. Recovery rose from 11.23% to 34.65%. Quarter view remained the weakest camera at 33.30%, compared with 40.76% front and 38.06% reverse.
* On the three fixed-arm wrist sweeps, mean error in the angle turned from first to last frame fell from 18.05° to 9.22°. These 108 observations reuse 27 body, camera and arm combinations.

This tests new poses and profiles within the same graphics pipeline. Repeated phases, cameras and seeds do not establish precision on a population of arbitrary characters. The two designs are familiar from previous evaluations. Transfer to independent illustrations, other rigs, different lighting, pixel art and left-hand attachments remains untested.

## What changed

The [new refiner](../scripts/train_dense_palm.py) takes the same 80 × 80 crop around the frozen encoder’s strongest local grip peak. The crop covers 20% of the canvas. A convolutional network combines local image evidence with the frozen context and coordinates. It predicts a 20 × 20 probability map. The probability-weighted center gives the grip correction. Pooling features with that same distribution lets the direction head examine the predicted grip, alongside coarser spatial and global features.

The readout follows the differentiable expectation in [Nibali et al., Numerical Coordinate Regression with Convolutional Neural Networks](https://arxiv.org/abs/1801.07372). We supervise the map with a Gaussian of standard deviation 1.2 grid cells, using KL divergence weighted by 0.15. We omit this distribution loss when the true grip lies outside the range of grid centers. The geometric and paired wrist losses still apply. The model cannot move the grip beyond ±9.5% of the image width per coordinate. A bad initial crop remains a failure mode.

**Spatial supervision and more varied examples both helped.** At the same update count, the spatial model gained 9.00 points on the original data and 9.19 on expanded data versus the pooled model. Expanding the training set added 6.08 points to the spatial model and 5.90 to the pooled model. On the expanded data, [exchanging predicted components](../scripts/check_dense_components.py) yielded 30.98% with only the spatial grip and 33.58% with only the spatial axis. Averaging the two exchange orders assigns +3.29 points to grip and +5.89 to the projected axis, which includes length. The corresponding development gains on original data were +3.11 and +3.78.

The [extra training data](../scripts/dense_palm_features.py) add 3,456 clean poses from the eight training bodies, three cameras and 48 independently drawn arm configurations per body and camera, each with three wrist angles. This increases the original 3,648 clean images to 7,104 and design rows from 7,296 to 14,208. Each 2,000-step run draws 16 original design rows and eight pairs per batch. The expanded runs sample pairs from both wrist data sources. The new images also change lighting, framing, resolution and camera coverage. The gain cannot be attributed to sample count alone.

## Tests of competing explanations

The [development clips](../configs/blender-palm-loss.json) contain 96 clean frames from two other profiles, two cameras and six motions. We ranked 14 conditions by their mean visible IoU over both seeds on these clips. The spatial model with expanded data won at 37.85%. We recorded the rule and checkpoint hashes before scoring confirmation. The schedule and readout controls below were separate diagnostic runs outside selection.

**Training duration.** The [schedule control](../scripts/check_palm_schedule.py) used the original pooled network and data. Changing 800 updates to 2,000, including the longer cosine learning-rate schedule, helped more than doubling the wrist-pair count.

| Pooled model | Four pairs per batch | Eight pairs per batch |
|---|---:|---:|
| 800 updates | 17.91% | 17.79% |
| 2,000 updates | 24.74% | 24.30% |

**Readout.** The spatial and pooled architectures differ in several ways. To test the contribution of the expectation itself, the [readout control](../scripts/check_dense_readout.py) keeps the spatial backbone, map supervision, local feature pooling and shared initialization. It learns the grip from the final hidden vector instead. On the original data, using the expectation raised development IoU from 27.40% to 31.19%. Moving the crop center 20.16 px in each cardinal direction tests spatial stability while keeping the global encoder prediction fixed. This is a local stress test of the paper’s spatial generalization hypothesis. It differs from natural localization mistakes.

| Original data, 2,000 updates | Normal grip error | Shifted grip error | Output motion under shift |
|---|---:|---:|---:|
| Pooled | 8.59 px | 16.66 px | 14.27 px |
| Same spatial backbone with grip regression | 5.81 px | 11.13 px | 9.73 px |
| Spatial expectation | 4.04 px | 5.81 px | 4.39 px |

**Loss and sampling.** The [loss experiment](../scripts/train_palm_loss.py) matched the previous batch draws and reproduced the two saved baseline checkpoints tensor for tensor. We split the existing perpendicular penalty between grip and endpoint. The mask run adds the earlier differentiable silhouette and distance loss after step 400 on the 1,536 rows with rendered training masks. The [sampling experiment](../scripts/palm_sampling.py) maps clean images and neutral marks to the 384 px training canvas and training camera scale, then inverts the transform on predictions. It averages the center and four diagonal shifts of half an encoder pixel per coordinate. This requires known camera scale and five inference passes. The selected spatial model uses one native pass per seed.

| Mean visible IoU | Development | [Held](HELD_PALM.md) | [Crop](CROP_CENTERS.md) | [Wrist](WRIST_ROTATION.md) |
|---|---:|---:|---:|---:|
| Original 5 / 5 | 17.91% | 20.25% | 16.72% | 20.51% |
| Grip 9 / 1 | 19.43% | 17.65% | 15.36% | 19.46% |
| Endpoint 1 / 9 | 14.08% | 15.69% | 14.75% | 16.33% |
| With masks | 17.10% | 19.55% | 17.01% | 18.77% |
| Scale and shifts | 20.21% | 21.06% | 18.32% | 22.63% |
| Spatial, original | 31.19% | 29.71% | 23.93% | 31.23% |
| Spatial, expanded | 37.85% | 37.56% | 34.46% | 38.77% |

The three earlier sets are replays. The scale correction improved the mean but increased complete misses on Held from 16 to 20. The expanded spatial model had two complete misses on Crop. A separate control rendered the same 576 original wrist poses with evaluation resolution, lighting and framing. After undoing camera scale, the projected points agreed within 0.00002 world units. Replacing just those training rows yielded 18.45% on development and 20.21% on confirmation.

Two implementation errors interrupted evaluation. The identity inverse initially changed some float32 coordinates by up to 1.49 × 10⁻⁸. It now avoids subtracting and adding 0.5 at unit scale and reproduces baseline coordinates exactly. Checkpoint verification initially treated JSON paths as path objects and stopped before confirmation. Converting the paths, checking the same files and rerunning the original selection rule fixed it. Neither fix involved retuning the models.

[Spatial benchmarks and frozen selection](benchmarks/blender-palm-dense.json) · [Loss and sampling benchmarks](benchmarks/blender-palm-loss.json)

## Use the research predictor

The [command-line predictor](../scripts/predict_palm.py) takes square RGBA body frames and a clean neutral body of the same size. Supply the neutral grip and projected endpoint in pixels from the top left, increasing right and down. Enter the endpoint as an absolute pixel position. This example uses a neutral annotation from development.

```sh
root=runs/blender-palm-loss/fresh/fresh-0/front
PYTHONPATH=src python3 scripts/predict_palm.py \
    --model spatial_expanded --seed 42 \
    --reference "$root/neutral/base.png" \
    --grip 174.4771556854248 291.68359565734863 \
    --endpoint 108.57790660858154 212.4650115966797 \
    --output runs/blender-palm-dense/example.json "$root"/low-*/base.png
```

The output contains the predicted grip, endpoint, unit direction, projected length and checkpoint hashes. Use seed 43 for the second model. The command needs the relative-axis encoder and the corresponding trained refiner in their local run directories. The prediction path has no target masks, pose identifiers or rig landmarks. It returns coordinates only.

The [standalone check](../scripts/check_palm_cli.py) ran the selected model by reference on all 1,008 observations. Tiny numerical differences in the encoder can change a rounded 8-bit crop by one brightness level. The CLI pads its last batch to 24 for consistent inference. The frozen benchmark had a final batch of 12 distinct poses. Sixteen observations in that batch differed by over 0.001 px, with a maximum coordinate difference of 0.0955 px. Re-rendering the CLI output gave 37.3739% IoU versus 37.3741% in the benchmark, with zero complete misses in both.

Open `runs/blender-palm-dense/review.html` in a current browser to inspect all 1,008 confirmation observations. Both panels use the same crop. White marks shared pixels, teal shows missed target pixels and orange shows extra predicted pixels. Select **Largest losses** to inspect regressions. The file embeds the measured binary masks and works offline.

## Reproduction

Start from the [wrist training caches and checkpoints](WRIST_ROTATION.md#reproduction), [training mask cache](PALM_PLACEMENT.md), [earlier replay cohorts](HELD_PALM.md#reproduction), the local MPFB source cache and the existing frozen renderer. Run from the repository root with PyTorch, Pillow, NumPy and Blender. Development and confirmation have separate manifests. Rendering confirmation does not score it. Each scoring stage saves predictions before the target masks are opened. The selection step checks the development predictions and checkpoint hashes. A changed policy requires a separate run directory.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
sh scripts/blender_palm.sh --palm-loss
sh scripts/blender_palm.sh --studio 0 1 2 3
sh scripts/blender_palm.sh --studio 4 5 6 7
for first in 0 2 4 6; do
    sh scripts/blender_palm.sh --expanded "$first" "$((first+1))"
done
sh scripts/blender_palm.sh --confirm
for seed in 42 43; do
    python3 scripts/train_palm_loss.py "$seed" baseline grip end mask
    python3 scripts/dense_palm_features.py "$seed" studio
    python3 scripts/train_dense_palm.py "$seed" pooled studio
    python3 scripts/dense_palm_features.py "$seed" expanded
    for head in pooled spatial; do
        python3 scripts/train_dense_palm.py "$seed" "$head" original
        python3 scripts/train_dense_palm.py "$seed" "$head" expanded
    done
    python3 scripts/train_dense_palm.py "$seed" regressed original
    python3 scripts/check_palm_schedule.py --train "$seed"
done
python3 scripts/measure_palm_loss.py development held centers wrist
python3 scripts/measure_dense_palm.py original
python3 scripts/measure_dense_palm.py expanded
python3 scripts/measure_dense_palm.py select
python3 scripts/measure_dense_palm.py confirm
python3 scripts/measure_dense_palm.py replay
python3 scripts/check_palm_schedule.py
python3 scripts/check_dense_readout.py
python3 scripts/check_dense_components.py original
python3 scripts/check_dense_components.py confirmation
python3 scripts/check_palm_cli.py
python3 scripts/report_dense_palm.py
python3 scripts/palm_review.py
python3 -m pytest -q
```
