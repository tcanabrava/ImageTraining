# Reading the hand in a rotated crop

**The fitter with two neutral marks reached 59.41% mean visible IoU on new Blender clips.** With full neutral geometry and three rotated crops, the selected model reached 60.86%, up 25.24 percentage points over the [previous spatial model](SPATIAL_PALM.md) on the same frames. The previous benchmark used different poses and scored 37.37% on its own cohort. Production inference is unchanged.

## Confirmation on new poses

We rendered three new profiles, three cameras, eight motions and five phases at 576 × 576. Each of the 360 clean frames carries the same two familiar designs, scored with both seeds. The 1,440 observations share frames and motion sequences. The table averages scores after rendering each seed separately. Visible IoU uses the learned visibility model and an alpha threshold of 128. Grip and endpoint errors are in pixels.

| Method | Visible IoU | Grip | Direction | Endpoint | Zero overlap |
|---|---:|---:|---:|---:|---:|
| Previous spatial model | 35.62% | 2.54 | 6.95° | 13.69 | 6 |
| Screen-aligned grip and direction | 49.31% | 1.05 | 2.62° | 9.38 | 4 |
| Rotated grip and direction | 50.14% | 1.04 | 2.93° | 9.48 | 6 |
| Rotated with more data, direction only | 48.30% | 2.54 | 2.67° | 9.14 | 4 |
| Same model, grip and direction | 51.08% | 0.99 | 2.67° | 9.19 | 4 |
| Same model, also width and shear | 55.13% | 0.99 | 2.67° | 9.19 | 4 |
| Same model, also length | 59.61% | 0.99 | 2.67° | 4.77 | 4 |
| Two marks, retain original length | 54.90% | 0.99 | 2.67° | 9.19 | 5 |
| **Two marks, estimate relative length** | **59.41%** | **0.99** | **2.67°** | **6.38** | **4** |
| Three crops, grip and direction | 51.83% | 0.95 | 2.59° | 9.10 | 4 |
| **Three crops, full neutral geometry** | **60.86%** | **0.95** | **2.59°** | **4.48** | **4** |

* The full model improved unoccluded IoU from 37.34% to 62.28%. Its visible gain was +25.02 points for seed 42 and +25.45 for seed 43. Omitting one motion at a time gives +24.44 to +26.11 points. The weakest camera was quarter at 50.74%. The diagonal motion scored 49.94%.
* After averaging designs and seeds, overlap improved on 346 of 360 frames and all 72 body, camera and motion groups. The largest frame loss was 12.67 points on the final diagonal phase of the third profile in front view. Of 1,440 individual observations, 1,320 improved, 116 regressed and four tied. Scores of at least 50% rose from 276 to 1,015. The two-mark fitter improved 347 frames and reached at least 50% on 1,000 observations.
* Rotation helped mean overlap modestly compared with screen-aligned training. It did **not** consistently improve direction. The screen-aligned control had lower direction error than the matched rotated model. Across the three fixed-arm sweeps, first-to-last turn error fell from 9.06° to 3.55° with the full model. The screen-aligned control reached 2.89°.
* Averaging the two seeds’ predictions **before** rendering yielded 38.05% for the spatial model and 61.23% for the full model. This separate ensemble costs two model passes and still had two complete misses.
* These clips use the same Blender rig, lighting and two designs as the development set. The results are specific to right-palm placement. Transfer to independent illustrations and pixel art remains untested.

Open `runs/blender-palm-projection/review.html` to inspect the paired visible masks, including regressions. The [aggregate measurements](benchmarks/blender-palm-projection.json) include all conditions and the selection record.

## Where the previous fit lost overlap

We [replayed](../scripts/check_palm_projection.py) all 1,008 observations from the [spatial experiment](SPATIAL_PALM.md). We compared the projected silhouette before visibility masking, so the occlusion model could not change these measurements. The original prediction reproduced the stored IoU on every observation. Each row substitutes exact target information into the same fitted layer. Width is the signed component perpendicular to the primary axis. Shear is the component parallel to that axis.

| Exact information substituted | Unoccluded IoU |
|---|---:|
| None | 39.11% |
| Grip | 39.89% |
| Direction | 53.16% |
| Length | 40.81% |
| Shear | 40.13% |
| Width | 40.35% |
| Width and shear | 41.44% |
| Direction and length | 56.09% |
| Grip, direction and length | 60.10% |
| Full rig projection | 69.88% |

Direction alone recovered 14.05 points. It mattered particularly for the narrow design, which rose from 40.22% to 60.12%. The wider design rose from 38.00% to 46.21%. Fixing width and shear helped by 2.33 points with the original predictions and 9.78 points once both projected endpoints were exact. These effects interact. Copying the neutral width and scaling shear with length scored just 33.91%. The full rig result describes this specific affine warp of one reference. A different rendering method could score higher.

## Local grip, direction and orientation

The [local network](../scripts/palm_projection.py) reads a 48 × 48 window spanning 9% of the canvas, about 52 native pixels at evaluation. The frozen spatial model supplies the center and initial angle. Rotating the sampling grid aligns the estimated axis with the horizontal. The network predicts a local grip correction, a 2D direction and three camera-space unit axes. The [inference code](../scripts/refine_palm.py) returns these to the original coordinates and projects the estimated matrix onto a proper rotation using singular value decomposition. The 2D direction drives the image angle. The rotation supplies foreshortening, signed width and shear.

Training uses perturbed rig labels to simulate the first model’s errors. The center jitter has standard deviation 0.5% of the canvas per coordinate, clipped at 2.5 standard deviations. Angular jitter has standard deviation 0.22 radians (12.6°). Sampling starts from an integer crop of the original pixels to avoid double interpolation. At evaluation the center and angle come from the frozen prediction. The predictor receives no target annotations, masks or item pixels. The two designs share a palm pose. Training checks that their normalized axes and grip agree before keeping one sample per clean frame.

Each run uses 3,200 updates of 48 samples, two seeds and the same learning rate schedule. The screen-aligned and rotated controls use the same 7,104 clean images and matched draws. The larger run adds 7,680 studio renders on the same eight training profiles with four camera angles and 240 independently sampled arm and wrist configurations per profile and angle. The original extra sweeps used three fixed wrist settings. The new data change both pose coverage and the mix of resolutions and lighting. The experiment cannot isolate the effect of image count.

There are two ways to construct the affine transform.

* With the **neutral rig**, we know the reference axes and the camera scale. Their lengths give the size of the design in the absence of foreshortening. Applying the predicted rotation gives a projected target basis. The grip and direction controls keep the old secondary-axis estimator.
* With **two marks**, we also run the local model on the clean neutral body at the annotated grip and angle. We use a thickness-to-width ratio of 0.21, rounded from the mean across 16 training variants. In coordinates parallel and perpendicular to the primary axis, write the projected secondary axis as (s,w). For a primary length ratio r, the relative transform scales the transverse coordinate by w_target / w_source and adds (s_target − r × s_source) / w_source times that coordinate to the longitudinal displacement. This cancels the unknown physical width. We compare using the original predicted length with using the ratio of predicted foreshortening factors. An incorrect thickness ratio, a nearly end-on neutral pose or a mistaken reflection can still distort the result.

## Selection and controls

We ranked 14 conditions on [96 development frames](../configs/blender-palm-loss.json) by mean visible IoU over both designs and seeds. We froze hashes for all checkpoints and predictions before scoring the [new clips](../configs/blender-palm-projection.json). The development baseline reproduced all earlier per-frame measurements. Each value below scores each seed separately before taking the mean. Three crops means averaging predictions in canvas coordinates after sampling at the initial angle and at offsets of ±0.16 radians. All three crops come from the same frame.

| Development method | Visible IoU | Mean angle error |
|---|---:|---:|
| Previous spatial model | 37.85% | 5.96° |
| Screen-aligned local grip and direction | 48.67% | 2.46° |
| Rotated local grip and direction | 50.73% | 1.72° |
| Rotated with more data, grip only | 39.09% | 5.96° |
| Same model, direction only | 49.04% | 1.58° |
| Same model, grip and direction | 51.43% | 1.58° |
| Same model, also width and shear | 56.20% | 1.58° |
| Same model, also length | 60.52% | 1.58° |
| Three crops, grip and direction | 51.98% | 1.47° |
| Three crops, full neutral geometry | **61.48%** | **1.47°** |
| Two marks, retain original length | 55.78% | 1.58° |
| Two marks, estimate relative length | **57.88%** | **1.58°** |

The other two full-projection controls scored 56.61% with a screen-aligned crop and 59.39% when rotated. Additional training data raised this last value by 1.13 points. Most of the gain came from the local prediction and projection change. The two-mark comparison uses one crop. Its difference from the three-crop winner also includes this sampling difference.

**Does the network read hand pixels?** We [rotated only the starting estimate](../scripts/check_palm_angle.py) while keeping grip and length fixed. The same large single-crop model saw either the actual hand, a constant gray body with the original alpha or a blank image. We used one design per frame because both share the same palm direction. All numbers are absolute angular errors in degrees, averaged across seeds.

| Initial perturbation | Before | Hand pixels | Silhouette | Blank |
|---|---:|---:|---:|---:|
| −20° | 19.14 | 2.49 | 8.62 | 16.35 |
| −10° | 10.08 | 1.79 | 5.69 | 8.05 |
| 0° | 5.96 | 1.58 | 4.46 | 6.83 |
| +10° | 11.93 | 1.90 | 5.10 | 14.59 |
| +20° | 21.22 | 2.59 | 7.98 | 24.01 |

The silhouette retains useful information. Internal shading substantially improves recovery here. An uninformative crop can worsen the original estimate.

**Are some poses indistinguishable?** [Hashing decoded grayscale and alpha](../scripts/check_projection_split.py) found 14,747 distinct inputs among the 14,784 training frames. No exact matches crossed the training, development or confirmation splits. The older 576-frame wrist set contains 19 groups of identical inputs with a shared neutral reference, covering 54 frames. The 3,456-frame expansion adds one group of three. No duplicate inputs occurred in the additional 7,680 frames or either evaluation split.

In the older wrist set, the 51 matching pairs disagree by 15.05° on average. For example, in train-00/view-1/geometry-004 the hand lies inside a flat silhouette. The first and last direction labels differ by 46.56°. A deterministic single-frame predictor with the same neutral marks must give both the same answer. The local training crop can still differ because it uses perturbed annotations. We retained the original examples. This finding motivates temporal cues or explicit uncertainty when the hand disappears. It does not explain the entire evaluation error.

## Earlier benchmarks

We [replayed](../scripts/replay_palm_projection.py) the frozen choices after selection. The 384 px validation frames include two other designs and variations in material and antialiasing. Each style has only 64 observations. Body, camera and design vary with style, so these differences alone cannot identify the cause. The older regression set uses the familiar two designs.

| Visible IoU | Spatial | Full neutral geometry | Two marks |
|---|---:|---:|---:|
| 384 px, studio | 46.31% | 59.37% | 60.34% |
| 384 px, flat | 32.01% | 35.75% | 34.92% |
| 384 px, hard edges | 35.53% | 46.83% | 45.87% |
| 384 px, all | 37.95% | 47.32% | 47.04% |
| 576 px, 48 regression layers × 2 seeds | 34.05% | 53.41% | 52.65% |

Complete misses on the 384 px replay fell from nine to eight. Flat shading alone saw an increase from four to five. The improvement on studio renders is a poor guide to expected performance on flat sprites.

## Use the two-mark fitter

The [research command](../scripts/fit_local_palm.py) takes an unoccluded neutral RGBA layer aligned to its clean body, plus clean target frames on the same square canvas. Enter an absolute grip and projected axis endpoint in pixels from the top left. The output includes numbered, aligned RGBA layers with learned visibility and a placements.json file in input order. Use a separate output directory per run. It requires the local checkpoints and selection file.

```sh
root=runs/blender-palm-loss/fresh/fresh-0/front
PYTHONPATH=src python3 scripts/fit_local_palm.py \
    --reference "$root/neutral/base.png" \
    --art "$root/neutral/tapered-longsword/unoccluded.png" \
    --grip 174.4771556854248 291.68359565734863 \
    --endpoint 108.57790660858154 212.4650115966797 \
    --category sword --seed 42 \
    --output runs/blender-palm-projection/example "$root"/low-*/base.png
```

The [standalone verification](../scripts/check_local_palm.py) ran the command’s fitting function separately for each neutral reference and read back 1,440 exported PNGs. The measured IoU was 59.4102% versus 59.4106% in the benchmark, with four complete misses in both. The standalone and benchmark runs batch frames differently. In 85 observations at least one of the six transform values differed by over 0.001, with a maximum absolute difference of 0.1345 rounded upward.

## Finding suspicious frames

All four zero-overlap results for the full model come from seed 42 on two reverse-view reach frames of the second profile, repeated for both designs. The initial grip was 107.21 and 45.05 pixels away. Both true grips fell outside the roughly 52-pixel-wide local crop. Seed 43 finished within half a pixel on both.

After seeing these failures, we tested flagging any frame where the seeds disagree by at least half the local crop width. On the new set this flags five of 360 clean frames and catches all four complete misses. It catches only 10 of the full model’s 28 scores below 10%. On the 384 px replay it catches three of eight complete misses. This is a retrospective review aid. A flag cannot tell which seed is correct, and both seeds can make similar mistakes.

Run the fitter with both seeds in separate directories and compare the resulting files. The [comparison](../scripts/check_palm_disagreement.py) reports numbered layers and distances without consulting target masks.

```sh
PYTHONPATH=src python3 scripts/check_palm_disagreement.py \
    run42/placements.json run43/placements.json --output flags.json
```

## Reproduction

Start from the [spatial experiment](SPATIAL_PALM.md#reproduction), including its development and confirmation artifacts, the clean training renders, the frozen encoder, visibility model and cached MPFB sources. The confirmation renders can be prepared early. The selection step checks development hashes and refuses to overwrite a different policy. The report writes a [compact benchmark](benchmarks/blender-palm-projection.json) and checks the overlap of every exported review layer.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
python3 scripts/check_palm_projection.py
python3 scripts/palm_projection.py base
for first in 0 2 4 6; do
    sh scripts/blender_palm.sh --projection "$first" "$((first+1))"
done
sh scripts/blender_palm.sh --projection-test
python3 scripts/palm_projection.py continuous
python3 scripts/check_projection_split.py
for seed in 42 43; do
    for mode in base screen large; do
        python3 scripts/palm_projection.py "$mode" --seed "$seed"
    done
done
python3 scripts/measure_palm_projection.py development
python3 scripts/measure_palm_projection.py select
python3 scripts/measure_palm_projection.py confirm
python3 scripts/check_palm_angle.py
python3 scripts/replay_palm_projection.py
python3 scripts/check_local_palm.py
python3 scripts/report_palm_projection.py
python3 -m pytest -q
```
