# Finding a grip inside a flat silhouette

**On 63 new flat clips the full-body fallback improved visible IoU from 43.04% to 44.24% and reduced complete misses from 20 to 2.** When the previous tracker puts the grip well inside the silhouette, the fallback uses a second model's whole-body estimate for position, orientation and shape together. It leaves all other frames untouched. Using the full-body estimate everywhere scored only 27.88%.

The gain concentrated in the front view. Leave the default tracker on for general use. To try the frozen rule, add `--method interior` to the [flat clip command](TEMPORAL_PALM.md#use-and-reproduce) after reproducing this experiment. It needs the previous checkpoints, both new arm checkpoints and `runs/blender-palm-arm/selection.json`. The [fitter](../scripts/fit_temporal_palm.py) marks every substituted frame with `full_body` and `review` in `placements.json`. Studio mode and the editor are unchanged.

## Measurements

| Flat input | Previous IoU | New IoU | Mean grip error in px | Mean direction error | Complete misses |
|---|---:|---:|---:|---:|---:|
| Development, 756 layers | 40.74% | 42.45% | 3.43 → 2.81 | 5.16° → 4.69° | 16 → 2 |
| Confirmation, 756 layers | 43.04% | 44.24% | 3.89 → 2.81 | 5.60° → 4.61° | 20 → 2 |
| Confirmation, 148 interior layers | 22.82% | 26.80% | 10.32 → 6.61 | 10.37° → 7.63° | 13 → 0 |
| Confirmation, 608 other layers | 47.96% | 48.48% | 2.33 → 1.88 | 4.44° → 3.88° | 7 → 2 |

The previous tracker reproduced every development score exactly. The frozen selection was `fallback_global`. The local refinement variant `fallback_refined` scored 42.08% in development and 44.83% on confirmation. We kept the original choice. All three profiles and both designs improved on average. After averaging the two designs per frame, 61 frames improved, 31 worsened and 286 were unchanged. Across clips the counts were 20, 11 and 32. The switch fired on 70 of 74 interior frames and 22 of 304 other frames.

* Front IoU increased from 39.09% to 45.77%. Quarter fell from 41.16% to 40.26% and reverse fell from 48.86% to 46.68%. On the last frame of the third profile's reverse sweep the grip was genuinely interior, yet switching increased grip error from 2.1 to 16.4 px and direction error from 2.2° to 24.5°. Averaged across designs this cost 55.40 IoU points. Being far from an edge is insufficient evidence that the first estimate failed.
* The two remaining misses were on the fifth reverse reach frame of the first two profiles. The fallback stayed off both times. On both frames the old direction was within 4° but the grip was over 22 px away. Neither was an interior grip.
* On the [earlier native 384 px replay](../scripts/check_temporal_palm.py), flat IoU fell from 39.55% to 38.77% and complete misses rose from two to four. Hard-edge IoU fell from 51.55% to 51.37%, with zero misses either way. Each subset has only 32 layers. In a separate check, the command's fitting function exported 252 confirmation layers on the first new profile. Every switch matched the benchmark and the largest absolute transform difference was below 0.00023.
* To isolate input resolution, we [downsampled](../scripts/check_arm_resolution.py) the same new neutral and target alpha images to 384 px with Lanczos, scaled both marks, then returned estimates to 576 px for the original rendering and scoring. Only one of 378 switch decisions changed. At lower input resolution the fallback still improved IoU from 43.30% to 44.26% and reduced misses from 18 to 2. The front gain and oblique losses persisted. Reducing the input resolution alone did not reproduce the older regression. This test does not cover changes in native rasterization or output resolution.

## Did the extra joint labels help?

The data support using a second estimate selectively. They provide no consistent evidence that adding joint labels improved mean IoU. With the earlier tracker's orientation and shape held fixed, the arm model's direct grip scored 39.62%, the matched control scored 39.78% and extrapolating from predicted elbow and wrist scored 38.01% on confirmation. Inside the silhouette, elbow error averaged 1.46 px but wrist error averaged 5.17 px. Extending the estimated forearm increased grip error to 7.59 px versus 6.74 px for direct grip prediction. Extending from the true joints yielded 2.01 px.

**Additional control after selection.** We applied the exact same switch to the full-body control trained without auxiliary joint labels, combining already scored predictions. It reached 42.74% in development and 45.22% on confirmation, with 31.11% on the interior subset. It had five complete misses on confirmation versus two for the frozen selection. This comparison was added after the selection decision and cannot replace the primary result.

## How much error comes from direction?

The following diagnostics substitute rig labels one at a time into the old tracker's fit. They preserve predicted length, shear, width and visibility processing. These numbers require privileged information.

| Information substituted | Overall IoU | Interior IoU |
|---|---:|---:|
| None | 43.04% | 22.82% |
| Position extrapolated from true elbow and wrist | 46.49% | 35.70% |
| True position | 48.01% | 36.07% |
| True direction | 53.08% | 30.19% |
| True position and direction | 65.33% | 62.92% |

On interior layers, fixing both adds 40.10 points. The gains for each alone sum to just 20.63 points. Correcting a turn helps much more when it pivots around the right point. Even with both correct, the remaining shape and visibility errors matter. The results only cover synthetic bodies, two familiar designs and one renderer.

## What the silhouette can tell us

A hand in front of the torso can disappear completely when we discard shading. The outside contour may still show the elbow. We tested whether learning to locate the arm improves the grip estimate, whether we can extrapolate from the elbow through the wrist and whether either approach improves the final layer.

The [training audit](../scripts/arm_data.py) hashes the two alpha channels supplied to the global network. Of 14,784 pairs of current and neutral frames, 462 had a duplicate at 128 × 128. Rechecking the original alpha pixels and canvas sizes found 458 examples in 161 duplicate groups. Of those, 439 were interior grips. Two labels on an identical input differed by **78.31°**. Increasing the input resolution alone would separate very few of these examples.

We calculated the best possible constant angle per duplicate group by minimizing the sum of absolute wrapped angle differences. Even with access to the labels, this averages **9.33°** error across those 458 examples, weighted by example count. This bound applies only to a deterministic single-frame predictor of direction from these two alpha channels on this subset. It says nothing about frames with a unique input, extra shading or informative neighbors.

## Experiment

* **Input and labels.** The [new network](../scripts/train_arm.py) takes current and neutral silhouettes at 128 × 128. It uses a multiscale convolutional network and four 32 × 32 spatial probability maps. The expected coordinates and spatially weighted features feed the orientation head together with global features. Both variants learn grip position, screen direction and a 3D orientation matrix. One also learns projected shoulder, elbow and wrist locations. For the control, the other three attention maps have no joint labels.
* **Training.** Both variants use the same 14,784 cached poses, initial weights and minibatch draws for each of seeds 42 and 43. Each run takes 3,200 AdamW steps. Of each 32 examples, 24 are uniform draws and eight come from the 2,281 interior examples. We call a point interior when every pixel center within 2.2% of canvas width has alpha of at least 128. At 576 px this is a radius of 12.67 px. This is a measure of distance from a silhouette boundary. It cannot tell which surface is in front.
* **Position.** We keep the [previous tracker's](TEMPORAL_PALM.md) orientation and shape and substitute the mean grip from either network or the extrapolated grip from the predicted joints. The latter is wrist + 0.33656 × (wrist − elbow), with a single scalar fitted by least squares on normalized training coordinates.
* **Joint prediction.** We also track each network's own position and orientation, either directly or after applying the previous local refiner to three crops centered and oriented by the new prediction. A further option runs the tracker between the previous and newly refined trajectories. Tracking never crosses a clip boundary. For each of these comparisons, `_control` denotes the version trained without auxiliary arm labels.
* **Conditional use.** A fallback substitutes a new estimate only if the previous tracker's predicted grip passes the interior test. The hybrid uses the arm model directly there and its locally refined version elsewhere. Only the evaluation split into interior and remaining grips uses target positions.
* **Selection.** We rank 16 automatic rules, including keeping the previous tracker, by mean visible IoU on the 54 flat clips from the earlier temporal study. We freeze the choice, checkpoint hashes and extension coefficient before scoring [63 new clips](../configs/blender-palm-arm.json). These combine three new profiles, three cameras and seven motions, each with six ordered frames. Two familiar designs share each clean frame. There are 378 clean frames and 756 scored layers in each set. Repeated frames, designs and clips sharing a rig are correlated.
* **Scoring.** Both bodies are flattened to gray 153 while retaining their alpha. Each design supplies aligned neutral artwork and two marks. The [evaluation](../scripts/measure_arm.py) saves all candidate transforms before opening target masks. Only scoring uses the target landmarks and renders the additional diagnostic variants. All fits share the same visibility model. The [benchmark](benchmarks/blender-palm-arm.json) includes the complete automatic and diagnostic results.

## Reproduction

Start with the training data, landmarks, rendered clips and checkpoints from the [previous study](TEMPORAL_PALM.md#use-and-reproduce). The new runs use the same Blender and Python environment. Run from the repository root.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
sh scripts/blender_palm.sh --arm
python3 scripts/arm_data.py
for seed in 42 43; do
    for mode in arm grip; do
        python3 scripts/train_arm.py "$seed" "$mode"
    done
done
python3 scripts/measure_arm.py development
python3 scripts/measure_arm.py select
python3 scripts/measure_arm.py confirmation
python3 scripts/check_temporal_palm.py --interior
python3 scripts/check_arm_resolution.py
python3 scripts/measure_arm.py report
python3 scripts/review_arm.py
python3 -m pytest -q
```

Open `runs/blender-palm-arm/review.html` to compare the previous tracker and the frozen selection. The [review script](../scripts/review_arm.py) renders both again and checks each visible IoU against the saved score. The page can be filtered by motion, body, camera and design. White shows overlap, teal shows missing pixels and orange shows extra pixels.
