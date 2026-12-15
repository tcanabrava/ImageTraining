# Three grip locations versus three directions

The extra directions improved candidate coverage. **Neither learned selector beat the strongest heatmap peak on the regression set.** Keep that simple rule as the comparison for future experiments. No production behavior changed.

| Visible IoU | Strongest peak | Selected location | Best location | Selected direction | Best direction |
|---|---:|---:|---:|---:|---:|
| Training clips | 43.76% | 44.75% | 47.78% | 44.28% | 49.56% |
| Validation | 36.87% | 37.27% | 42.12% | 36.94% | 43.71% |
| Regression set | 36.98% | 36.53% | 39.12% | 36.11% | 41.39% |
| Sword | 17.64% | 16.41% | 19.86% | 16.09% | 24.55% |
| Axe | 18.77% | 18.79% | 21.27% | 17.75% | 23.59% |
| Shield | 74.53% | 74.39% | 76.22% | 74.49% | 76.03% |

“Best” uses the target to measure the highest available score in each list. Only the strongest peak and selected columns represent automatic choices. The last three rows break down the same regression set. Both seeds use the same frames, so 144 frame-seed comparisons represent 72 cases and only 24 distinct body, pose and camera combinations. The earlier [joint experiment](JOINT_GRIP.md) identified the strongest peak on this set. This comparison therefore measures regression behavior.

## Controlled comparison

The [protocol](../configs/blender-orientation.json) fixes the original-input joint checkpoints for seeds 42 and 43. Both lists begin with the refined estimate at the strongest local heatmap peak. The location list also uses the global expectation and the second local peak, each with its own refined direction and length. The orientation list instead rotates the first peak's axis by ±15° around the same grip, preserving projected length. The two three-candidate lists share one render. We score every render with the same neutral artwork, projected secondary axes, visibility model and native visible alpha IoU.

Training uses 576 of 2,304 rendered training examples, with two phases of each eight-frame clip, cycling by body, view and clip. The other 6,912 geometry-only examples lack target layers. We train a separate two-output regressor per list, pooling the two frozen predictors. Inputs are the first peak's frozen features, three pose estimates and their differences. Targets are each alternative's **rendered visible IoU minus the central IoU**. The regressors train for 400 updates with batches of 32. The labels come from training designs that the joint predictors have already seen. The 1,152 training observations therefore include correlated, in-sample predictions.

On 144 validation frames we choose a minimum predicted improvement per list and then the higher scoring list. Both selected zero margin. Validation favored locations by 0.33 percentage points. The resulting location policy scored 36.53% on the regression set, below the fixed peak by 0.45 points. The test decisions were written before scoring the test layers.

## What failed

* A rotation offered an improvement on 72 of 144 regression observations. The selector switched 19 times, improving four, worsening ten and tying five. Choosing among locations improved 35 and worsened 40 of 81 switches. Neither selector consistently predicts the sign of a small change.
* The directional selector was conservative even during training. It switched 134 times in 1,152 observations, although 544 had a better alternative. This is consistent with uncertain predictions averaging gains and losses. The experiment does not isolate whether the main cause is missing visual evidence, training distribution or the regression objective.
* Directional alternatives raise the best attainable mean by 2.27 points over location alternatives, but all three directions miss the mask on nine observations versus five for locations. Seven of the nine occur in recovery. A local angular search cannot reliably compensate for a misplaced grip or a large orientation error.
* In the raised pose, changing direction could reach 35.14% from 29.33%. The selector never switched. In the turn pose it changed four predictions and made all four worse. The pooled result hides these distinct errors.

A useful next control is to generate out-of-fold placement errors and score the candidate itself, including the local body patch and rendered candidate silhouette. Compare this against the fixed peak and the current regressor on new clips. Keep an explicit recovery set and report how often all three proposals miss, alongside mean overlap.

The [visual selector follow-up](VISUAL_SELECTOR.md) tests the local patch and silhouette with held-body placement errors on the same regression cases. A comparison on fresh clips remains open.

## Reproduction

The commands use the existing Blender data, parent checkpoints, joint checkpoints, and saved validation and test predictions. Run from the repository root.

```sh
export PYTHONPATH=src
python3 scripts/measure_orientation_banks.py --split train validation
python3 scripts/train_orientation_selector.py calibrate
python3 scripts/measure_orientation_banks.py --split test
python3 scripts/train_orientation_selector.py score
python3 -m pytest -q
```

[Benchmark and hashes](benchmarks/blender-orientation.json) · [Candidate generation](../scripts/measure_orientation_banks.py) · [Selector training](../scripts/train_orientation_selector.py)

The output directory `runs/blender-orientation/` contains the predictions, labels, selected policies, decision records and per-frame results. The first run used cached training features from the joint experiment. The reproduction path rebuilds those features in the original batch order. Validation and test check the recomputed joint options against the saved placements before rendering.
