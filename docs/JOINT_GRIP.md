# Joint grip and direction refinement

**Result.** Joint refinement improved mean visible IoU on the 72 Blender cases from 31.15% to 35.94%. The two crop sources gave similar overall results. Correcting placement with the coarse input already recovered 4.50 percentage points. The additional 0.29 points from using original-frame crops varied in sign by seed and category.

| Visible IoU | Frozen relative-axis parent | Joint, 80 px input | Joint, original input |
|---|---:|---:|---:|
| Validation, 144 frames | 31.79% | 36.22% | 36.82% |
| Test, 72 frames | 31.15% | 35.65% | 35.94% |
| Test sword | 11.90% | 17.72% | 16.06% |
| Test axe | 11.13% | 15.66% | 17.65% |
| Test shield | 70.41% | 73.56% | 74.10% |
| Test seed 42 | 30.92% | 35.57% | 34.79% |
| Test seed 43 | 31.37% | 35.72% | 37.08% |

Both variants improved every test category in each seed. The original-input model improved 100 of the 144 paired frame-seed comparisons, worsened 32 and tied 12. The two seeds share the same 72 test frames. These are regression results on the previously inspected benchmark. They do not measure transfer to an independent collection.

## What changed

The [training script](../scripts/train_joint_grip.py) freezes the previous model. It retains the whole heatmap expectation and two local expectations around peaks at least four heatmap cells apart. At each location it combines a body crop, pooled context, local encoder features, reference marks, category and parent predictions. A shared head predicts corrections to both grip and projected axis, plus a confidence logit for that location.

Each crop spans 20% of the canvas and is sampled onto 40 × 40 pixels with bilinear interpolation. The coarse control samples the 80 × 80 input. The original-input variant samples directly from 384 × 384 training or 576 × 576 test bodies. Both use the same normalized positions. The control isolates the crop source. The comparison with the parent also includes additional training, a new objective and multiple hypotheses, so their individual contributions remain unresolved.

Using the [fixed settings](../configs/blender-joint-grip.json), each run sampled batches of 32 with replacement from 9,216 training rows for 800 updates. Each seed used the same initialization and sample sequence across crop sources. The loss combines grip and endpoint errors, displacement perpendicular to the target axis and directional disagreement. Closer initial centers get more supervision. The confidence target is a soft distribution based on initial distance to the true grip.

Checkpoints were selected every 100 updates by mean normalized grip and endpoint error on 144 validation cases. Seed 42 selected step 700 for both, seed 43 selected 800 for coarse and 700 for original input. The [evaluator](../scripts/measure_joint_grip.py) saves all predictions before scoring the masks. The neutral artwork, legacy secondary axes, affine warp, visibility model and thresholds are unchanged. Scores are frame means at alpha ≥128 with the same native resolution for predictions and targets.

## Where the gain comes from

| Test metric | Parent | Coarse | Original input |
|---|---:|---:|---:|
| Grip error, px | 14.31 | 9.93 | 10.20 |
| Transverse grip error, px | 10.69 | 6.38 | 6.59 |
| Direction error | 19.61° | 14.58° | 14.93° |
| Endpoint error, px | 43.80 | 32.22 | 32.72 |
| Absolute length error, px | 15.62 | 15.78 | 14.81 |
| Zero visible overlap out of 144 | 23 | 9 | 12 |
| Best visible IoU among three using the target | — | 37.78% | 39.12% |

The largest gains came in quarter view, from 30.96% to 38.86% for original-input crops. Front view moved from 31.33% to 33.01%. The coarse model removed all eight zero-overlap cases in the raised pose. Its remaining nine zero scores all came from recovery.

**Recovery remains the failure to investigate.** In this pose the original-input model still scores only 3.13% on swords and 1.81% on axes. Five frame-seed cases have zero visible overlap for all three choices, each in quarter-view recovery. In the broad-body example, the model points the item steeply upward while the target extends nearly horizontally. A better selector cannot recover a pose missing from its candidates. The six test poses are isolated rig states. Their file order provides no valid timeline for temporal refinement.

## Substituting individual predictions

A [post-hoc comparison](../scripts/measure_joint_components.py) recombines the original-input predictions with their frozen parent. Each row uses the same visibility calculation.

| Components used | Validation | Test |
|---|---:|---:|
| Parent | 31.79% | 31.15% |
| Corrected grip only | 36.48% | 33.19% |
| Corrected axis only | 33.41% | 32.57% |
| Both corrections, learned confidence | 36.82% | 35.94% |
| Both corrections, always use the strongest heatmap peak | 36.87% | 36.98% |

The confidence rule picked a best-scoring candidate (including ties) in 59 of 144 test observations. It chose the global mean 39 times, the first peak 105 times and the second peak zero times. Its training label rewards initial grip proximity, which can disagree with final visible overlap after both corrections. The fixed first-peak comparison was prompted by test behavior. Its validation lead is only 0.05 percentage points. Keep it as a control for a future experiment, with no change to the default.

Next, compare several directions at a shared grip against the current three location choices. Use the same budget, measure best available and selected **visible** IoU, and train selection on actual refined overlap where rendered training masks exist. Reserve new recovery poses, bodies and designs before choosing a rule. Validate temporal context separately on genuine clips.

## Reproduction

Run from the root with the existing Blender training and variation datasets, frozen relative-axis checkpoints and baseline fitter.

```sh
PYTHONPATH=src python3 scripts/train_joint_grip.py
PYTHONPATH=src python3 scripts/measure_joint_grip.py
PYTHONPATH=src python3 scripts/measure_joint_components.py
python3 -m pytest -q
```

[Measured results](benchmarks/blender-joint-grip.json) · [Component comparisons](benchmarks/blender-joint-components.json)

The checkpoints, predictions, frame scores and individual RGBA review layers are under `runs/blender-joint-grip/`. The training run reused precomputed features from the same frozen parents across both variants. The reproduction command computes those features in memory. Batched inference can introduce small numeric differences from single-frame parent inference. The evaluator checks the parent against saved scores with an absolute tolerance of 0.001 per case.
