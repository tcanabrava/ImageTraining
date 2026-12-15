# Sharing right-palm geometry between equipment designs

The shared Cartesian model improved visible IoU on the repeated Blender regression set from **36.98% to 38.12%**. The increase came largely from cross-body placements. This model also produced more complete misses. Keep the existing inference path until a comparison on new poses and bodies establishes a reliable improvement.

## What changed

The [generator](../scripts/mpfb_equipment_designs.py) attaches sword and axe designs to the same palm. Their projected grip and direction coincide for a given character and camera. Their reference lengths can differ substantially. We can use that constraint without needing two designs at inference.

[Feature extraction](../scripts/palm_features.py) keeps the neutral grip and projected direction, with the unit vector rounded to four decimals to suppress export noise. It sets the reference axis length to 11% of canvas width and uses the frozen encoder's sword code for all right-palm placements. The network predicts one grip and axis. The decoder multiplies that axis by the actual neutral reference length divided by the canonical length. Only the two neutral 2D marks are needed for this conversion. The shared input check yielded one record per body image across all 3,072 training pairs and 24 regression pairs.

The [experiment](../configs/blender-palm.json) uses the frozen relative-axis encoder, strongest local peak, 40 × 40 original-image crop and the [joint model's](JOINT_GRIP.md) geometric loss. A single four-output head refines that peak. The item control retains design-specific reference marks and category codes. It controls for training a new palm-only head at one peak. The older peak baseline was trained on three hypotheses including shields and used a different checkpoint criterion.

| Model | Validation palms | Regression palms | Sword | Axe | Overall with fixed shields |
|---|---:|---:|---:|---:|---:|
| Previous peak | 20.75% | 18.21% | 17.64% | 18.77% | 36.98% |
| Item Cartesian control | 21.99% | 15.33% | 14.98% | 15.68% | 35.06% |
| Shared Cartesian | 24.91% | 19.92% | 20.57% | 19.26% | 38.12% |
| Shared polar | 23.18% | 18.88% | 19.69% | 18.06% | 37.43% |
| Shared polar with masks | 24.14% | 18.95% | 19.57% | 18.33% | 37.48% |

All values are mean visible alpha IoU. Only the first numeric column is validation. Each training run uses the same 6,144 palm rows with 800 updates of 32 examples drawn with replacement. Within each seed, all variants use identical row draws. Each seed and variant selects its own checkpoint from steps 400, 600 and 800 by mean visible IoU on 96 validation palm frames. The validation set has only one body per category. Each regression seed evaluates 48 palm frames and 24 shields. Both seeds evaluate the same images. The 96 palm observations share 24 distinct body, pose and camera combinations. The shield uses a left-forearm attachment and stays at the previous 74.53%.

## What improved and what broke

| Palm model | Grip error | Direction error | Length error | Endpoint error | Zero overlap |
|---|---:|---:|---:|---:|---:|
| Previous peak | 11.61 px | 18.50° | 20.42 px | 42.77 px | 10/96 |
| Item Cartesian | 12.73 px | 21.06° | 19.34 px | 45.29 px | 10/96 |
| Shared Cartesian | 12.42 px | 15.98° | 14.40 px | 38.17 px | 13/96 |
| Shared polar | 10.76 px | 15.09° | 16.45 px | 35.05 px | 9/96 |
| Shared polar with masks | 11.11 px | 15.30° | 16.29 px | 35.48 px | 9/96 |

* Sharing improved the matched Cartesian control in both seeds. Relative to the older peak, seed 42 rose from 16.53% to 20.23% and seed 43 fell from 19.88% to 19.61%. Front view improved by 4.84 points while quarter view lost 1.42. Validation complete misses rose from 11 to 24 in 192 observations.
* The polar head rotates the parent's vector by a learned angle and independently scales its length by a positive factor. In recovery it reduced mean grip error from 28.02 to 22.60 px and angular error from 52.92° to 34.99°. IoU remained only 4.69%, with seven complete misses in 16 observations. On advance, overlap fell from 31.46% to 20.56%.
* For image supervision, 1,536 rows have full artwork. After step 400 these rows add 0.25 times soft IoU loss plus 0.10 times the predicted-alpha-weighted mean distance to target foreground in canvas units. Geometry-only rows retain their landmark losses. The polar runs had identical model weights at step 400 for each seed. Both selected step 800. Image supervision added 0.96 points on validation and 0.07 on regression. It did not resolve recovery.
* The [training warp](../scripts/palm_masks.py) transfers the legacy projected basis, including its shear and width. It samples the neutral alpha bilinearly onto a 128 × 128 grid with box-filtered targets. Thin details may be undersampled. The [evaluator](../scripts/measure_palm.py) uses the existing native bicubic warp and learned visibility. It saves predictions before scoring, reads the regression PNGs back for measurement and verifies each baseline score against the earlier run.

## Which component helped?

After seeing the primary results, I [swapped predicted grips and axes](../scripts/check_palm.py) across the three models. Each column supplies both direction and projected length. Rows supply only grip. Every combination uses the same legacy secondary-axis prior and learned visibility. Diagonal entries reproduce the original scores. No target is used to assemble a prediction.

| Grip source, regression palms | Previous axis | Shared Cartesian axis | Shared polar axis |
|---|---:|---:|---:|
| Previous peak | 18.21% | **21.54%** | 19.18% |
| Shared Cartesian | 16.39% | 19.92% | 18.78% |
| Shared polar | 17.10% | 19.53% | 18.88% |

The shared Cartesian axis improved all three rows. Keeping the previous grip with that axis gave **39.20% overall** with unchanged shields. It improved palms from 20.75% to 24.18% on validation, where the fully shared Cartesian model still scored higher at 24.91%. Regression palm misses remained at 10 of 96.

| Regression subset | Previous peak | Previous grip and shared Cartesian axis |
|---|---:|---:|
| Sword | 17.64% | 22.00% |
| Axe | 18.77% | 21.08% |
| Seed 42 | 16.53% | 22.05% |
| Seed 43 | 19.88% | 21.03% |
| Front | 15.90% | 21.16% |
| Quarter | 20.51% | 21.91% |
| Advance | 31.46% | 29.37% |
| Recovery | 2.60% | 3.67% |

Excluding cross-body, the fully shared Cartesian model fell from a 1.71-point gain to a 1.00-point loss relative to the previous peak. With the previous grip retained, the gain stayed positive under all six single-pose exclusions, ranging from 1.32 to 4.42 points. These correlated subsets measure sensitivity. The best combination was identified after inspecting this benchmark, so it remains exploratory. It also requires both predictors and preserves the older grip's design dependence.

For a new evaluation, fix the previous grip plus shared Cartesian axis as a control before scoring fresh clips. Include advance, recovery and large wrist rotations, with multiple bodies per design. Test explicit wrist and elbow supervision against the remaining transverse grip errors. The current comparison uses the same legacy visibility and secondary-axis checkpoint as [the earlier audit](FITTING_IOU_AUDIT.md), with its existing exposure to prototype variants.

The [anatomical supervision follow-up](PALM_ANATOMY.md) evaluates this combination on fresh motions and measures how the predicted axis responds to isolated wrist rotation.

## Reproduction

The commands require the existing Blender datasets, relative-axis parents, frozen fitter and [joint experiment](JOINT_GRIP.md#reproduction) predictions and component scores. The optional `palm` dependencies include SciPy for training distance maps. Run from the repository root.

```sh
export PYTHONPATH=src
python3 scripts/palm_masks.py
for seed in 42 43; do
  python3 scripts/palm_features.py "$seed" || exit 1
  python3 scripts/train_palm.py "$seed" || exit 1
done
python3 scripts/measure_palm.py
python3 scripts/check_palm.py
python3 -m pytest -q
```

[Training and evaluation summary](benchmarks/blender-palm.json) · [Component exchanges and pose exclusions](benchmarks/blender-palm-exchange.json)

Local checkpoints, masks, predictions, per-frame comparisons and scored regression PNGs are under `runs/blender-palm/`. The exchange uses those frozen predictions and records scores without exporting another set of images.
