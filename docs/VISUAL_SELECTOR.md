# Can the body and candidate silhouette tell us when to rotate?

**Keep the strongest heatmap peak as the baseline.** The visual selector learned something from the local body image, but it made costly changes to already good placements. Its validation improvement did not transfer reliably to the 72 regression frames. The experiment leaves production inference unchanged.

## Measurements

Mean visible alpha IoU for the planned run, selector seed 42. The last column uses the target to choose the best of three directions. All other columns are automatic.

| Set | Fixed peak | In-sample control | Cross-fitted selector | Best direction |
|---|---:|---:|---:|---:|
| Validation | 36.87% | 37.67% | 37.60% | 43.71% |
| Regression | 36.98% | 37.67% | 36.51% | 41.39% |
| Sword | 17.64% | 19.44% | 19.17% | 24.55% |
| Axe | 18.77% | 19.03% | 18.22% | 23.59% |
| Shield | 74.53% | 74.53% | 72.15% | 76.03% |

The final three rows split the regression set by category. Each frame appears twice, once per upstream model seed. The 144 regression observations share 72 equipment frames and just 24 distinct body, pose and camera combinations. Validation has 144 frames and 288 observations. These are the same cases used in the [earlier comparison](ORIENTATION_BANKS.md), including the analysis that identified the fixed peak.

* **Cost of switching.** Validation favored rotations in both conditions. The cross-fitted scorer required a predicted gain above 0.02. It changed 66 of 144 regression decisions, helping 30 and hurting 34. Its sword gain of 1.52 percentage points was smaller than its shield loss of 2.38 points. The control required a gain above 0.10 and changed 27 decisions, helping 14 and hurting 11. Removing the thresholds drops their respective means to 35.46% and 35.39%. The two policies differ in both training data and selected threshold.
* **Pose dependence.** The control gained 4.42 points on turn alone. Excluding turn, its mean gain across the remaining five poses was −0.06 points. The cross-fitted policy lost 4.71 points on advance. Excluding advance changes its mean gain from −0.47 to +0.38 points. These exclusions measure sensitivity after evaluation. Both poses belong in the benchmark.
* **Body context.** I replaced the two body channels with the corresponding crop from each of the other five poses, matching predictor, body, camera and design. I kept the original candidate masks, including their learned trimming. This changed 43.6% of cross-fitted decisions and lowered mean overlap from 36.51% to 35.07%. The control changed 25.3% and fell from 37.67% to 36.73%. Both scorers respond to the body. The artificial mismatch also changes local alignment and cannot show which anatomical cues they use.
* **Limits of rotation.** Even perfect direction selection within this list leaves nine observations at zero overlap. All central crops contained candidate pixels. The [geometry audit](FITTING_IOU_AUDIT.md) shows why correcting direction at a displaced grip can still miss a narrow silhouette.

## Experimental controls

The [configuration](../configs/blender-visual-selector.json) holds four of eight training bodies out at a time. For each half and upstream seed (42 and 43), I retrained the grip heatmap, relative axis and joint refiner on 4,608 rows from the other half. Each chain supplied placements for 288 held examples. The control uses the original models trained on all eight bodies. Both selectors see the same 576 rendered examples and two predictors, yielding 1,152 training observations each.

The held-body split applies to those three placement stages. The shared legacy model for secondary axes and visibility saw all eight training profiles. The smaller training pool also changes estimator quality. Cross-fitting reduced mean central overlap from 43.76% to 40.73%, still above the regression value of 36.98%. Validation also informed the placement checkpoints. The experiment cannot isolate memorization from changes in training size, design, pose or camera.

Every candidate shares a crop centered on the refined strongest peak, 32% of the canvas width resampled to 48 × 48. A shared convolutional network sees the clean body's alpha-weighted grayscale and alpha plus one rendered visible candidate alpha. It predicts full-frame visible IoU. Training uses 400 batches of 24, paired horizontal flips, squared error and four times the squared error in predicted differences from the central candidate.

The two lists each contain three choices. They share the central placement, giving five unique renders. One list varies the attachment and the other rotates around the central grip by ±15°. Candidates are scored independently. The [validation procedure](../scripts/train_visual_selector.py) chooses a switching threshold per list, including keeping the central placement throughout, then the better list. Both policies save decisions before joining regression labels. The [replay](../scripts/check_visual_selector.py) renders all 144 cross-fitted selections and checks each saved PNG against its recorded IoU.

## Replication after inspecting the first result

I repeated the full selector training and validation choice using seeds 42 through 46, keeping the placements fixed. Seed 42 reproduced the original choices. The means include it once. These repeats measure variation with initialization, batch sampling and augmentation on a fixed dataset.

| Training predictions | 42 | 43 | 44 | 45 | 46 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| In-sample | 37.67% | 36.98% | 35.90% | 37.52% | 36.92% | 37.00% |
| Cross-fitted | 36.51% | 36.98% | 36.73% | 36.05% | 36.97% | 36.65% |

Both seed 43 policies kept the fixed peak everywhere. None of the five cross-fitted runs beat that rule. The control's average advantage was 0.016 percentage points. The changing validation choices and the concentration of the original gain in one pose make a production change hard to justify.

The next experiment should measure whether joint changes to grip and direction can recover the missing silhouettes on new clips. Keep the same three-render budget and report the best available overlap and automatic selection separately, especially for recovery. Include multiple bodies per design in validation so a single body's error cannot determine the threshold for an entire category.

## Reproduction

Start with the Blender assets and the saved train, validation and test banks and scores from [the orientation experiment](ORIENTATION_BANKS.md#reproduction). Run from the repository root.

```sh
export PYTHONPATH=src
for fold in 0 1; do
  for seed in 42 43; do
    python3 scripts/crossfit_attachments.py "$fold" "$seed" || exit 1
  done
done
python3 scripts/render_selector_inputs.py validation test train held --workers 5
python3 scripts/train_visual_selector.py train
python3 scripts/train_visual_selector.py held
python3 scripts/train_visual_selector.py evaluate
python3 scripts/check_visual_selector.py
python3 scripts/repeat_visual_selector.py
python3 -m pytest -q
```

[Primary results and policies](benchmarks/blender-visual-selector.json) · [Body swaps and PNG replay](benchmarks/blender-visual-diagnostics.json) · [Repeated training and pose exclusions](benchmarks/blender-visual-repeats.json)

The local directory `runs/blender-visual-selector/` contains the checkpoints, decisions, crops, scores and exported selections under `seed-*/<frame>/selected.png`.
