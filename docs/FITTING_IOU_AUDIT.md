# Where equipment overlap disappears

15 December 2026 · Diagnostic replay of the working tree based on 9301828, including its newer placement experiments.

**The Blender model usually loses the silhouette before visibility is applied. The Mana World transfer loses precision twice, once when the donor is registered and again when candidate poses are sampled. Some cels also require a different motion for the new item.** These conclusions come from replacing one prediction at a time, checking the saved PNGs, and searching the native pixel grid. The experiments below reuse already inspected sets. They measure failure mechanisms and give exploratory results. They cannot establish performance on a new collection.

![Overlap by displacement, supplied labels and animation phase](benchmarks/fitting-iou.png)

In the top right panel, “Basis” supplies all projected rig axes and “Best view” also uses the target mask to pick among three source poses. In the lower panels, only “Donor” is the original automatic result. The other bars show what a perfect selector could retrieve from each list.

## 1. Blender — the average hides two different tasks

The relative-axis checkpoint produces 31.15% mean visible IoU. Its three equally weighted categories score **11.90%, 11.13%, and 70.41%**. The first two average 11.51%. The shield contributes three quarters of the summed overlap scores. The earlier 78.83% result in the [384-layer study](benchmarks/mpfb-equipment-variations.json) uses rig guides, three references, approximate body depth and a different mix of designs. It answers a different question.

### Substitute known geometry on the same frames

I replayed both seeds on the 72 cases, holding the source, renderer and legacy guide fixed. G replaces the predicted mount with its rig position. D replaces direction, L replaces projected length. Combinations use the same predicted components for everything left unspecified. The table compares **unoccluded** masks at 576 × 576, before any learned trimming. Each column covers 24 frames repeated across two seeds.

| Supplied information | Sword | Axe | Shield |
|---|---:|---:|---:|
| Original relative-axis prediction | 13.05% | 11.62% | 72.62% |
| L | 13.47% | 13.26% | 73.55% |
| D | 19.09% | 16.91% | 76.79% |
| G | 23.14% | 18.27% | 78.14% |
| DL | 19.98% | 23.47% | 78.12% |
| GL | 23.39% | 22.23% | 79.99% |
| **GD** | **56.42%** | **34.55%** | **86.40%** |
| GDL | 60.18% | 48.00% | 90.04% |
| Full rig basis, neutral artwork | 68.16% | 64.90% | 96.02% |
| Full basis, best of three references by target IoU | 81.45% | 80.98% | 97.79% |

The errors interact. On swords the gain from G and D together exceeds the sum of their isolated gains by **27.23 percentage points**. Correct length adds only 0.42 points to the direct sword prediction. On axes it adds 1.64 points initially and 13.45 after G and D are corrected. That explains why the latest head could halve pooled length error while barely beating the starting fit. Optimizing length while position and direction remain wrong often moves pixels through empty space.

There is also a second, independent rendering problem. [The guide correction](../scripts/train_mpfb_weapon_guides.py) transforms the old secondary axes along with the new primary axis. It preserves the prior transverse width. [The affine renderer](../scripts/measure_mpfb_equipment_variations.py) uses the secondary projections for apparent width, shear and handedness. Two perfect landmarks still leave those properties uncertain. The primary vector actually delivered after the scale clamp matched the requested exact vector to numerical precision here. Supplying the full rig instead recovers **16.90 points on axes**. Choosing the most compatible of three drawings adds another 16.08. These are target-assisted comparisons. The best-of-three result is a measured opportunity within this renderer, not an automatic reference-selection result or a universal ceiling.

### Visibility is a secondary loss here

| Compared with the same visible target | Sword | Axe | Shield |
|---|---:|---:|---:|
| Direct warp, skip trimming | 11.80% | 10.99% | 69.46% |
| Direct warp, learned trimming | 11.90% | 11.13% | 70.41% |
| Exact GDL, learned trimming | 58.04% | 46.41% | 87.37% |
| True full artwork, skip trimming | 91.99% | 93.71% | 94.19% |
| True full artwork, learned trimming | 94.11% | 95.57% | 95.70% |

[Visibility inference](../scripts/mpfb_equipment_learning.py) can remove alpha inside body support. It cannot restore absent pixels. The last two controls show why high visibility scores are possible even for a weak rule. Most full artwork is visible already. A separate occlusion study should score errors specifically where body and gear intersect.

### Why some poses collapse

* The mean grip miss is 17.81 px for swords and 17.93 for axes. Its mean absolute component **across** the true axis is 13.95 and 14.31 px. The corresponding shield values are 7.19 and 3.80. Mean angle errors are 26.03°, 22.16° and 10.64°. Even an isolated 5° error at a projected radius of 110 px moves the endpoint about 9.6 px sideways.
* I translated each true binary mask and compared it with itself, averaging horizontal and vertical shifts with foreground area preserved. At 8 px the respective overlaps are 29.90%, 36.47% and 75.56%. At 16 px they are 15.01%, 18.17% and 57.28%. Shape sensitivity explains part of the category gap. The landmark errors themselves are also larger.
* On the same two bodies, the sword grip miss goes from 11.27 px frontally to 24.34 in quarter view. The axe goes from 11.40 to 24.46. On **recover** the two visible scores fall to 0.54% and 0.10%, with about 36 px of grip error and 65° and 54° of direction error. On **advance** the same items reach 24.14% and 28.22%. Inspect recover and raised separately before accepting an aggregate gain.
* [The heatmap model](../scripts/train_attachment_shortlists.py) sees two 80 × 80 grayscale/alpha bodies, two source marks and a category code. It gets neither the target item pixels nor adjacent frames. On a 576 canvas one input pixel spans 7.2 px and heatmap centers are 14.4 px apart. The Gaussian training width is 13.25 native px. Soft averaging permits subpixel estimates, so stride is **not** a hard accuracy limit. The axis head samples local features at that same estimated grip while keeping the encoder and grip frozen. A bad estimate can affect both outputs. A resolution ablation is still needed to attribute a causal loss to resizing.
* I decoded the same grip logits three ways. Global expectation, highest cell, and expectation within 2.5 cells of the peak yielded 17.81 / 15.76 / 15.14 px on swords and 17.93 / 16.47 / 15.43 on axes. The local rule worsened validation sword error from 12.15 to 12.75 in 576-equivalent pixels. This is a coordinate probe only. Changing decoding alone leaves large misses.
* [The generator](../scripts/render_mpfb_equipment_training.py) alternates prototype sets by body index. After filtering, 9,216 examples share 3,072 body/view/pose slots. Each training body has only one retained design per category. Validation has **one body per category**. Profile 08 supplies all swords and shields, profile 09 all axes. There are just 24 clean test slots across three designs. The camera, scale, pose distribution, body and design change together. Category-wise validation cannot distinguish a body-specific effect from a design effect. The shared legacy checkpoint also saw variants of the test prototypes, as disclosed in the manuscript.

## 2. The Mana World — an invisible tie in the donor fit

The [pinned XML replay](../scripts/measure_mana_world_chop_transfer.py) uses four matching phases at 140 ms, with cel IDs 94–97 and 103–106. The target layers are separate from the body. The left/right poses are useful checks of coordinate handling, but they overstate the variety of artwork. **All eight right-facing binary target masks match a reflected left-facing mask exactly** after a two-pixel shift right, plus one pixel up on the first axe cel only. This concerns silhouettes, not RGB or the whole dressed frame. Keep the two facings together in any resampling or split.

### Why a nearly perfect donor can transfer badly

[fit_silhouette](../scripts/measure_lpc_tool_swing.py) takes the first strict improvement in an increasing angle sweep. It searches every 10°, then every 2° within ±8° of one coarse winner. Integer rotation with nearest-neighbor sampling makes the objective discontinuous and sometimes flat. Multiple continuous poses can rasterize to the same short sprite. Their longer counterparts can differ by several pixels.

On the first left donor cel, **−92°, −91°, −90°, −89° and −88°** all maximize donor overlap at the same translation. The original sweep takes −92°. Moving to −90° changes the transferred longsword from 77.19% to 100% without improving the donor score at all. The reflected donor ties from +88° to +92°. Choosing +90° raises its longsword from 76.52% to 99.02%. The current first-winner rule introduces a directional bias even on symmetric plateaus.

I tested a deterministic alternative. Search the **donor alone** every degree and every integer translation within ±44 per axis. Sort all maxima by signed angle, x and y, then take either the first or the middle entry (upper middle for even counts). Apply the usual pivot adjustment. No held item target participates in these choices. Both rules are post-hoc. The middle entry is a diagnostic heuristic, especially fragile for disconnected peaks or angles crossing ±180°.

| Automatic transfer | Existing | Dense, first | Dense, middle |
|---|---:|---:|---:|
| Validation walk, 48 cels | 20.63% | 18.21% | 27.34% |
| Validation regular attack, 16 | 28.85% | 29.67% | 29.62% |
| Validation two-handed attack, 16 | 50.17% | 50.17% | 50.12% |
| Equal mean across validation actions | 33.22% | 32.68% | 35.69% |
| Chop longsword, 8 | 61.58% | 64.21% | 69.87% |
| Chop axe, 8 | 28.93% | 30.41% | 32.20% |
| **Chop, all 16** | **45.26%** | **47.31%** | **51.04%** |

The 3.73-point difference between the last two columns on chop comes entirely from the first phase in both directions. The original no-regression rule would reject this change on the two-handed action. Keep the original result in the manuscript. A fresh test should check circular plateau centers and carry separate peaks forward when orientations disagree.

### How much the shortlist misses

I held the original donor fixed, then scored the same item drawing against its target at every integer degree and integer translation in the search window. These are **target-assisted maxima**. Scores use 160 × 160 alpha masks at 128. The FFT overlap at the starting pose agrees with the exported PNG, and each full-grid maximum agrees with a separate direct render.

| Candidate coverage | Longsword | Axe | All |
|---|---:|---:|---:|
| Original donor only | 61.58% | 28.93% | 45.26% |
| Original 175, ±8 px in steps of 4 and seven angles | 65.28% | 53.75% | 59.52% |
| Fine 175, ±2 px in steps of 1 and ±6° in steps of 2 | 84.28% | 51.53% | 67.91% |
| Original extent, dense translation only | 69.96% | 67.23% | 68.59% |
| Original extent, dense angle only | 81.62% | 62.85% | 72.23% |
| Original extent, dense both, 34,969 poses | 84.98% | 79.34% | 82.16% |
| Full ±44 px about standing, all 360°, 2,851,560 poses | 84.98% | 82.57% | 83.78% |

The original grid uses angle offsets 0, ±15°, ±30°, ±60°. Just densifying within the same extent recovers **22.64 points**. Extending to the full window adds 1.62 more. The published 83.18% target search uses a coarse-to-fine sweep, so it can miss the discrete maximum. The original [wider equal-budget grid](benchmarks/mana-world-placement-stages.json) sacrifices precision and scores 55.72%.

A four-pixel shift of the *correct* longsword mask against itself leaves just 18.70% overlap on average. A two-pixel shift leaves 43.81%. In the [per-cel results](benchmarks/fitting-iou-chop.json), a maximizing pose for every longsword is within one pixel per coordinate and 7° of the donor. The local grid commonly jumps over it. The fine grid also improves validation attack coverage from 41.08% to 49.06% and two-handed coverage from 52.78% to 62.70%, but reduces walk from 44.32% to 32.30%. A single narrower grid would discard useful alternatives.

**The second axe cel is a different puzzle.** On the left the donor points the sprite up-left while the authored head is up-right. Donor IoU is zero in both facings. A maximizing correction is −71° on the left and +71° on the right, with a three-pixel horizontal and two-pixel vertical adjustment. Even full search reaches only about 60% there. On the final cel the corresponding corrections are +22° and −32°, reaching 95.15%. Neither a constant pivot offset nor a uniform angle bias explains this sequence. The [single-approval experiment](benchmarks/mana-world-sparse-corrections.json) agrees. Propagating a shared pose correction drops unmarked IoU from 45.26% to 28.66%. A convincing contact pose can be a poor guide to the neighboring anticipation or recovery drawing.

### Why the learned selector exactly ties the donor

The [selector](../scripts/train_placement_selector.py) uses a null margin to return index zero unconditionally. Both selected policies chose that setting. They abstain on every chop frame. The raw zero-margin geometry policy scores 7.86% across validation actions. The pairwise policy at penalty 0.1 scores 2.80%, versus 33.22% for abstention. Even removing the per-action guard would favor abstention over the other tried settings.

Two code details explain why these scores deserve attention.

1. For a fixed translation, contour distance, motion distance and body support in the geometry rule are independent of orientation. Its remaining term penalizes rotation. Every local translation has a zero-rotation candidate, so **geometry cannot select an angle change on this grid**. The pairwise model can use angle, area and overlap, but has no explicit phase, action, item identity or neighboring cels. Its linear score cannot condition its angle preference on a particular phase except indirectly through those image statistics.
2. The proposal-stage bank contains 175 usable training rows, **143 walks and 32 regular attacks, covering only 40 distinct clean-body hashes**. It needs a second training item at the same phase to supply a donor. [The bank builder](../scripts/measure_placement_proposals.py) skips unmatched training rows and takes the alphabetically first eligible donor. The earlier 223-row authored training count is for a different protocol. Holding walk out leaves just regular attacks for pairwise supervision. Thousands of candidate pairs repeat those same poses.

## 3. What the other papers and experiments tell us

* **LPC walk versus swing.** On the [walk](benchmarks/lpc-tool-motion-corrections.json), six approved axe translations transfer at 87.81% for hammer and 83.89% for pickaxe. In the [swing](benchmarks/lpc-swing-mark-assistance.json), the hammer/pickaxe subset scores 58.97% with same-item manual endpoints, 54.39% with automatic source marks and manual destinations, 11.93% with axe destinations and 6.79% with automatic source marks and interpolated destinations. This isolates an item-specific destination problem even when reference marks are good. The supplied per-cel layer order also makes this easier than fully automatic fitting.
* **Footwear.** The [placement paper](../papers/research/paper-placement.typ) reports the same 56 provisional targets at seed 42. A crop and prompt move standalone icons from 26.67% to 74.24%, while frame-derived references fall from 78.61% to 67.30%. The green south icon alone goes from 0% to 74.33% under full-body inference just by moving from seed 42 to 43. This is a conditioning and sampling problem. It cannot explain the deterministic donor ties. Foreground color error can worsen as IoU improves.
* **What evidence is available at inference?** [TopNet](https://arxiv.org/abs/2304.03372) scores plausible location and scale. Plausibility allows several answers. [SurfEmb](https://openaccess.thecvf.com/content/CVPR2022/papers/Haugaard_SurfEmb_Dense_and_Continuous_Correspondence_Distributions_for_Object_Pose_Estimation_CVPR_2022_paper.pdf) models ambiguous correspondences explicitly. [FoundationPose](https://openaccess.thecvf.com/content/CVPR2024/papers/Wen_FoundationPose_Unified_6D_Pose_Estimation_and_Tracking_of_Novel_Objects_CVPR_2024_paper.pdf) can compare a rendered hypothesis to an observation of the object. Our clean target frame omits that observation. Multiple hypotheses are useful here, but the selector needs independent evidence such as an action-specific donor, temporal context or a destination mark. [AnimeRun](https://arxiv.org/abs/2211.05709) motivates rendered motion supervision. Tracking visible body pixels still leaves the orientation of absent artwork unresolved.
* **Metric discipline.** The [early training evaluator](../src/equipment_fitter/training.py) pools intersections and unions. The placement studies average frame IoUs. These weight large masks differently. The [current manuscript](../papers/research/paper-equipment-fitting.typ) separates visible and unoccluded results. Keep that distinction, report native per-category scores, and avoid using the headline difference between best unoccluded candidate and direct visible fit as selector loss. Neither binary IoU nor permissive contour matching alone measures palette, contact or motion stability.

## 4. Experiments worth running next

1. **Test donor ambiguity first.** Freeze a rule on new calibration clips that retains disconnected rotation peaks and uses the center of each connected plateau. Compare against the current sweep and dense-first with identical inputs. Report automatic unmarked IoU and the fraction of tied donors by action. Reject a policy that only wins on mirrored copies of one cel.
2. **Resolve grip and direction jointly.** Keep the global context, add a native-resolution patch around several wrist hypotheses, and condition the direction prediction on each patch. Compare whole-frame only, patch only as an added input, and patch plus neighboring frames at fixed training exposure. The present learned bank reuses one axis across all grip peaks. Measure perpendicular grip error, angle error, overlap and catastrophic misses by pose. If landmarks improve without an overlap gain, check width and source-pose choice next.
3. **Separate rendering from selection.** Compare neutral versus predicted reference choice with identical predicted guides. Evaluate candidate coverage and actual selection on the *same* visible masks. Train selectors against real transfer errors with action, facing and phase information, and compare with abstention. On uncertain authored phases, compare one explicit destination mark against one more automatic proposal at fixed review time.
4. **Change the test design before claiming generalization.** Cross each validation design with multiple bodies, views and actions. Retain multiple independent motions per item and multiple items per motion. Hold out entire clips, parent designs and mirrored relatives. Match the camera/style distribution in one control, then vary one factor at a time. Report paired per-clip changes, zero-overlap rate, boundary quality and foreground color alongside IoU. Reserve an untouched asset family for the final decision.

## Reproduction

Run from the repository root with the existing local caches and training dependencies. Plotting additionally uses Matplotlib. The audit reads the relative-axis seed checkpoints and candidate banks, legacy visibility checkpoint, Blender manifests and PNGs, pinned Mana World sources, exported cels and placement-stage bank. It does not retrain or overwrite the experiments.

```sh
PYTHONPATH=src python3 scripts/audit_fitting_iou.py
MPLBACKEND=Agg PYTHONPATH=src python3 scripts/plot_fitting_iou.py
```

[Audit code](../scripts/audit_fitting_iou.py) · [Plot code](../scripts/plot_fitting_iou.py) · [Summary](benchmarks/fitting-iou.json) · [Chop cases](benchmarks/fitting-iou-chop.json)

The full per-seed replay is in `runs/iou-audit/blender.json`. The script checks direct visible, direct unoccluded and exact primary-axis unoccluded scores against the saved per-frame comparisons to 1e-8. Cel numbers above are one-based, JSON phases are zero-based. All control labels and best-candidate scores are for diagnosis only. The data are too clustered to treat seeds, neighboring poses or mirrored silhouettes as independent replications.
