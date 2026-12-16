# Which palm prediction should we trust?

**On an independent 960-layer stress test, the combined method reduced complete misses from nine to one and raised mean visible IoU from 45.20% to 45.86% versus the previous interior fallback.** All nine previously missed layers gained some overlap. Only three of them reached 10% IoU. The one new miss came from forecasting the grip too far. The [full results](benchmarks/blender-palm-routing.json) include the misses, individual motions and an earlier 384 px replay.

## Selection before the new renders were scored

We treated **zero visible overlap** as a complete miss and selected the rule with the fewest such layers. Mean visible IoU broke ties. We also counted layers under 10% IoU, including misses, to distinguish a useful recovery from a few overlapping pixels. A low overlap can still be a bad fit.

The [previous study](ARM_PLACEMENT.md) supplied predictions from two sets of 378 clean frames. We trained the small weighting networks on one entire set and evaluated them on the other, then swapped the sets. The same clean frame and both associated designs always stayed together. We pooled these out-of-sample fits for selection. The two sets informed the experiment design and are development data.

| Method | Visible IoU | Zero overlap | Below 10% |
|---|---:|---:|---:|
| Original clip tracker | 41.89% | 36 | 157 |
| **Interior fallback** | **43.34%** | **4** | **109** |
| Equal weights | 35.08% | 8 | 149 |
| Highest predicted quality | 43.73% | 6 | 86 |
| Blend by predicted quality | 42.52% | 5 | 91 |
| Learn one weight per estimate | 43.59% | 5 | 81 |
| Separate grip and orientation weights | 44.01% | 5 | 86 |

The interior fallback won by one miss in 1,512 layers. That is a small difference. The split model had the highest mean IoU and the joint model had the fewest layers below 10%. We refit each learned model on both sets and froze the selection before evaluating new clips. All base networks stayed fixed. The [benchmark](benchmarks/blender-palm-consensus.json) includes the two folds separately.

## First evaluation on 144 new clips

The [new set](../configs/blender-palm-consensus.json) has four unseen profiles, four cameras, nine motions and seven frames per clip. Each clean body is flattened to gray 153 with the original alpha. We fit the same two familiar designs at 576 px using two neutral marks. The 2,016 layers share 1,008 clean frames. Repeated poses, designs and clips sharing a rig are correlated.

| Automatic fit | Visible IoU | Zero overlap | Below 10% | Grip error | Angle error |
|---|---:|---:|---:|---:|---:|
| Original clip tracker | 43.37% | 7 | 165 | 3.13 px | 5.32° |
| Frozen interior fallback | 44.19% | 6 | 120 | 2.71 px | 4.78° |
| Equal weights | 36.50% | 9 | 151 | 2.99 px | 6.61° |
| Highest predicted quality | 45.55% | 8 | 95 | 2.44 px | 4.74° |
| Blend by predicted quality | 45.21% | 7 | 96 | 2.54 px | 4.42° |
| Joint weights | 45.67% | 5 | 77 | 2.34 px | 4.28° |
| Split weights | 45.65% | 5 | 82 | 2.35 px | 4.33° |
| Fallback with curve correction | 44.46% | 4 | 116 | 2.74 px | 4.68° |
| Same curve, position only | 44.17% | 4 | 117 | 2.74 px | 4.78° |

The learned joint weights improved 97 clips and hurt 47 relative to the interior fallback. They improved all four profiles on average, recovered two complete misses and introduced one. The biggest loss was 10.17 percentage points in the first profile's reverse-view turn. The diagonal view was almost unchanged. Equal averaging degraded performance even though the models all trained on related poses.

Curve correction changed only 22 clean frames, 21 during reaches and one during a fold. It recovered two complete misses, with no new ones, but increased grip error on the affected layers from 8.48 to 9.75 px. Their mean direction error fell from 13.64° to 8.86°. Correcting position alone brought the two misses to 7.9% and 7.8% IoU. Correcting both position and direction brought them to 27.4% and 29.9%. This is why we report the low-overlap count alongside the zero count.

### Finding frames to inspect

The reviewer flagged 175 of 1,008 clean frames (17.4%). They included all four frames with a complete miss under the frozen fallback, representing six missed layers. It caught 47 of 85 frames with either design below 10%. Simply inspecting every frame where the fallback changed the original tracker would have flagged 249 frames, including three of the four with complete misses and 53 of the 85 with low overlap. These counts are too small to establish reliable recall for rare misses.

The command's fitting function reproduced every review decision on the 504 layers of the first new profile. Its largest absolute transform difference against the benchmark was below 0.00014. Running the selection with the reviewer left the earlier flat and hard-edge replay scores unchanged from the [interior study](ARM_PLACEMENT.md). The reviewer adds computation because it needs both full-body models even when the grip is near the edge.

## Estimating reliability

The [weighting model](../scripts/palm_consensus.py) compares five estimates. The original tracker supplies one. Each of the two full-body networks, trained with and without auxiliary arm labels, supplies a direct estimate and a locally refined one. They share inputs, model components and failure modes. Agreement can be misleading.

The inputs to the weighting model include body alpha on three rings around each estimated grip, relative length, absolute width, disagreement in position, direction and length, and the change in velocity compared with the other estimates. A 16-unit hidden layer scores each estimate with the same parameters. Camera names, pose names, design identifiers, target masks and rig labels do not enter inference.

For the quality model we turn each estimate's mean visible IoU across both designs into a soft target using a softmax of 12 times the IoU. We either choose the top estimate or blend all five. The other two models also penalize grip distance, lateral displacement and positional error 12% of the canvas width along the direction. One uses the same weights throughout, the other uses distinct weights for position and orientation. Blending averages unit directions separately from projected lengths. A weighted vote sets the width sign.

The [review score](../scripts/palm_consensus.py) is a ridge regression fitted to `−log(0.02 + minimum visible IoU across both designs)` for the frozen selection. It uses the original features and pools the two full-body variants symmetrically within each family. Higher scores indicate more reason to inspect a frame. The threshold is the 80th percentile of training scores. It is a priority score, with no probability interpretation. The reviewer never changes a placement.

## A separate test of curved motion

Three of four development misses from the fallback occurred late in a reach. Several models misplaced the hand in the same direction. We tested a secondary rule after examining those errors. It was excluded from the initial selection. Its constants were chosen using earlier trajectories before fresh scoring.

A point rotating at a constant rate about a fixed axis projects to a sinusoidal path under an orthographic camera. Its successive displacements satisfy `v[t+1] = 2 cos(w) v[t] − v[t−1]`. A moving arm only approximates that motion. We require four preceding frames with estimated grips close together across methods, sufficient movement and consistent curvature. When grip estimates then diverge, we estimate the coefficient from the three preceding displacements with a prior of 1.7. We move 80% of the way toward the forecast for up to two frames. Checks on speed, direction and distance reject inconsistent forecasts. One version adjusts only the grip. The other also extends the mean unwrapped angular step when the estimated turn is plausible. Neither changes rendered length, width or shear.

## Testing the combination

The joint model recovered two misses on the high motion. The curve correction recovered two different misses during a reach. After seeing these results, we combined the two. On frames where curve correction changes the interior fallback, we take the entire corrected pose. Everywhere else we take the learned joint blend. Recombining the already scored outputs gave **45.97% IoU, two misses and 72 layers below 10%**. This is exploratory since these data suggested the rule.

### Independent stress test

We locked the combination without retraining and rendered [80 further clips](../configs/blender-palm-routing.json). Four new body profiles, four changed camera positions, five motions and six frames per clip produced 480 clean frames and 960 layers. The set emphasizes long reaches and includes a slowdown followed by acceleration and a reversal. It is a targeted test on synthetic silhouettes with the same two familiar designs. It cannot establish transfer to arbitrary sprites or a population miss rate.

| Fit | Visible IoU | Zero overlap | Below 10% | Grip error | Angle error |
|---|---:|---:|---:|---:|---:|
| Original clip tracker | 45.27% | 20 | 54 | 3.43 px | 4.12° |
| Interior fallback | 45.20% | 9 | 51 | 3.03 px | 3.95° |
| Joint blend | 45.80% | 1 | 47 | **2.51 px** | 3.70° |
| Interior with curve correction | 45.43% | 6 | 44 | 3.05 px | 3.85° |
| Joint blend with curve correction | **45.86%** | **1** | **43** | 2.66 px | **3.63°** |

* The combination improved 47 clips and hurt 33 versus the interior fallback. All four profiles improved on average. The front view lost 0.42 percentage points and the motion with hesitation lost 1.85 points.
* Most of the gain came from the joint blend. The curve rule changed 12 clean frames, all during reaches. Compared with the joint blend alone, it helped seven frames and hurt five. It traded one miss for another. The mean advantage of 0.05 points over the joint blend is too small to treat as a clear win.
* On the second profile's fifth diagonal reach frame, curve correction increased grip error from 6.0 px for the joint model to 34.3 px. The visible target had 2,113 pixels, the new fit had 3,366 and zero pixels overlapped. This was the only combined miss, and the reviewer flagged it.
* The reviewer flagged 100 of the 480 frames. It caught 24 of the 30 frames with either combined layer below 10%. The same threshold caught five of the six frames with a complete miss under the old fallback. The reviewer was trained for that fallback.
* On the earlier native 384 px flat replay both new options reached 40.52% IoU with zero complete misses, versus 38.77% and four for the interior fallback. On hard edges the combined rule fell from 51.37% to 48.89%, with zero misses for both. The joint blend scored 49.86% with one miss. Each style has only 32 layers. Both new options remain opt-in.

## Fitting and review

Use the [clip command](../scripts/fit_temporal_palm.py) with aligned neutral artwork, two pixel marks and one uninterrupted sequence of clean flat bodies in playback order. The new options require both full-body models, the local models, the prior tracker and the frozen weighting and review parameters. The editor and default command are unchanged.

* `--method consensus` runs the rule selected on the two earlier sets, currently the interior fallback, with the learned review score.
* `--method joint` uses the learned weights for the full pose. This is the best of these options for mean grip accuracy on the stress test.
* `--method routed` runs the combination of the joint model and curve correction. The review score still predicts difficulty for the interior fallback. Check its measured performance on the combined output before relying on it.
* The command writes visible RGBA layers and `placements.json`. Inspect frames with `review` set to true first, ordered by decreasing `review_score`. The score describes the automatic fit before optional corrections.

After reproduction, this example uses the new reverse-view reach.

```sh
run=runs/blender-palm-routing
body="$run/fresh-test/flat/fresh-0/reverse"
art="$run/fresh/fresh-0/reverse/neutral/tapered-longsword/unoccluded.png"
PYTHONPATH=src OMP_NUM_THREADS=1 python3 scripts/fit_temporal_palm.py \
    --reference "$body/neutral/base.png" --art "$art" \
    --grip 163.95052 283.89417 --endpoint 74.02865 205.12007 \
    --category sword --style flat --method routed --output "$run/example" "$body"/reach-*/base.png
```

Open `runs/blender-palm-consensus/review.html` to compare the interior fallback with curve correction alone. Open `runs/blender-palm-routing/review.html` for the combined comparison. Use **Review priority** to sort by predicted difficulty. Use **Largest losses** to see where the estimated change made things worse. White pixels overlap, teal pixels are missing and orange pixels are extra.

## Reproduction

Start from the [full-body experiment](ARM_PLACEMENT.md#reproduction), including both sets of saved predictions and scores. The four Blender runs write independent profile manifests. The evaluation merges and validates them before inference. Run from the repository root.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --consensus-profile "$profile"
done
python3 scripts/measure_consensus.py develop
python3 scripts/measure_consensus.py calibrate
python3 scripts/measure_consensus.py confirm
python3 scripts/check_temporal_palm.py --consensus
python3 scripts/report_consensus.py
python3 scripts/review_arm.py --consensus
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --routing-profile "$profile"
done
python3 scripts/measure_consensus.py routing
python3 scripts/check_temporal_palm.py --routed
python3 scripts/check_temporal_palm.py --joint
python3 scripts/report_consensus.py --routed
python3 scripts/review_arm.py --routed
python3 -m pytest -q
```
