# Correcting a palm fit from similar silhouettes

**Visible IoU rose from 44.45% to 47.09%. Layers below 10% IoU fell from
40 to 17.** Both the existing routed fitter and the new correction had
zero complete misses. The correction is optional. The default clip
fitter remains unchanged.

## Test on new clips

We froze the model before scoring [96 new clips](../configs/blender-palm-residual.json).
Four profiles, four cameras, six motions and six frames per clip give
576 flat character frames at 576 × 576 pixels. Two familiar designs share
each pose, for 1,152 scored layers. The rig, renderer and motion families
are familiar. These correlated observations measure transfer to new
parameters within this setup. They cannot establish accuracy on unrelated
artwork.

| Method | Visible IoU | Zero | Below 10% | Grip | Direction | Endpoint |
|---|---:|---:|---:|---:|---:|---:|
| Joint blend | 44.51% | 1 | 44 | 2.55 px | 3.70° | 9.80 px |
| Routed blend | 44.45% | 0 | 40 | 2.58 px | 3.74° | 9.86 px |
| Adjust grip | 45.78% | 0 | 18 | 1.96 px | 3.74° | 9.29 px |
| Adjust grip and direction | 47.09% | 0 | 17 | 1.96 px | 3.13° | 8.41 px |
| Also adjust projected length | 47.09% | 0 | 17 | 1.96 px | 3.13° | 8.06 px |

Moving the grip alone recovered 22 low-overlap layers and introduced
none. Adding direction recovered three more and pushed two below the
threshold. Length correction reduced endpoint error but cost 0.007
percentage points of mean overlap. Before visibility masking the full
correction improved IoU from 45.68% to 48.32%.

The [paired measurements](benchmarks/blender-palm-residual.json) show
improvements on 70 clips and losses on 26. The worst clip lost 7.60
percentage points on the third profile's reverse-view fold. Average
overlap improved on every profile and camera. Five motions improved.
The stop-and-go motion (`stall`) fell from 51.56% to 50.31%, even as
its count below 10% fell from ten to seven. Across all clips the 95th
percentile grip error fell from 11.75 to 7.72 pixels.

We checked the clean alpha masks by hashing their pixel bytes. The 562
distinct test silhouettes shared no exact matches with the 2,130 distinct
training silhouettes. We also verified every review and forecast decision
on the first profile's 288 exported layers. The largest absolute transform
difference was below 0.00046. The reviewer flagged 113 of 576 frames,
catching eight of the 15 with a low-overlap layer.

On the earlier 384-pixel replay, flat overlap rose from 40.52% to 42.75%.
Hard-edge overlap changed from 48.89% to 48.91%. Both methods had zero
misses in both styles. Each style has only 32 layers.

## Why 17 fits still scored below 10%

After scoring, we [re-rendered those 17 layers](../scripts/check_residual.py)
with exact rig labels substituted one component at a time. We preserved
the estimated width, shear and visibility processing. These diagnostic
scores use information unavailable at inference.

| Motion | Layers | Predicted | Exact grip | Exact direction | Both |
|---|---:|---:|---:|---:|---:|
| High | 7 | 6.56% | 11.81% | 43.81% | 61.93% |
| Stall | 7 | 6.40% | 29.09% | 7.85% | 62.49% |
| Reach | 3 | 5.05% | 49.89% | 8.64% | 72.08% |
| All poor fits | 17 | 6.23% | 25.65% | 22.79% | 63.95% |

The high poses mostly needed a turn. In the stalled and reaching poses
the pivot was often misplaced. On three reverse-view stall endings,
rotating around the predicted grip with the exact angle actually erased
all overlap. Correcting both components brought all 17 layers above 10%.
Exact length alone averaged 6.05%.

## What the silhouette adds

The [previous fitter](PALM_CONSENSUS.md) estimates how much to trust five
poses. If every estimate puts the hand too far to the same side, changing
their weights can still leave the grip outside the hand. We tested whether
the remaining error is predictable from the clean character and the blended
pose.

We replayed two earlier sets in order. For each one, we trained only on
sets that came before it. The first replay used 756 training frames. The
second added the first replay's 1,008 frames. Both replays informed model
selection. These are development results.

| Inputs | First replay grip | Direction | Second replay grip | Direction |
|---|---:|---:|---:|---:|
| Original joint blend | 2.34 px | 4.28° | 2.51 px | 3.70° |
| Correction from pose and neutral marks | 2.41 px | 4.33° | 2.81 px | 4.01° |
| Also supply body and hand silhouettes | 2.13 px | 4.22° | 2.25 px | 3.39° |

The [correction model](../scripts/palm_residual.py) uses Gaussian kernel
ridge regression. It compares a 24 × 24 whole-body alpha image, a 12 × 12
crop centered on the estimated grip, the predicted pose and the two
neutral marks with examples from previous clips. The crop spans 12% of the
canvas width. Distant examples have little influence. The model learns
signed horizontal and vertical errors, the shortest signed turn and the
log ratio of true to estimated projected length. It uses rig labels only
during training.

We tried multiple feature scales, kernel widths and a small neural network
during exploration. We chose the kernel with both image scales and applied
70% of its prediction to limit overcorrection. The full model uses 2,244
training frames across four earlier sets, counting each body frame once.
Width, shear and the visibility model stay fixed. Wherever the existing
curve rule intervenes, its complete forecast takes precedence.

## Reproduction

Start with the saved models and results from the
[consensus and routing study](PALM_CONSENSUS.md#reproduction). Run from
the repository root with a new output directory. The training command
refuses to overwrite a frozen correction.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
python3 scripts/measure_residual.py develop
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --residual-profile "$profile"
done
python3 scripts/measure_residual.py confirm
python3 scripts/check_residual.py
python3 scripts/check_temporal_palm.py --residual
python3 scripts/report_residual.py
python3 scripts/review_arm.py --residual
python3 -m pytest -q
```

Use `--style flat --method residual` with the
[clip command](../scripts/fit_temporal_palm.py). The review flag still
comes from the earlier interior fallback reviewer. Open
`runs/blender-palm-residual/review.html` to compare visible masks for all
layers, including the largest losses.
