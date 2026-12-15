# Learning from grip localization errors on unfamiliar bodies

**Training on natural errors from unfamiliar bodies reduced complete misses, but moved visible IoU by only +0.05 percentage points on new clips.** The improved axis prediction helped overlap. The new grip prediction gave most of that gain back, even though its mean distance to the true grip fell. Keep production inference unchanged.

## Measured effects

Each row uses the same four frozen encoders. Seen and Held are the primary comparison. The grip columns give mean Euclidean distance and the absolute component perpendicular to the true projected axis. Direction measures absolute per-frame angle error. Zero counts complete misses out of 640 observations per set.

| Refiner training | New visible IoU | Grip | Perpendicular | Direction | New zero | Replay IoU | Replay zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seen | 17.56% | 9.68 px | 7.06 px | 16.03° | 31 | 16.03% | 45 |
| Held | 17.61% | 9.30 px | 7.23 px | 14.60° | 23 | 16.43% | 33 |
| Mixed | 18.54% | 9.06 px | 7.09 px | 14.93° | 34 | 15.63% | 40 |
| Shift | 17.77% | 9.20 px | 6.15 px | 15.22° | 30 | 14.67% | 42 |

**The two coordinates of grip error have different costs.** A displacement across a narrow silhouette can remove most of the overlap. Moving along its length can leave many pixels aligned. To measure this effect alongside changes to the projected axis, I rendered all four combinations of Seen and Held grips and axes, preserving direction and projected length together.

* With the Seen grip, exchanging the axis raised new overlap from 17.56% to 17.93%. With the Seen axis, exchanging the grip lowered it to 17.12%. Averaging the incremental changes over both exchange orders gives **+0.43 points from the axis and −0.38 from the grip**. This measures the effect of replacing the whole grip, including interactions with the axis. It does not isolate perpendicular error alone.
* On replay the contributions were +0.29 and +0.11 points respectively. Total improvement varied from +2.54 and +1.62 points in fold 0 to −1.69 and −0.83 in fold 1. On the new set the four changes were +1.66, +0.02, −1.59 and +0.10. The average is sensitive to which training bodies the refiner sees.
* Mean absolute error in the wrist turn between the first and last fixed-arm phases fell only from 28.83° to 28.34° on new clips. The 96 measured turns repeat just 12 distinct arm, body and camera combinations. Mixed achieved 26.69°. Both the new and replay sets show fewer Held misses on the high sweep (23 → 5 and 23 → 2) but more during recovery (8 → 16 and 21 → 29).

## Can a smaller grip correction protect good predictions?

Half moves the grip halfway from its initial peak to the Held prediction, leaving the predicted axis unchanged. The table groups frames by true initial error. These groups are diagnostic and unavailable during inference.

| Initial peak error | New count | Seen | Held | Half | Replay count | Seen | Held | Half |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Below 14.4 px | 448 | 20.19% | 19.52% | 20.78% | 420 | 18.65% | 18.39% | 19.58% |
| 14.4 to below 28.8 px | 148 | 12.38% | 14.29% | 12.08% | 166 | 11.52% | 14.46% | 11.67% |
| At least 28.8 px | 44 | 8.22% | 9.34% | 6.06% | 54 | 9.44% | 7.26% | 5.57% |
| All | 640 | 17.56% | 17.61% | 17.76% | 640 | 16.03% | 16.43% | 16.35% |

Halving corrections helped when the peak was close and hurt both other groups in both cohorts. Complete misses moved from 23 to 26 on new clips and 33 to 32 on replay. The stronger Held result for intermediate errors repeated. The largest-error group changed sign between cohorts. Artificial displacement training also varied sharply there, scoring 10.87% and 5.56%.

## What happens when two models disagree?

I averaged projected grip positions and axis vectors before rendering. Averaging the two folds for each seed raised Held from 17.61% to 18.08% on new frames and from 16.43% to 17.11% on replay. Full, with all eight training bodies at both stages, averaged 20.25% and 16.72% across individual seeds. This difference includes changes to encoder training and body coverage.

The [extra comparison](../scripts/check_palm_average.py) uses exactly the same two Full checkpoints on all four cohorts. Individual is the mean of their two IoUs. Grip only and axis only average one component while keeping the other from each model in turn, then average the two scores. Both produces a single pose. Component exchanges and the two oldest replays are exploratory.

| Frames | Individual | Grip only | Axis only | Both | Seed 42 | Seed 43 |
|---|---:|---:|---:|---:|---:|---:|
| New, 160 | 20.25% | 20.32% | 21.26% | 20.80% | 22.32% | 18.17% |
| Crop, 160 | 16.72% | 16.01% | 17.85% | 17.09% | 18.47% | 14.97% |
| Wrist, 160 | 20.51% | 19.99% | 20.78% | 20.43% | 24.13% | 16.88% |
| Anatomy, 96 | 19.19% | 19.43% | 19.17% | 18.95% | 23.92% | 14.47% |

Averaging both components improved advance by 6.02, 3.57, 6.92 and 1.29 points in table order. It hurt recovery by 2.65, 2.68, 4.94 and 1.69 points. Removing advance from the new comparison would change the +0.55 point result to −0.82. All motions remain in the reported means.

Keeping seed 42’s grip and averaging the two axes scored **23.39%, 19.40%, 23.43% and 21.63%** respectively. It improved the two newest sets and hurt the two oldest compared with seed 42 alone. This particular combination was examined after observing the seed gap. The benchmark file labels the seeds `a` and `b` in order, and this combination is `da`. Choosing a seed on these scores would reuse evaluation labels.

A useful next test would vary how strongly the [existing geometric loss](../scripts/train_joint_grip.py) penalizes transverse error at the grip. It currently averages the absolute perpendicular errors at the grip and endpoint. Separate those two weights, keeping the paired wrist loss and all training examples fixed. The high sweep and recovery should both be included when checking complete misses on new profiles.

## How the training comparison works

The [earlier experiment](CROP_CENTERS.md) moved the crop while leaving the global estimate in place. Here the grip estimate, global features, local features and crop all come from a single frozen encoder acting on a clean character image. I reused the [two complementary body splits](VISUAL_SELECTOR.md) and two seeds. Each refiner always works in the feature channels of its own encoder.

* **Seen** trains the refiner on the four bodies used to train its encoder.
* **Held** trains it on the other four. The encoder has never trained on these bodies. The refiner has.
* **Mixed** uses all eight bodies for the refiner and four for the encoder. It sees twice as many distinct training examples in the same update budget.
* **Shift** adds the [previous random crop shifts](CROP_CENTERS.md#protocol-and-reproduction) to Seen. This supplementary control keeps the encoder, body subset, batch draws and initialization of Seen.
* **Full** uses the original [paired wrist model](WRIST_ROTATION.md) with all eight bodies at both stages. Its two seeds match the diagonal runs from the previous crop study.

Each four-body sample contains 3,072 original design rows and 576 extra wrist rows with 576 eligible pairs. The two designs share each clean pose. Each update uses 24 original samples and four wrist pairs, with the same relative rotation loss, 80 × 80 crop and 800 updates in each run. Within a fold, Seen and Held use the same seed and different bodies. Each body plays both roles across the two folds. Body composition and the encoder can still interact.

At 384 px, the mean original training peak error increased from 7.65 px on Seen to 9.14 px on Held. Across both sources, the share of initial errors at least 19.2 px rose from 9.00% to 12.14%. On the extra wrist rows alone, mean error fell from 9.57 to 9.19 px. These sweeps were generated after encoder training, so even the Seen encoder encounters new poses.

The [new cohort](../configs/blender-held-palm.json) contains 80 clean frames at 576 px from two new profiles, two cameras, five motions and four phases. The same two familiar right-palm designs give 160 equipment frames. The primary comparison averages each frame over four encoder runs. These 640 observations repeat the same motions and artwork. The renderer, secondary axes and visibility model remain shared. The [crop cohort](CROP_CENTERS.md) is a replay. Both sets use similar motion families and neither tests new artwork or shields.

## Reproduction

The evaluator saves predictions before scoring, reads back all 8,640 review layers on the new set and checks the Full replay against all 320 previously measured scores. The crop study’s 16.51% mean included eight seed combinations. Here the two original combinations score 16.72% on those same frames.

Start with the [visual selector fold checkpoints](VISUAL_SELECTOR.md), [paired wrist data, checkpoints and both evaluations](WRIST_ROTATION.md#reproduction) and [crop experiment frames and scores](CROP_CENTERS.md#protocol-and-reproduction). The fold checkpoints include the saved training splits and encoder hashes. Run from the repository root.

```sh
profile=$(mktemp -d)
mkdir -p "$profile/extensions/user_default"
ln -s "$PWD/data/cache/mpfb/mpfb2-2.0.18/src/mpfb" "$profile/extensions/user_default/mpfb"
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_wrist.py -- --held-palm
export PYTHONPATH=src
for fold in 0 1; do
  for seed in 42 43; do
    python3 scripts/train_held_palm.py "$fold" "$seed" || exit 1
    python3 scripts/train_held_palm.py "$fold" "$seed" --shift || exit 1
  done
done
python3 scripts/measure_held_palm.py
python3 scripts/measure_held_palm.py --replay
python3 scripts/check_held_shifts.py
python3 scripts/check_palm_average.py
python3 -m pytest -q
```

[New clips](benchmarks/blender-held-palm.json) · [Earlier clips](benchmarks/blender-held-palm-replay.json) · [Shift comparison](benchmarks/blender-held-palm-shifts.json) · [Averaging](benchmarks/blender-held-palm-average.json)

Local checkpoints, predictions, per-frame measurements and review PNGs are under `runs/blender-held-palm/`.
