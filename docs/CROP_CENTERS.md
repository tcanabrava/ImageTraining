# What happens when the grip crop is misplaced?

**Moving the crop during training helped the refiner recover from deliberate shifts, but reduced mean visible IoU on normal inputs.** On new clips the paired wrist model fell from 16.51% to 15.28%. It missed fewer masks completely. On the [earlier wrist clips](WRIST_ROTATION.md) overlap also fell, and complete misses increased. Keep production inference unchanged.

## Why the averages move in different directions

I grouped predictions by the distance from the encoder's strongest local peak to the true grip **before** refinement. The group boundaries use the two training shift radii. These groups require ground truth and are diagnostic only. Both columns use the naturally predicted center at inference.

| Initial miss on new clips | Observations | Plain grip error | Shift-trained grip error | Plain IoU | Shift-trained IoU | Zero overlap, plain → shifted |
|---|---:|---:|---:|---:|---:|---:|
| Below 14.4 px | 864 | 5.12 px | 7.71 px | 20.84% | 18.82% | 9 → 4 |
| 14.4 to below 28.8 px | 248 | 14.30 px | 15.08 px | 9.99% | 8.81% | 15 → 22 |
| At least 28.8 px | 168 | 39.78 px | 29.32 px | 3.90% | 6.64% | 104 → 68 |
| All | 1,280 | 11.45 px | 11.97 px | 16.51% | 15.28% | 128 → 94 |

The large-error group improved by 2.74 percentage points. The small-error group lost 2.02 points and was over five times as common. The same tradeoff appears on the earlier clips. There, small-error overlap fell from 25.41% to 22.77% and large-error overlap rose from 6.87% to 7.75%. Intermediate errors behaved differently across sets.

On the new recovery motion the shifted model reduced complete misses from 92 to 61 of 256 observations. Across-body IoU fell from 24.53% to 17.27%, with mean grip error rising from 7.91 to 13.43 px. Leaving out across-body would change the mean shift effect from −1.23 points to about +0.27. On the earlier set the largest loss came on the low sweep. None of these motions were excluded.

## Separating the sources of seed variation

The earlier two runs changed the upstream model, the initial refiner weights and the minibatch draws together. I crossed both choices of each factor, giving eight combinations per training condition. Each refiner trained on its own frozen encoder's features. The two controls with identical seeds in all three stages exactly reproduced the earlier paired 80 × 80 weights.

Each entry below averages the four combinations of the other two factors. The two numbers in a cell give the results for seeds 42 and 43 respectively.

| Factor | New plain IoU | New shift-trained IoU | Earlier plain IoU |
|---|---:|---:|---:|
| Frozen encoder | 17.20% / 15.83% | 15.92% / 14.64% | 21.68% / 17.85% |
| Refiner initialization | 17.04% / 15.98% | 14.92% / 15.64% | 21.26% / 18.26% |
| Minibatch draws | 15.82% / 17.21% | 15.29% / 15.27% | 19.84% / 19.69% |

The earlier encoder difference in initial grip error was 12.80 versus 18.44 px. On the new poses it narrowed to 13.88 versus 14.65 px. The earlier IoU gap involved both the frozen model and the refiner. On the new set, changing just the sample draws for encoder 43 and initialization 42 moved plain IoU from 12.71% to 19.44%. Two choices of each factor are insufficient to estimate variability across arbitrary seeds.

Shift training improved three of eight matched combinations on new clips and four of eight on the earlier clips. The comparable eight-run means on the earlier clips were 19.76% plain and 19.17% shifted, with misses rising from 89 to 95. Averaging only the two original combinations reproduces the previously reported 20.51% plain result. The older per-item peak scored 15.15% on the new set and 18.55% on the earlier set.

## What the artificial test measures

I moved each predicted center 20.16 px in each of four cardinal directions and re-extracted the local evidence. This changes neither the original character image nor the target. Results average the four shifts.

| New clips | Plain | Shift-trained |
|---|---:|---:|
| Grip error with normal inputs | 11.45 px | 11.97 px |
| Grip error with artificial displacement | 21.59 px | 12.99 px |
| Distance from the model's own unshifted prediction | 17.17 px | 6.99 px |

The [response probe](../scripts/check_center_response.py) measures the part of the predicted correction along the inverse displacement. It moves the output origin, then switches three input groups independently from original to displaced values. It averages each group's incremental effect over all six switching orders. These contributions sum to the signed fraction of the displacement canceled along its axis. A perpendicular change still counts in the distance metric above.

| Contribution to displacement canceled | Plain | Shift-trained |
|---|---:|---:|
| Native image crop | 16.56% | 39.48% |
| Local encoder features | 1.21% | 26.54% |
| Center coordinates and offset from the global estimate | 3.15% | 24.04% |
| Total | 20.91% | 90.06% |

These post-hoc substitutions can create mismatched inputs. They show that the model uses several signals to undo an imposed displacement. A natural localization error may affect the global estimate and the local peak together, while an imposed shift preserves the global estimate. Recovering a previous position can therefore leave the actual grip wrong.

## Can the encoder flag when to switch?

An [exploratory rule](../scripts/check_center_gate.py) uses the shift-trained head when the strongest local peak and global heatmap mean disagree by at least 2.5% of the canvas width. The threshold is the smaller training radius. Each choice uses only the clean input and frozen encoder. The question was prompted by the results above.

* On the new set it switched 208 times and caught only 48 of the 168 large initial errors. It scored 16.06% with 126 complete misses. On the earlier set it scored 20.29% and caught 56 of 200 large errors.
* Supplying true initial error and switching only at 5% or above would give 16.87% and 92 misses on the new set. This comparison uses labels. It is neither deployable nor an upper bound on other routing rules.

The next useful test is to generate natural placement errors from a second encoder on held-out training profiles. Preserve the joint distribution of heatmap, local features and predicted center. Compare training on those errors against artificial shifts, with separate measurements for initially accurate grips and large misses.

## Protocol and reproduction

The [configuration](../configs/blender-centers.json) fixes two new body profiles, two cameras, five motions and four phases each. The 80 character images each carry two existing designs and are evaluated eight times per condition. The 1,280 observations per condition share 160 equipment frames. They test new poses and profiles with familiar artwork. All measurements concern right-palm attachments. The earlier set is a regression replay.

The [training code](../scripts/train_centers.py) keeps the previous paired rotation loss, 80 × 80 sampling over 20% of the canvas, 32 rows per update and 800 updates. Each shift-trained draw uses the original center with probability one half. Otherwise it chooses uniformly among four offsets, two opposing directions at each of 2.5% and 5% of canvas width. The radii approximate the training distribution's 75th and 90th percentiles. Directions are fixed per pose. The shift draw stream follows the minibatch seed. The image crop, sampled feature vector and center inputs all move together. The global encoder output stays fixed.

[Feature preparation](../scripts/center_features.py) checks all 3,648 unshifted crops and features per encoder against the earlier caches. Running with two CPU threads initially produced one-level differences in 483 of 39,321,600 original crop values per encoder. Rebuilding with the original three threads matched exactly. The [evaluator](../scripts/measure_centers.py) saves predictions before joining test labels, reads back 2,880 new-set PNGs and checks each original seed combination against the previous frame scores on replay.

Use the [wrist experiment](WRIST_ROTATION.md#reproduction) data, training caches and checkpoints, plus the [MPFB source cache](MPFB-PILOT.md). Run from the repository root.

```sh
profile=$(mktemp -d)
mkdir -p "$profile/extensions/user_default"
ln -s "$PWD/data/cache/mpfb/mpfb2-2.0.18/src/mpfb" "$profile/extensions/user_default/mpfb"
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_wrist.py -- --centers
export PYTHONPATH=src
for encoder in 42 43; do
  python3 scripts/center_features.py "$encoder" || exit 1
  for init in 42 43; do
    python3 scripts/train_centers.py "$encoder" "$init" || exit 1
    python3 scripts/train_centers.py "$encoder" "$init" --shift || exit 1
  done
done
python3 scripts/measure_centers.py
python3 scripts/measure_centers.py --replay
python3 scripts/check_center_response.py
python3 scripts/check_center_gate.py
python3 -m pytest -q
```

[New clips](benchmarks/blender-centers.json) · [Earlier clips](benchmarks/blender-centers-replay.json) · [Response decomposition](benchmarks/blender-centers-response.json) · [Routing](benchmarks/blender-centers-gate.json)

The local working files and review layers are in `runs/blender-centers/`.
