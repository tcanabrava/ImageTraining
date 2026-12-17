# Does the direction of the outline tell us where to put the grip?

[Geometry](PALM_GRIP.md) averages the body alpha sampled in 32 directions
at each of three distances from a candidate grip. Opposite boundaries
can give the same average. We kept each direction and separately tested
whether learning displacement along and across the equipment axis helps.
That axis is available from the fitted pose. It is a proxy for hand
orientation. The forearm experiment below needs joint labels.

## Controlled comparison

The [predictor](../scripts/palm_radial.py) uses the same forward and
backward estimates and the same lookahead result for all eight methods.
It only changes the grip. We check that direction, length, width and shear
match exactly. The correction learns two signed offsets in units of canvas
width, with a Gaussian kernel, ridge penalty 0.1 and gain 0.7 throughout.

| Method | Inputs for the correction | Coordinates of the correction |
|---|---|---|
| Lookahead | No additional correction | — |
| Geometry | Original pose, neutral marks, motion and coverage | Screen |
| Axis | Same as geometry | Equipment |
| Rays | Geometry plus three rings | Screen |
| Combined | Geometry plus three rings | Equipment |
| Wide | Geometry plus six rings | Equipment |
| Relative | Local pose and motion, review risk and six rings | Equipment |
| Adaptive | Relative with a variable gain | Equipment |

We center the rings on the fused grip and rotate them with its estimated
axis. Each samples alpha with bilinear interpolation at 32 equally spaced
angles. We subtract the mean within each ring and divide by the square
root of 32. The radii are 1.1%, 2.2% and 4.5% of the canvas width.
The wider set adds 6.5%, 9% and 13.5%. These features can include
the torso and other limbs.

Relative expresses the neutral marks, grip disagreements and nearby
motion in the fitted frame. It includes shape, coverage and direction
changes up to three frames away in both directions. Adaptive scales
its offset by how well the training examples cover the input. If
`K` is the training kernel matrix and `k` the query similarities, the
multiplier is `kᵀ (K + 0.1 I)⁻¹ k`, clipped to [0, 1]. It measures
similarity support. It has no direct supervision for predicted accuracy.

## Development

We [trained](../scripts/train_palm_radial.py) on the same 832 body
frames as geometry, once per pose across the two weapons. Refitting
geometry reproduced its saved examples and coefficients within 1e-10.
Only the final correction is refit in each holdout. The upstream
lookahead predictor remains fixed. These numbers measure hidden grip
distance in pixels. The front view had no hidden frames in this study.

| Withheld | Poses | Lookahead | Geometry | Axis | Rays | Combined | Wide | Relative | Adaptive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cross | 32 | 3.42 | 4.80 | 4.88 | 4.93 | 5.01 | 4.93 | 4.23 | 3.60 |
| High | 32 | 4.94 | 5.34 | 5.28 | 4.42 | 4.34 | 4.70 | 4.09 | 4.51 |
| Diagonal | 64 | 4.18 | 5.42 | 5.38 | 4.93 | 4.90 | 4.65 | 4.78 | 4.21 |

We added adaptive after exploring similarity weights on these folds.
It limited damage on cross and diagonal and gave up some of the gain
on high. These folds informed development. The final model parameters
were frozen before scoring either comparison below.

## Retrospective replay

We reconstructed the missing directional axes on the earlier
[grip study](PALM_GRIP.md) and verified that geometry and lookahead
reproduced every saved visible IoU. The original 64 hidden poses
contribute 128 equipment layers. The full set has 1,440 layers.

| Method | Hidden grip px | Hidden IoU | All grip px | All IoU | Below 10% |
|---|---:|---:|---:|---:|---:|
| Lookahead | 4.17 | 39.16% | 2.00 | 52.51% | 10 |
| Geometry | 2.69 | 43.07% | 1.67 | 53.40% | 6 |
| Axis | 2.70 | 43.07% | 1.66 | 53.41% | 6 |
| Rays | 2.55 | 43.09% | 1.62 | 53.30% | 7 |
| Combined | 2.57 | 43.07% | 1.62 | 53.31% | 7 |
| Wide | 2.46 | 43.02% | 1.63 | 53.23% | 7 |
| Relative | 2.71 | 42.38% | 1.60 | 53.22% | 7 |
| Adaptive | 2.96 | 41.92% | 1.68 | 53.07% | 7 |

The near rings carried no directional variation on 16 of 64 hidden
poses. The wider set found some variation on every pose. On reach,
wide improved hidden grip error from 2.38 to 1.94 pixels. On rise it
increased from 2.60 to 2.66. Across the two views, wide reduced hidden
error from 3.43 to 3.16 pixels in front and 2.45 to 2.23 on the diagonal.
Better grip distance brought little change in hidden overlap.

## New paths and camera

The [new test](../configs/blender-palm-radial.json) crosses four new
body profiles, two curved arm paths, three views and two wrist exits.
Each of 48 clips lasts 15 frames. The sword and axe share a grip on each
of 720 body frames. The hook and sweep trajectories change the control
points, wrist motion and timing. The middle camera sits between front
and diagonal. The rig and equipment designs are familiar.

The [evaluation](../scripts/report_radial.py) matches the two exits
after freezing predictions for single clips. A hidden pair has different
projected directions and identical body alpha through the current frame
with a visible difference later. We separate subsequent matches after
the first difference. All IoUs below are mean visible layer IoUs.

The 34 matching pairs give 68 hidden poses. Of these, 52 came from the
middle camera and 16 from the front. The diagonal camera exposed an
exit immediately, then produced 40 matching poses after that difference.
There were 474 distinct test alphas. None matched the 7,283 distinct
masks in the earlier studies checked. Poses within a clip are correlated
and the two designs share each pose.

| Method | Hidden grip px | Hidden IoU | All grip px | All IoU | Below 10% | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Lookahead | 10.01 | 23.99% | 6.61 | 38.84% | 293 | 11 |
| Geometry | 9.78 | 25.89% | 6.53 | 39.26% | 291 | 11 |
| Axis | 9.73 | 25.91% | 6.53 | 39.26% | 291 | 11 |
| Rays | 10.14 | 25.16% | 6.61 | 39.07% | 297 | 12 |
| Combined | 10.12 | 25.18% | 6.63 | 39.04% | 300 | 12 |
| Wide | 9.99 | 25.33% | 6.68 | 39.13% | 293 | 12 |
| Relative | 9.83 | 24.77% | 6.47 | 39.16% | 285 | 10 |
| Adaptive | 9.88 | 24.51% | 6.51 | 39.09% | 291 | 11 |

The final two columns cover all layers. No method completely missed a
hidden layer. Relative improved 26 of 48 clips over geometry and hurt
22. It reduced the count below 10% from 267 to 249 on hook and
increased it from 24 to 36 on sweep. The one complete miss recovered
remained below 10%. Axis gave the smallest hidden error but changed
little. The 2-pixel and 45% hidden targets remain unmet. We kept the
new variants experimental and left the clip command unchanged.

## Why the new paths are difficult

On the hook path in the middle view, the projected distance between
elbow and wrist shrinks from 23.75 to 1.96 pixels between frames
three and four. The fitter loses accuracy around this point. The
table averages four bodies and two wrist exits. Frame numbers here
start at one. The benchmark stores phase indices starting at zero.

| Frame | Lookahead error | Distance between grip candidates | Best blend using true grip |
|---|---:|---:|---:|
| 3 | 0.55 px | 0.22 px | 0.54 px |
| 4 | 6.50 px | 1.60 px | 5.84 px |
| 5 | 16.70 px | 3.73 px | 16.02 px |
| 8 | 24.57 px | 0.23 px | 24.48 px |
| 12 | 14.58 px | 2.39 px | 13.60 px |
| 13 | 0.59 px | 0.24 px | 0.58 px |

Both playback directions start from the same upstream track. Their
agreement can persist even when the grip is far from the hand. Even a
perfect choice on the line segment joining them leaves 9.55 pixels of
error across the new hidden poses. The timing suggests that severe
foreshortening deserves a controlled test. This comparison also changes
the arm trajectory and occlusion, so it cannot establish a single cause.

## Label-dependent diagnostics

All of these checks use information unavailable at prediction time.

- **Forearm coordinates.** Keeping the original geometry features and
  rotating only the training offsets and predictions using the true
  elbow-to-wrist axis changed hidden error from 2.69 to 2.68 pixels
  on replay and from 9.78 to 9.50 on the new paths. This tests the
  output coordinates alone. An elbow and wrist tracker could also
  supply position evidence.
- **Compensating errors.** On replay, wide gave a closer grip and
  lower overlap on 27 hidden layers. Supplying the correct angle to
  both fits reversed 17 losses. Replacing the complete projected basis
  reversed 22. On the new paths there were only seven such layers and
  the corresponding counts were three and one. Correcting direction
  did not rescue wide overall on the new hidden layers. It reached
  34.51% against 35.70% for geometry with the same correction.
- **Complete misses.** All 11 geometry misses were on hook. Six came
  from frame five in front and five from frame twelve in the middle
  view. All had zero overlap even before visibility. Mean grip error
  was 19.20 pixels, with 18.55 pixels across the true equipment axis
  and 12.42° of direction error.

The [miss diagnostic](benchmarks/blender-palm-radial-misses.json)
rerenders only these selected failures. Correcting grip and direction
together has a much larger effect than either change alone.

| Supplied measurement | IoU | Misses | Below 10% |
|---|---:|---:|---:|
| Direction | 4.29% | 2 | 9 |
| Grip | 14.87% | 0 | 2 |
| Grip and direction | 69.01% | 0 | 0 |
| Grip, direction and length | 69.55% | 0 | 0 |
| Full projected geometry | 77.51% | 0 | 0 |

The next test should preserve multiple grip and direction candidates
before the two playback passes share a single track. Compare them on
matched trajectories with increasing foreshortening and reserve new
arm paths to check transfer.

## Reproduction

Start from the [grip study outputs](PALM_GRIP.md#checks-and-reproduction)
with a fresh `runs/blender-palm-radial` directory. The [report](benchmarks/blender-palm-radial.json)
includes hashes, folds, paired comparisons, phase errors and controls.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
python3 scripts/train_palm_radial.py
python3 scripts/measure_radial.py --replay --prepare
python3 scripts/measure_radial.py --replay
for profile in 0 1 2 3; do
    sh scripts/blender_palm.sh --radial-profile "$profile"
done
python3 scripts/measure_radial.py --prepare
python3 scripts/measure_radial.py
python3 scripts/report_radial.py
python3 scripts/probe_radial_misses.py
python3 scripts/review_arm.py --radial wide
python3 -m pytest -q
```

Open `wide.html` and `wide-hidden.html` in the run directory to compare
geometry and wide. The review rerenders every layer and checks its
visible IoU. Pass `--radial relative` to compare relative with geometry.
