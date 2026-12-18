# Following a pair of boots through a step

The [earlier camera test](BOOT_FIT.md) left two separate questions.
Can we follow the same ankle after it passes the other one? If we can,
do we have enough artwork to draw both boots?

For moving hips, lateral steps and changing character orientation,
see the [moving leg study](MOVING_LEGS.md).

## How to reproduce a fit

From the repository root, use Blender with the cached MPFB 2.0.18
source, g++, NumPy, Pillow and SciPy. Supply an aligned pair of boots,
the 16 normalized landmarks of its neutral body, and bare 96 × 96
RGBA poses in playback order. Only the eight leg landmarks and target
alpha enter the pose fit. Use a new destination. For example, the
following command uses the two front-view poses as individual fits.

```sh
root=runs/mpfb-clothes-expanded/renders/slender
ref=$root/reference/neutral/front
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python3 -B scripts/project_boot_clip.py \
  --joints "$ref/joints.json" --art "$ref/boots-mid.png" \
  --output /tmp/boot-layers --mode single --overlap \
  "$root/holdout/reach/front/base.png" "$root/holdout/crouch/front/base.png"
```

For a continuous, evenly sampled clip, use `--mode tracked` and provide
all its frames together. This is an offline fit. End the clip at a cut.
Omit `--overlap` for visibly different shoes. The fitter assumes fixed
hips, a stationary orthographic camera, and bending in the forward
and backward plane. It does not estimate a moving pelvis, lateral
steps, or a changing view. The normal inference command is unchanged.

## Three controlled changes

1. **Recover the pose in 3D.** [Export](../scripts/export_leg_template.py)
   one generic neutral MakeHuman leg and its skinning weights and mirror
   it for the other side. Fit scale, camera yaw and pitch to the eight
   reference points and retain the reference joint offsets. For each
   leg, project 684 combinations of hip, knee and foot angle plus rest.
   [Rasterize](../scripts/leg_raster.cpp) triangle coverage with four
   samples per pixel. Compare the lower body starting eight pixels
   below the left hip. Keep 48 promising poses per leg plus rest.
   Compare all 2,401 paired silhouettes by squared alpha error, using
   their pixelwise maximum. Keep up to eight pairs from each projected
   ankle order and fill unused slots by error. The fixed-order control
   restricts selection to pairs preserving the reference order.
2. **Look ahead.** [Track](../scripts/leg_track.py) either by choosing
   each frame's lowest error or by minimizing total error plus 0.001
   times the sum of squared second differences of the six segment
   angles in degrees. Dynamic programming keeps the last two choices,
   then traces back the best path without looping the endpoints.
   Both use the same candidates and [boot projection](../scripts/boot_fit.py).
   We tested weights 0, 0.001, 0.005 and 0.02 on the replay during
   development. Stronger smoothing could distort toe motion.
3. **Recover overlapping art.** The original split assigns each
   reference pixel to just one leg. A second boot emerging in a side
   view can therefore have a hole. [Shared support](../scripts/boot_overlap.py)
   also allows the other leg to use the pixel up to the opacity found
   at its counterpart, shifted by 1.15 times the reference ankle
   displacement. We tested factors 1, 1.15 and 1.3 on the walk.
   When horizontal ankle separation is at most the mean projected foot
   length, we rotate and stretch along each bone while retaining its
   transverse width. A four-pixel transition joins the two inverse
   maps at the ankle. Where the boots compete for a pixel, the more
   opaque sample supplies all four channels. This assumes similar
   shoes. It cannot reconstruct an unseen logo or determine depth order.

## Which change helped?

Each test has two bodies, four camera angles and three familiar boot
designs per frame. The old blend averages the U-Net and the original
2D warp. The three 3D columns all use the same original independent
boot warp. We report mean visible mask IoU at alpha 128.

| Study | Layers | Old blend | U-Net | 3D fixed order | 3D single frame | 3D tracked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Camera replay](benchmarks/leg-track-replay.json) | 192 | 59.49% | 52.71% | 68.89% | 74.30% | 74.20% |
| [Walk](benchmarks/leg-track.json) | 288 | 51.33% | 50.44% | 56.22% | 61.78% | 62.20% |

The [walk protocol](../configs/blender-leg-track.json) tested tracking
on 12 new poses at ±42° and ±84°. Freeing ankle order gained 5.56
points over fixed order. Adding time gained just 0.42 points over
independent fitting, with 22 wins, 20 losses and 246 ties. On the
replay it cost 0.10 points. The larger effect was on foot identity.
Two exchanged feet can cover almost the same combined area.

| Walk measure | Independent | Tracked |
| --- | ---: | ---: |
| Missed crossings out of 36 | 2 | 0 |
| False crossings out of 60 | 1 | 0 |
| Mean ankle error, pixels | 1.408 | 0.352 |
| Ankle displacement error, pixels per frame | 1.652 | 0.496 |
| Ankle acceleration error, pixels per frame squared | 2.106 | 0.828 |
| Mean toe error, pixels | 1.641 | 0.536 |

Crossings are reversals of projected ankle order from the reference.
The motion errors compare first and second differences with Blender
coordinates within each clip, retaining anatomical labels. The
96 body frames count once each. On the replay both methods identified
all 14 reversals. Mean ankle error there was 0.337 versus 0.338 pixels.

## When the feet separate

In the lean body's left 84° view, the neutral mid-height pair covered
167 pixels of alpha mass. The first step needed 231 and the seventh
239. The old split could only draw from the visible fragment assigned
to each foot. Sharing pixels and rotating near profile improved all
144 walking layers at 84° and left all 144 at 42° unchanged. Against
the old blend the final method improved 278 layers and worsened 10.
Boundary F1 rose from 37.83% to 61.38%. We developed the sharing rule
on this walk, so the following lifting test is the check of that rule.

| Study | Tracked split | Add shared pixels | Add conditional rotation | Same final transfer without tracking |
| --- | ---: | ---: | ---: | ---: |
| Camera replay | 74.20% | 75.88% | 77.84% | 78.09% |
| Walk | 62.20% | 68.70% | 71.71% | 71.14% |
| [Lift](benchmarks/leg-overlap.json) | 73.18% | 79.35% | 79.45% | 79.47% |

We fixed the [lift protocol](../configs/blender-leg-overlap.json) before
scoring. Its 240 layers use ten new poses per body and view, with a
knee lift followed by a shift to the other leg. Holding tracked joints
fixed, the final transfer improved 166 layers, hurt nine and tied 65
versus the original split. Its worst loss was 0.79 points. Sharing
pixels accounted for nearly all the gain. Adding rotation alone to
the shared version gained on 66, lost on 49 and tied on 125.

| Lift view | Old blend | Tracked split | Tracked with sharing and rotation |
| --- | ---: | ---: | ---: |
| Left 25° | 75.34% | 83.64% | 83.64% |
| Right 60° | 73.31% | 77.21% | 78.50% |
| Left 78° | 67.60% | 72.20% | 81.63% |
| Right 88° | 69.72% | 59.69% | 74.01% |
| All | 71.49% | 73.18% | 79.45% |

Against the previous blend, the complete tracked method improved 212
layers and lost on 28, by at most 7.46 points. Boundary F1 rose from
53.43% to 70.69%. Absolute premultiplied RGB error normalized by
target foreground fell from 0.2713 to 0.1325. Neither had a layer
below 10%. The tracker missed one of 14 crossings and raised two
false alarms. Mean ankle error changed little, from 0.393 to 0.392
pixels. Use the independent fit for individual drawings. Tracking
is most useful when following specific feet through an ambiguous walk.

All results use synthetic MakeHuman bodies with motion in the same
plane as the fitter. Each camera sees the same sequence, and the same
three boot designs recur. We have evidence for this class of rendered
clips. Painted shoes, different rigs and moving cameras remain untested.

## Reproduce the comparisons

Use the [expanded clothing inputs](MPFB-CLOTHES-PILOT.md) for the
existing U-Net checkpoint, training renders and MakeClothes assets.
The scripts render the clips and build the template in RAM-backed
`/tmp`. The [evaluator](../scripts/score_leg_track.py) freezes all
predictions before reading any target joint or garment labels. It
also requires exact reproduction of four prior scores on the replay.
The JSON reports include input hashes and clip, view and style results.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/score_leg_track.py --replay
python3 -B scripts/score_leg_track.py
python3 -B scripts/score_leg_track.py --overlap
python3 -B -m pytest -q
```
