# Tracking a palm through a clip

**The new two-mark fitter raised visible IoU from 58.00% to 60.40% in studio lighting and from 36.58% to 40.74% on matched flat inputs.** Using neighboring frames alone accounted for +0.33 and +0.39 percentage points, respectively, before rounding. Most of the improvement came from single-frame changes. Flat inputs still produced 16 complete misses in 756 layers, including 13 from one clip.

The [fitter](../scripts/fit_temporal_palm.py) takes an ordered clip and uses frames on both sides of each prediction. It needs two model seeds and three local crop angles per seed. The previous tool supports one seed and a single crop. The editor and production defaults are unchanged.

## Comparison on new clips

The [confirmation set](../configs/blender-palm-temporal.json) contains 54 clips of seven frames each. Three new profiles, three cameras and six motions give 378 clean frames. We tested the same two familiar designs under both conditions. For the flat condition we replaced the clean body’s color with gray 153 while retaining its alpha, including antialiasing. We did this to both the neutral and target bodies. The artwork, target layers and poses are identical across conditions. This isolates loss of shading within one renderer. It cannot establish transfer to arbitrary drawn sprites.

| Method | Studio IoU | Flat IoU |
|---|---:|---:|
| Previous two-mark fitter | 58.00% | 36.58% |
| Same model, three crop angles | 59.10% | 36.94% |
| Use silhouette training for flat inputs | 59.10% | 39.96% |
| Fuse both seeds independently per frame | 60.06% | 40.35% |
| **Track through the clip** | **60.40%** | **40.74%** |
| Track and smooth angular velocity uniformly | 54.73% | 37.46% |
| Track and reduce smoothing at sharp turns | 60.51% | 41.10% |
| Same adaptive rule with stronger smoothing | 58.31% | 39.93% |

The first three rows average each seed’s separately scored outputs. The remaining rows score one combined prediction per layer. Seeds, designs, repeated poses and styles share frames. The 1,512 layer scores per combined method are correlated. The previous two-mark result of 59.41% was on a different set, now used for development.

We selected by equal mean visible IoU across both styles on the [previous 360 clean frames](PALM_PROJECTION.md), then froze checkpoint hashes and the rule before scoring new clips. Tracking won at 53.58% against 52.71% for independent fusion and 53.45% for adaptive smoothing. Adaptive smoothing scored slightly higher on the new set. We kept the frozen choice. The [benchmark](benchmarks/blender-palm-temporal.json) includes the alternatives, turn errors, control seeds, motion groups and largest losses.

* Compared with the previous fitter, tracking improved 47 of 54 clips in each condition. Compared with independent fusion it improved nine studio frames and hurt none after averaging both designs. It improved 20 flat frames and hurt five, including a loss of 16.99 points on the third recovery frame of the first front-facing body.
* Tracking reduced mean grip error from 0.47 to 0.34 px in studio and from 3.85 to 3.43 px in flat images versus independent fusion. Mean direction errors fell from 1.69° to 1.31° and from 5.24° to 5.16°. Mean absolute error in the angle turned between adjacent frames fell from 1.72° to 1.24° and from 4.33° to 4.32° over 324 transitions per style.
* Neither combined method missed a studio layer completely. Tracking reduced flat misses from 18 to 16 against independent fusion. The previous single-frame model missed 23 layers with seed 42 and three with seed 43, an average of 13. The new system improves mean IoU but **increases** that average complete-miss count.
* On the [earlier 384 px validation replay](../scripts/check_temporal_palm.py), visible IoU rose from 34.92% to 39.55% on flat inputs, 45.87% to 51.55% on hard edges and 60.34% to 62.00% in studio. Each subset contains only 32 layers and the styles use different body and camera combinations. The standalone command’s fitting function also exported 504 layers on the first new profile, covering all views, motions, designs and both styles. Its largest transform difference against the benchmark was under 0.00021. The benchmark batches clips for image inference and rescales the common palm axis for both designs. The command processes each clip and design separately.

## What the tracker does

The [silhouette network](../scripts/palm_projection.py) repeats the previous training on 14,784 cached poses, with the same seeds, crop errors, batch draws and 3,200 updates. Only the local gray channel changes. We replace it with 153 times the alpha fraction, rounded down as in the input loader. The spatial model that centers the first crop stays frozen. Flat mode uses the original body for this step, then normalizes the local crop to constant gray. Studio mode retains shading. The style is supplied by the caller.

The [tracker](../scripts/temporal_palm.py) averages three local predictions at offsets of 0 and ±0.16 radians, then aligns the estimated 3D orientation to the network’s 2D direction. It fuses orientations by projecting their matrix mean onto a proper rotation. This avoids averaging opposite signs of a projected width through zero.

Both seeds can agree on the wrong answer. Where their grip separation is below 2.25% of canvas width and their rotation distance is below 0.32, we retain the midpoint. The rotation distance is the Frobenius norm of the matrix difference divided by √2. Elsewhere we consider both seeds and the midpoint. Dynamic programming finds the path with the lowest sum of second differences in position and rotation, plus a 0.25 penalty per departure from the midpoint. Position differences are scaled by 1.5% of the canvas and rotation differences by 0.20. Clips shorter than three frames use independent fusion. These are engineering choices tested as a group.

**Why avoid smoothing every frame?** Uniform smoothing reduced studio IoU from 65.96% to 47.03% on a sudden move with holds, and from 50.77% to 31.99% on a reversal. It blended poses across a real change of direction. The adaptive control reduces the penalty as the measured change in angular velocity grows. It reached 65.40% and 48.35% on these same motions.

## When the whole clip is ambiguous

The front-view across-body wrist sweep has seven identical flat body images on each of the three profiles. The wrist angle changes inside the torso silhouette. We verified equality of every decoded grayscale and alpha pixel. All five automatic fusion rules had 13.00° mean angle error on these 21 frames. A sequence of identical inputs cannot specify the intended turn without another cue.

After seeing this failure we [simulated additional annotations](../scripts/check_temporal_anchors.py) from the rig. We scored only the five interior frames per clip, repeated for two designs. These are **assisted results on three selected clips**. They are excluded from model selection and the automatic scores. The fit keeps its predicted length, width, shear and visibility.

| Information supplied for the clip | Interior visible IoU | Direction error |
|---|---:|---:|
| None | 6.88% | 12.59° |
| First and last directions, interpolated | 10.01% | 1.41° |
| First grip held fixed | 31.66% | 12.59° |
| Fixed first grip and both directions | 53.37% | 1.41° |

Correct angles alone left large grip errors. The middle frame on the second profile had a 28.41 px grip error. Moving the supplied grip three pixels in each cardinal direction yielded 39.00% to 62.39% IoU with the original endpoint directions. Shifting both angles by −5° or +5° with the original fixed grip yielded 49.44% and 31.17%. The best silhouette overlap can occur away from the rig marks because shape and visibility errors also affect IoU.

Open `runs/blender-palm-temporal/assisted.html` to inspect all 30 interior layer comparisons. White pixels overlap, teal pixels are missing and orange pixels are extra.

## Use and reproduce

Supply one uninterrupted clip in frame order. Split unrelated motions before calling the command. Use `--style studio` for shaded bodies or `--style flat` for silhouettes. The example uses an ambiguous flat clip. Coordinates are absolute pixels from the top left. The neutral artwork is unoccluded and aligned with the neutral body.

```sh
run=runs/blender-palm-temporal
body="$run/confirmation/flat/fresh-1/front"
art="$run/fresh/fresh-1/front/neutral/tapered-longsword/unoccluded.png"
PYTHONPATH=src python3 scripts/fit_temporal_palm.py \
    --reference "$body/neutral/base.png" --art "$art" \
    --grip 171.09273 271.98427 --endpoint 111.07655 196.89306 \
    --category sword --style flat --output "$run/automatic" "$body"/across-*/base.png
```

For this example add `--fixed-grip 302.02 240.04 --directions -56.53 -44.39` and change the output directory to try the assisted fit. Directions are clockwise degrees from screen right. Use this only for an approximately uniform turn along the shorter arc. Pin the grip only for a stationary hand. Both overrides are optional. The command emits aligned RGBA layers and records seed disagreement, identical-input status and any overrides in `placements.json`.

Start from the [projection experiment](PALM_PROJECTION.md#reproduction) with its local caches and checkpoints, Blender and the Python palm dependencies including SciPy. The trained silhouette weights share the projection checkpoint directory. The new clips and selection are stored separately.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
sh scripts/blender_palm.sh --temporal
for seed in 42 43; do
    python3 scripts/palm_projection.py silhouette --seed "$seed"
done
python3 scripts/measure_temporal_palm.py development
python3 scripts/measure_temporal_palm.py select
python3 scripts/measure_temporal_palm.py confirmation
python3 scripts/check_temporal_palm.py
python3 scripts/check_temporal_anchors.py
python3 scripts/report_temporal_palm.py
python3 -m pytest -q
```
