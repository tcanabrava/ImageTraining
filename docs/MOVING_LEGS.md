# Fitting boots to moving hips

The [previous tracker](LEG_TRACK.md) can explain a step by bending a
leg forward or backward. A sideways step seen from the front is a hard
counterexample. Bending the knee can lift the foot on screen, but does
little to move it to the side. The fitter sometimes pulled the ankle
several pixels upward while trying to follow the wrong outline.

## What changed

The [moving fitter](../scripts/moving_legs.py) takes an extra input,
the bare neutral body aligned with the marked neutral pose and boots.
It needs no target joints, camera labels or training checkpoint.

1. Estimate how far the hips moved. Align a 24 × 18 patch around the
   waist by correlation and refine the best translation with a robust
   loss. A change in the height of the crown constrains vertical motion.
   Waist matching alone was about ten pixels off on one side-view frame
   with a swinging arm. Search limits after refinement are ±17 pixels
   horizontally and ±8 vertically on the 96 × 96 canvas.
2. Align the bare target to the neutral hips. Keep the 685 original
   hypotheses per leg and add 3,120 with lateral thigh rotation up to
   16° in either direction. The knee and foot bend in that rotated
   plane. Near the front we reward covering the whole limb more strongly
   when ranking individual hypotheses. The trigger is a projected depth
   axis with horizontal component below 20 pixels per model unit.
3. Pair the best 48 candidates per leg plus rest, score their combined
   outlines, and look ahead through the clip as in the original tracker.
   Refine the chosen pair using 81 nearby angle combinations per leg.
   For each leg keep the original and the 16 best against the other leg,
   then score their combinations. The final adjustment is per frame.
4. Return the joints to the target coordinates and use the same
   [overlapping boot projection](../scripts/boot_overlap.py) for all
   methods. This assumes similar left and right boots.

## Comparisons

All numbers are mean visible mask IoU at alpha 128. Fixed is the
previous tracked 3D fitter with overlapping art. Translation uses
the original fitter on aligned silhouettes. Reranking changes only
the single-leg ranking rule. Lateral adds sideways poses. Refined
adds the local search. True joints uses Blender labels for diagnosis.

| Study | Layers | Fixed | Translation | Reranking | Lateral | Refined | True joints |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Side step](benchmarks/moving-legs.json) | 72 | 51.99% | 58.95% | 59.03% | 76.10% | 79.40% | 86.72% |
| [Diagonal travel](benchmarks/moving-confirm.json) | 180 | 40.72% | 50.51% | 50.97% | 73.97% | 75.49% | 81.45% |
| [Stationary replay](benchmarks/moving-stationary.json) | 288 | 71.71% | 71.76% | 71.76% | 71.93% | 73.22% | 75.14% |
| [Turn control](benchmarks/moving-control.json) | 48 | 68.64% | 73.67% | 73.67% | 76.88% | 77.17% | 78.71% |
| [With turn](benchmarks/moving-turn.json) | 48 | 62.18% | 65.58% | 65.58% | 67.52% | 69.21% | 72.57% |

We developed the registration, front-view ranking and refinement
on the [side step](../configs/blender-moving-legs.json), which includes
a neutral first frame. The [diagonal test](../configs/blender-moving-confirm.json)
used ten new poses, two new bodies and three views with no neutral
target. The primary comparison holds each image and design fixed.

| Diagonal travel | Layers | Fixed | Translation | Lateral | Refined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Front | 60 | 6.53% | 16.69% | 73.34% | 75.73% |
| Left 38° | 60 | 48.04% | 70.01% | 74.59% | 75.59% |
| Right 80° | 60 | 67.57% | 64.85% | 73.96% | 75.13% |

The weak fixed baseline at the front explains much of the overall
gain. The complete method improved 171 layers and hurt nine. The
worst loss was 12.66 points on ankle boots at 80°. Complete misses
fell from 38 to zero, and layers below 10% from 45 to zero. Boundary
F1 rose from 31.84% to 64.33%. Mean ankle error fell from 8.635 to
0.727 pixels and displacement error from 3.552 to 0.977 pixels per
frame. The final search improved 112 layers but worsened 62 relative
to the coarser lateral result. The remaining six tied.

On the stationary replay, the old score reproduced exactly. Mean IoU
improved, but 83 layers lost overlap and mean ankle error rose from
0.352 to 0.374 pixels. This is a reason to keep both options available.

## What happens when the artist turns the character?

We rendered the same [steps](../configs/blender-moving-control.json)
with and without a [body turn](../configs/blender-moving-turn.json)
of up to 34°. IoU fell from 77.17% to 69.21%. Mean ankle error
increased from 0.438 to 0.510 pixels, while toe error rose from 0.368
to 1.567. Even supplying true joints gave just 72.57% on the turn.
The neutral artwork and projection were also limiting the result.

The optional [facing selector](../scripts/project_boot_facings.py)
takes two additional sets of neutral body, neutral landmarks and boot
art. Each frame uses the view with the least squared difference in
upper-body alpha after waist alignment. We fit the full sequence
for each selected reference to preserve temporal context. No target
joint or angle is supplied. The chosen reference can change on each
frame. The [one-view turn study](BOOT_TURN.md) compares motion errors
for this selector and two ways to transfer a single drawing. Perceived
flicker at a switch remains untested.

| Study | Layers | One view | Automatic | Nearest true yaw | Best IoU per layer |
| --- | ---: | ---: | ---: | ---: | ---: |
| [No turn](benchmarks/facings-control.json) | 48 | 77.17% | 77.17% | 77.17% | 77.24% |
| [Positive turn](benchmarks/facings-turn.json) | 48 | 69.21% | 74.69% | 76.02% | 76.60% |
| [New negative turn](benchmarks/facings-pivot.json) | 54 | 63.99% | 76.02% | 76.49% | 77.35% |

The last two columns use labels for diagnosis. We examined the first
turn with [additional references](../configs/blender-moving-facing.json)
at +15° and +30° while designing the rule. It always chose the
original reference on the control. We fixed the rule before the
[opposite turn](../configs/blender-moving-pivot.json) with another body,
two new cameras and references at −15° and −30°. The two extra
neutral poses are excluded from scoring. Of 54 layers, 43 improved,
two worsened and nine tied. The worst loss was 9.41 points. This
check covers just 18 body frames from nine poses.

All studies use a fixed orthographic camera, synthetic MakeHuman bodies
and the same three MakeClothes designs. The many layers share motion.
These tests do not establish transfer to painted sprites, mismatched
shoes or camera motion. The fitter also assumes the waist and crown
remain visible. An arm above the head can interfere with alignment.

## Use and reproduce

From the repository root, use Blender, g++, the cached MPFB 2.0.18
source, NumPy, Pillow and SciPy. Each pose and artwork file is a
96 × 96 RGBA tile. Supply the bare frames in playback order, with
no cuts, and a new output directory. The neutral landmarks use the
same JSON as the [stationary fitter](LEG_TRACK.md).

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/project_moving_boots.py \
  --source neutral/base.png --joints neutral/joints.json \
  --art neutral/boots.png --output fitted poses/*.png

python3 -B scripts/project_boot_facings.py \
  --reference neutral/base.png neutral/joints.json neutral/boots.png \
  --reference turn15/base.png turn15/joints.json turn15/boots.png \
  --reference turn30/base.png turn30/joints.json turn30/boots.png \
  --output fitted-turn poses/*.png
```

Both commands write numbered RGBA layers. The second also records the
zero-based reference index per frame in `facings.json`. The normal
inference and stationary projection commands are unchanged.

To regenerate the reports, also provide the expanded MakeClothes assets
and RAM-backed `/tmp`. The evaluators build the model and render in
temporary directories. They freeze predictions before scoring against
target labels and check the recorded baselines on the replays.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for study in legs confirm stationary control turn; do
  python3 -B scripts/score_moving_legs.py "$study"
done
for study in control turn pivot; do
  python3 -B scripts/score_boot_facings.py "$study"
done
python3 -B -m pytest -q
```
