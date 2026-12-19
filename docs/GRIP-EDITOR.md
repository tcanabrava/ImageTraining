# Grip Studio

Grip Studio is a local editor for fitting a transparent equipment PNG
across a 2D character animation. It can fit the right hand from
silhouettes, track marked grips with CoTracker3 or interpolate manual
marks. A separate brush controls equipment occlusion.

## Open the editor

From the repository root, run `python scripts/run_grip_editor.py`.
Open [Grip Studio](http://127.0.0.1:8765/). The server binds to localhost.
The provided diagonal and return-cut examples appear when their
Blender renders are available under `runs/`. The native 384 × 384
studio versions appear first when available. The selector also offers
the original 96 × 96 benchmark versions. Custom projects use PNG frames
in filename order, all on the same canvas. Load the equipment as a
separate PNG. Use **100%**, **200%**, or **400%** in the preview footer
to inspect the grip at a chosen scale. Zooming preserves the original
pixel coordinates of marks and strokes. Turn on **Pan** or drag with the
middle mouse button to move around a zoomed frame.

## Fit and review the right hand

This experimental mode assumes a full body with MakeHuman-like proportions,
the same neutral pose as the examples and a fixed, nearly frontal camera.
It fits the character's right arm. Side views, stylized proportions,
hidden hands and wrist turns can give plausible-looking wrong answers.

1. In **Handheld**, open **Diagonal swing** or **Return cut**. The examples
   include a neutral body and reference marks. For your own clip, load
   2–120 bare character frames or sheet cells in motion order. Use **Load
   neutral body PNG** for a bare reference on the same canvas. All body
   images need a transparent background. Load a separate equipment PNG
   and set its grip and tip at the intended neutral scale.
2. Choose **Fit grip & direction**. Only the neutral and moving alpha
   channels reach the solver. It pads rectangular frames to a square,
   fits at 576 px and returns positions in original pixels. It needs no
   character marks. Existing marks override the fit in preview and export.
3. Use **Marks** and **Show arm skeleton** to see the raw shoulder, elbow,
   wrist and grip in blue. The grip circle and dashed line show the
   placement after corrections. Turn **Use fitted motion** off to compare
   with the original interpolation and any supplied blade guides.
   Previewing a CoTracker track also turns the fit off.
4. Choose **Review next** to cycle through amber frames. The editor
   selects **Mark grip** or **Mark blade tip** and explains the flag.
   Click to correct that component. A frame can need both corrections.
   Watch the full clip too. The two fits can agree on a misplaced grip.
5. Use **Adjust overlay** for small changes and **Hide** for occlusion.
   **Export layers** saves transparent equipment layers without the
   skeleton. **Save marks** stores the estimates, corrections, strokes and
   active mode. Reload the same frames and equipment before **Load marks**.
   A custom neutral PNG is needed again only to rerun the solver.
6. To reuse the motion, load another equipment PNG after fitting or
   reopening the marks. Set the new item's grip and tip. The editor keeps
   the grip and direction corrections, resets the item-specific brush
   strokes and scales the new artwork by its own reference length.

The editor keeps the original prediction separate from the edits. Between
grip marks up to four frames apart it uses the usual cubic interpolation.
Elsewhere it adds local offsets to the fitted grip. Tip edits change the
angle along the shorter arc and adjust length on a logarithmic scale.
An isolated correction fades over the next three frames in each direction.
Offsets between marks up to seven frames apart interpolate continuously.

### Setup and checks

The optional CPU solver needs SciPy, the 81 files in
`runs/blender-skeleton/model/` and `runs/blender-skeleton/edges.so`.
Follow the [template setup](SKELETON.md#reproduction) through the
`g++` command, then restart Grip Studio. Existing templates can be reused.
The editor keeps only the last fit in memory. The other workflows work
without these files. Fitting is disabled during annotation trials.

Run `python3 scripts/measure_editor_skeleton.py` with both 384 px examples
to score the unedited predictions against Blender landmarks. Each clip
has 21 frames. Grip error is Euclidean distance. Direction error is the
absolute angle between projected axes, wrapped at 180°.

| Clip | Mean grip error | Mean direction error | Grip errors >7.68 px flagged | Direction errors >30° flagged |
|---|---:|---:|---:|---:|
| Diagonal | 24.36 px | 30.13° | 1 of 10 | 8 of 8 |
| Return cut | 10.10 px | 14.17° | 3 of 10 | 2 of 2 |

The grip flag checks for an off-canvas grip or disagreement exceeding
2% of the longer canvas side between the joint refit and the regularized
fit. It fired on five frames and missed 16 of 20 large grip errors.
The direction flag checks for disagreement above 15° or a wrist
information score below 100. It fired on 20 frames and caught all ten
large direction errors. These thresholds were explored on the same two
examples. The flags have no calibrated confidence level. The editor
suppresses a flag when its component has a mark or the grip comes from
short-gap interpolation.

With the six supplied grip marks per example, applying fitted offsets
between them gave mean errors of 7.88 and 10.91 px on the 15 unmarked
frames of each clip. Preserving cubic interpolation gave 3.36 and
4.17 px respectively, matching the original editor. These checks cover
synthetic poses and give no evidence of improved equipment IoU or
accuracy on artist-drawn sprites.

## Apply and edit a rigid motion profile

Open **Rigid motion** in the top bar. Load a `fit-rigid-motion` profile,
the matching base spritesheet, and an aligned equipment PNG the size of
one frame. The profile supplies the frame cells and timing. **Open hammer
example** loads the corrected LPC walk when the files from the
[rigid motion experiment](TRAINING.md#apply-a-reusable-rigid-motion) are available.
**Open axe swing test** loads the 128-pixel swing benchmark after running
`PYTHONPATH=src python scripts/measure_lpc_tool_swing.py`.
**Open axe pose bank** loads the same swing with three approved artwork
slots and a target-guided selection for the two measured swing cels.

Choose a frame on the timeline and use the arrow buttons to nudge the
equipment on that frame. With the preview focused, the keyboard arrows
also nudge. Hold Shift for five pixels. For a body that needs the same
position correction throughout the walk, nudge one frame into place and
choose **Apply shift to all frames**. **Undo edit** reverses the shared
shift in one step. **Reset frame** restores that frame's shared placement.
Load a different equipment PNG to apply the edited motion
to that item, or **Save motion profile** to reuse it from the CLI or editor.
Use **Behind body on this frame** when an item crosses in front of the
character during a motion. The change is stored with that frame, and
**Undo edit** restores its previous layer order.

Enter a value under **Rotation (degrees)** or use the turn buttons to
rotate the current drawing around its grip. The buttons turn one degree
at a time, or ten with Shift. Positive angles turn counterclockwise.
The saved angle applies to this frame's artwork and can be undone or reset.

**Fit with grip and tip** aligns two corresponding points in one edit.
Mark a grip and tip on the equipment reference, then mark the desired
points on the target frame. The points can be any two matching features
along the shaft. Enable **Match marked length** to stretch only along that
axis. The editor remembers the reference marks for that artwork during
the session. Click the reference pane again to replace that pair.

To keep different artwork for a pose, select the frame and use **Add
frame-aligned pose PNG**. Use an equipment-only image placed on that frame's
canvas. The editor records the current grip and rotation for the new
artwork slot. Use **Frame artwork** to switch between slots while keeping
the frame's grip, rotation, and layer order. When reopening the profile,
choose each saved slot under **Artwork slot** and reload its PNG separately.

**Export frame** saves the selected transparent layer. **Export layers**
saves a ZIP with the equipment-only atlas and its frame layout and timing.
The preview and ZIP use the same renderer as `fit-rigid-motion`.

## Fit and reuse a headwear placement

1. Select **Headwear** in the top bar. Open **Import a spritesheet** and
   choose a PNG with an unpadded grid. Enter the cell dimensions, first
   cell, frame count, and uniform frame time in milliseconds. Cells are
   numbered left to right, then top to bottom, starting at one. Use one
   animation and facing per placement track. PNG sequences still work.
2. Load an item PNG drawn for that facing. Set its attachment point,
   then mark the matching point on the character in a clear frame.
   Headwear uses integer-pixel translations at the source resolution
   when no rotation is applied. Use **Adjust overlay** and the turn
   controls to rotate the item about the attachment point. Rotation
   marks interpolate between edited frames.
3. Use **Suggest head positions** to propose the remaining marks. Review
   the composite, correct uncertain frames, and use **Accept suggested
   positions** to store the accepted marks. The silhouette locator runs
   without model weights. **Use trained head locator** appears when a
   local checkpoint and PyTorch are available.
4. Load another item PNG in the same orientation and set its attachment
   point. Head positions and rotations carry over. Use **Save head
   placement** to reopen them later on the same
   base animation, even with a different equipment reference. The file
   checks the base image content and, for sheets, the selected cells.
5. **Export layers** saves a ZIP. A sheet import yields `equipment.png`
   with the same atlas dimensions, transparent unused cells, and an
   `equipment.json` mapping with cell positions and the entered frame
   time. The ZIP also contains the individual transparent equipment
   frames. The original source PNG remains untouched.

A sheet may be up to 4096 × 4096 pixels with up to 120 selected cells.
Each cell is 2–512 pixels per side. The current importer expects a regular
grid and a single frame time for the selected range.

### Train the optional head locator

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_headwear_training.py
PYTHONPATH=src python scripts/train_mpfb_headwear.py --absolute
PYTHONPATH=src python scripts/train_mpfb_headwear.py
```

The paired model compares crops from the marked frame and the target
frame. The absolute model estimates each head position independently.
The paired training run writes `runs/mpfb-headwear-fit/headwear.pt`,
which the editor discovers automatically. Use `--headwear-checkpoint`
to point the server at a different checkpoint. Restart the server after
retraining so it reloads the weights.

| Head placement on 128 held-out synthetic layers | Mean mask IoU | Mean anchor error |
|---|---:|---:|
| Keep the reference at its starting position | 0.6685 | 6.85 px |
| Track the top of the local silhouette | 0.6235 | 14.44 px |
| Train on individual head crops | 0.7768 | 3.84 px |
| Train on pairs of head crops | 0.7789 | 2.48 px |
| Translate using the exact Blender anchor | 0.8036 | 0.00 px |

The paired model scored higher than static placement on both held-out
bodies. A separate LPC check used the matching authored view for each
helmet. The silhouette path scored 1.0000 on those 48 masks, while the
synthetic-trained model produced the static result after rounding to
whole pixels. To reproduce the LPC check on the three prepared folds,
run `PYTHONPATH=src python scripts/measure_lpc_headwear.py`. The trained
path is optional in the editor. See the
[headwear benchmark](benchmarks/mpfb-headwear-fit.json).

### Headwear rotation and additional item views

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_headwear_training.py -- --projection-bank
PYTHONPATH=src python scripts/train_mpfb_headwear_projection.py
PYTHONPATH=src python scripts/train_mpfb_headwear_projection.py --seed 7319
PYTHONPATH=src python scripts/train_mpfb_headwear_projection.py --evaluate-only --ensemble-seed 7319

ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_headwear_training.py -- --projection-replication
PYTHONPATH=src python scripts/train_mpfb_headwear_projection.py --evaluate-only --ensemble-seed 7319 --replication
```

Each set covers 128 unoccluded layers from two synthetic bodies, four
facings, and two helmet designs. The rig-projection conditions use
projected head positions and rotations. The learned conditions take
one marked starting head on each facing and estimate the remaining
positions and rotations from the clean character images. The view-bank
conditions select from independently rendered item orientations and
rotate the chosen view in the image plane. The ensemble was fixed before
scoring the reserved profiles.

| Headwear fit | Original IoU | Reserved IoU |
|---|---:|---:|
| Exact position, one view and no turn | 0.8036 | 0.8054 |
| Exact position and in-plane turn, one view | 0.9043 | 0.9021 |
| Exact pose, five views | 0.9177 | 0.9248 |
| Exact pose, 49 views | 0.9576 | 0.9546 |
| Estimated pose, five views with the ensemble | 0.8920 | 0.8834 |
| Estimated pose, 49 views with the ensemble | 0.9076 | 0.8969 |

Grip Studio exports the single-view rotation path. The orientation
estimator and view-bank comparison run offline. On the original 128
frames, the Chromium export averaged 0.9045 IoU with the projected
position and turn loaded as reusable marks. See the
[headwear projection benchmark](benchmarks/mpfb-headwear-projection.json).

## Inspect a finished review

Select a native-resolution demo and click **Open finished review** to
load all 21 editable grip marks and the saved occlusion strokes. The
review opens with panning on and guides hidden. Choose a marking tool
when you want to make a correction. You can
also open the [diagonal review](http://127.0.0.1:8765/?review=diagonal)
or the [return-cut review](http://127.0.0.1:8765/?review=return-cut)
directly. These links require the review assets under
`runs/grip-studio-high-resolution-review/`.

Use **Composite** to see the current equipment layer over the clean
character frame, and **Target** to see the separately rendered studio
layer over the same base. The studio target uses approximate posed-body
visibility for visual comparison. Use **Marks** to show the editing
guides. **Undo edit** and **Redo edit** work for grip marks, blade tips,
reference points, and brush strokes. The keyboard shortcuts are Ctrl+Z
and Ctrl+Shift+Z, or Command+Z and Command+Shift+Z on macOS.

After placing a grip, use **Adjust overlay** to inspect and seat the
equipment on the composite. The arrow controls move it one native pixel
at a time. Hold Shift with an arrow key for five pixels. The turn and
length controls adjust the projected direction and length. **Apply**
saves the change as one undoable edit. **Apply grip shift to other marks**
is optional and translates the other grip marks by the same amount.

Interpolated grip placement, manual editing, and exports work with the
base Python dependencies. CoTracker3 uses PyTorch and the official
pinned source at
`data/cache/cotracker3/co-tracker-82e02e8029753ad4ef13cf06be7f4fc5facdda4d`
and `data/cache/cotracker3/scaled_offline.pth`. The app uses a 256 × 256
tracker input on CPU. Start the server with `--device cuda` to use the
tracker on a compatible GPU.

The model and source are available from the
[official CoTracker repository](https://github.com/facebookresearch/co-tracker/tree/82e02e8029753ad4ef13cf06be7f4fc5facdda4d)
and [official checkpoint repository](https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth).
The expected checkpoint SHA-256 is
`2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834`.

## Mark, review, and export

1. Set the grip and tip on the equipment reference.
2. Mark the grip on a few character frames. Add blade tips on frames
   where the desired direction or length changes. The example animations
   come with separate blade guides for comparison.
3. Track the grip through the frames. A track can start from either
   neighboring mark. Large disagreements or missing visible points are
   flagged for review and use the keyframe interpolation. Use **Preview tracked grips** to
   switch between the visible tracked results and the default interpolation.
4. Use **Suggest next mark** and inspect the frame. The editor prioritizes
   flagged frames. Add marks and track again as needed.
5. Brush **Hide** over portions of the equipment that should be covered
   by the body. **Reveal** restores the affected equipment pixels.
6. Export a transparent PNG for a frame or a ZIP of transparent
   equipment layers. The original base is used for preview. Save the
   marks to resume work after loading the same PNGs again.

The sparse-mark review and correction workflow draws on
[MedSAM2](https://arxiv.org/abs/2504.03600) and
[DeepIGeoS](https://arxiv.org/abs/1707.00652). This prototype runs
CoTracker3 for tracking and applies the brush edits directly as an
alpha mask.

## Initial tracking check

Run `PYTHONPATH=src python scripts/measure_grip_editor_tracking.py`
with the two demo renders and the CoTracker3 checkpoint. It scores the
same visible-track and fallback policy used by the preview against
interpolation, using existing manual marks and exact blade guides.

| Motion and number of marks | Interpolation IoU | Tracker preview IoU |
|---|---:|---:|
| Diagonal, four | 0.1946 | 0.2096 |
| Diagonal, six | 0.2045 | 0.2153 |
| Return cut, four | 0.3086 | 0.2394 |
| Return cut, six | 0.4413 | 0.3665 |

The comparison covers 15 unmarked frames per motion and mark layout.
The tracker flagged 39 of 60 cases. The editor keeps interpolation
active when tracking completes and displays tracked placements on
request. The reported overlap uses the shared research warp with
Blender blade guides. See the [scores](benchmarks/grip-editor-tracking.json).

## Native-resolution grip marking check

Run `PYTHONPATH=src python scripts/measure_grip_editor_native_marks.py`
after rendering both 384 × 384 clips. The comparison measures the same
13 unmarked frames per motion with the same blade guides. The old marks
are scaled from the 96 × 96 frames. The new marks were placed visually
on the clean native frames.

| Grip inputs | Diagonal IoU | Return cut IoU |
|---|---:|---:|
| Six scaled marks from 96 × 96 | 0.1905 | 0.4986 |
| Six visual marks at 384 × 384 | 0.1913 | 0.4288 |
| Eight visual marks at 384 × 384 | 0.1970 | 0.4107 |
| Six native marks with a simulated correction | 0.3694 | 0.5165 |
| Exact grip supplied on eight frames | 0.5622 | 0.5620 |
| Exact grip supplied on every frame | 0.7451 | 0.8153 |

The simulated correction is a post-hoc check. It measures the offset
from the visual mark to the exact Blender grip on the windup frame and
applies that offset to every visual mark in the clip. This tests whether
one accurately corrected mark might improve the fit on other frames.
The script writes per-frame results and review images with separate
base, equipment, and target PNGs under `runs/grip-native-marks/`.

## Overlay adjustment pilot

Render the 384 × 384 studio versions of `inside-sweep` and `high-cross`
using the command below and substituting those motion names. Start the
editor with `--annotation-trial shared-guides` to compare editing methods
with the same projected blade guides, or `--annotation-trial manual-guides`
to supply the blade tips visually. Both trial modes omit prepared marks
and keep target layers out of the editor.

Run `PYTHONPATH=src python scripts/measure_grip_overlay_trial.py` to
replay the recorded annotations and score the same 15 unmarked frames
per clip. One assistant marked the clean frames and adjusted the windup
overlays without viewing the targets. The pilot used six marked frames
in each condition and did not measure human editing time.

| Placement method | Inside sweep, shared blade guides | High cross, shared blade guides | Inside sweep, visual blade guides | High cross, visual blade guides |
|---|---:|---:|---:|---:|
| Six ordinary grip marks | 0.3598 | 0.4664 | 0.1229 | 0.2485 |
| Adjust windup only | 0.3529 | 0.4626 | 0.1236 | 0.2468 |
| Apply the windup shift to all marks | 0.3132 | 0.4228 | 0.0837 | 0.2265 |
| Apply the shift and track three hand points | 0.3132 | 0.4310 | 0.0837 | 0.2293 |
| Supply exact grips on every frame | 0.7856 | 0.8055 | 0.2120 | 0.3431 |

The tracked variant uses a wrist point and two knuckle points from the
windup. The track passed the visibility and agreement checks on zero
inside-sweep frames and four high-cross frames. The last row uses the
rig grips to measure the remaining error from the blade guides and
rendering. The script writes per-frame results and layer comparisons
under `runs/grip-overlay-trial/`.

## Learning blade geometry from hand crops

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_grip_training.py -- --blade-basis
PYTHONPATH=src python scripts/train_mpfb_blade_basis.py
```

The model uses a native 96 × 96 crop from the clean character frame,
centered on the interpolated grip. It predicts the grip offset, blade
direction and projected length, and blade width. Training uses 640
renders from five synthetic bodies. The checkpoint was selected on
126 renders from two separate calibration bodies. The two overlay
pilot clips and their bodies were excluded from training and checkpoint
selection. Their scores reuse the same 30 unmarked frames and the same
equipment reference and visual grip marks as the overlay pilot.

| Fit | Inside sweep IoU | High cross IoU | Pooled IoU |
|---|---:|---:|---:|
| Six visual grip and blade marks | 0.1229 | 0.2485 | 0.1857 |
| Learned blade geometry with the original grips | 0.2672 | 0.3442 | 0.3057 |
| Learned grip and blade geometry | 0.3309 | 0.4112 | 0.3711 |
| Learned grip and blade geometry with three-frame smoothing | 0.3580 | 0.4626 | 0.4103 |
| Exact Blender grips and blade geometry | 0.7856 | 0.8055 | 0.7956 |

Three-frame smoothing was added after the initial comparison. The
smoothed fit improved 22 frames and worsened eight relative to the
visual fit. The script writes the checkpoint, frame scores, and separate
base, equipment, and target PNGs under `runs/mpfb-blade-basis/`. Use
`--evaluate-only` to score the saved checkpoint again. These measurements
cover one equipment design rendered on synthetic characters.

## Rendering the larger examples

With the isolated MPFB profile, use the native-size studio renderer for
each motion and restart the local server after both renders finish.

```sh
for motion in diagonal return-cut; do
    ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
        --factory-startup --python-exit-code 1 --python scripts/render_mpfb_sword_swing.py -- \
        --motion "$motion" --inbetweens 3 --resolution 384 --editor-preview
done
```

The studio renders have their own directories under `runs/`. They
preserve the pose layout while providing native body and equipment
images for inspection. The high-resolution example keyframe grips use
the rig guides. The 96 × 96 Cycles renders and the original manual
marks supply the tracking benchmark.
