# Grip Studio

Grip Studio is a local editor for fitting a transparent equipment PNG
across a 2D character animation. It uses CoTracker3 to propose grip
tracks from marked frames and gives the artist a separate brush for
equipment occlusion.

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
