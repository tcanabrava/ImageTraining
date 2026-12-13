# Training and inference baseline

The first model is a small conditional U-Net, trained from scratch as a fitting
baseline. It takes target body RGBA, reference body RGBA, reference equipment RGBA,
and XY coordinates. RGB inputs are premultiplied by alpha. It predicts equipment
RGB/alpha only. This is not a diffusion model, a design generator, or a temporal model.

Use Python 3.11+ with NumPy, Pillow, and PyTorch 2.2+. Select the PyTorch build for
your hardware before installing the package; the optional `train` extra is a
convenience, not a V100-compatible environment lock. Exact versions are recorded
in every run. Tests also require pytest.

```sh
export PYTHONPATH="$PWD/src"
python -m pytest -q
python -m equipment_fitter train \
  --manifest data/lpc-glove/dataset.json \
  --config configs/train-smoke.json \
  --output runs/glove-smoke --device cpu
```

Use `--device cuda` on an allocated GPU. It fails if CUDA is unavailable instead of
silently falling back to CPU. The 200-step smoke config checks the pipeline;
`configs/train-overfit.json` runs 1,000 steps for the single-design diagnostic.
Neither is a convergence guarantee or a GPU-time estimate.

The training sampler draws batches with replacement from a generator seeded once
per run. Checkpoints store the generator state so a resumed run uses the same
remaining batches. The small
pilot is cached in host memory. Batch size therefore need not be smaller than the
number of frames. The loss combines foreground-balanced alpha BCE, Dice loss,
visible RGB L1, and balanced premultiplied RGB error. RGB below zero target alpha
does not affect the loss. Checkpoints are saved atomically at logging intervals.

Outputs:

- `run.json`: configuration, code revision/dirty state, package versions, device,
  parameter count, dataset fingerprint, and resume provenance.
- `dataset.json`: exact training manifest (image paths refer to the original dataset).
- `metrics.jsonl`: loss and full train/validation metrics at logging intervals.
- `baselines.json`: empty-overlay and unchanged-reference comparisons.
- `last.pt`: model, optimizer, step, dimensions, and input contract.
- `summary.json`: final metrics, training throughput, and GPU peak memory if available.

Alpha IoU uses threshold 0.5; visible RGB MAE is measured on ground-truth foreground;
premultiplied MAE is averaged across the whole frame. Lower whole-frame error can
favor empty output for tiny items, so inspect alpha IoU and the visual previews.
Training-set glove metrics demonstrate fitting capacity only. `val: null` means
there are no validation designs, not a successful validation result.

## Resume

Use a new output directory and a config with a larger total `steps` value:

```sh
python -m equipment_fitter train \
  --manifest data/lpc-glove/dataset.json --config configs/train-overfit.json \
  --resume runs/glove-smoke/last.pt --output runs/glove-continued --device cuda
```

The dataset fingerprint, architecture, attachment mode, model width, batch size,
learning rate, and seed must match. Sampling continues from the stored generator
state. Legacy checkpoints retain their original per-step sampler when the
training targets are unchanged. Start a new run if the dataset contains training
targets that now match their reference and are excluded.

## Standalone inference

Extract a representative input for testing:

```sh
python -m equipment_fitter export-input \
  --manifest data/lpc-glove/dataset.json --sample metal-gloves --output data/glove-input
python -m equipment_fitter infer \
  --checkpoint runs/glove-smoke/last.pt \
  --base data/glove-input/base.png \
  --reference data/glove-input/reference.png \
  --reference-base data/glove-input/reference-base.png \
  --layout data/glove-input/layout.json \
  --output runs/glove-prediction --device cpu
```

Inference needs only the base sheet, layout, and one aligned reference pair. It
does not read the target equipment sheet. Output contains `equipment.png`,
`composite.png`, unchanged layout metadata, and timing information. The base input
is never modified. Default binary alpha fits opaque pixel-art equipment; choose
`--alpha-mode soft` to preserve predicted alpha values. Neither option guarantees
correct occlusion; visual quality remains a model-evaluation question.

References must currently be aligned RGBA frames at the training frame size. An
arbitrary generated glove illustration is **not yet a supported input contract**.
The next research stage must address reference normalization and appearance
conditioning, and train/evaluate with independent illustrations. This baseline
does not automatically infer frame layout or animation timing from a PNG.

## Apply a reusable rigid motion

For rigid equipment on an already calibrated animation, the CPU exporter
reuses the same placement with a different equipment PNG. The reference
uses the native frame dimensions and places its grip at the source grip
specified in the motion profile.

```bash
PYTHONPATH=src python -m equipment_fitter fetch-lpc \
  --selection configs/lpc-rigid-tool-walk.json --output data/lpc-rigid-tool-walk
PYTHONPATH=src python scripts/measure_lpc_tool_motion_corrections.py
PYTHONPATH=src python -m equipment_fitter fit-rigid-motion \
  --base data/lpc-rigid-tool-walk/west/base.png \
  --reference runs/lpc-tool-motion-corrections/references/hammer.png \
  --motion runs/lpc-tool-motion-corrections/profiles/six_corrections-west.json \
  --output runs/hammer-motion-export
```

The output contains the transparent `equipment.png` atlas and a `layout.json`
with the base frame cells and durations. Reusing the profile takes only the
base, item PNG, and profile JSON. The profile stores a two-component
`offset_px` and an `angle_degrees` per frame. Edit a frame's offset to nudge
only that frame. Positive angles rotate counterclockwise. Use the profile
with the same character, view, and frame timing. Enable `behind_body` for a
fully rear-layer item whose pixels are hidden wherever the body is opaque.
When Grip Studio matches the distance between two marks, the profile
adds a per-frame `axis_scale` and `axis_degrees`. The latter specifies the
axis in the displayed reference artwork, measured clockwise from the
horizontal. The exporter applies the stretch along that axis before
turning the item into its target pose.
For swings that pass in front of the body, a frame record can override
`behind_body`. The profile-level setting supplies the default for frames
without an override.

For pose-specific artwork, set `pose_reference` on any frame and supply
the matching slot via `--pose-reference SLOT=PNG`. The profile's
`pose_references` entries record each drawing's `grip_px` and
`angle_degrees` in the output facing. The renderer aligns the chosen grip
with the current frame and applies the difference between the two angles.
The default image still uses `--reference` and the profile's default
mirroring setting. The pose-specific PNGs are drawn as supplied.

```bash
PYTHONPATH=src python scripts/measure_lpc_tool_swing.py
PYTHONPATH=src python -m equipment_fitter fit-rigid-motion \
  --base runs/lpc-tool-swing/axe-west/base.png \
  --reference runs/lpc-tool-swing/axe-west/reference.png \
  --motion runs/lpc-tool-swing/axe-west/pose-bank-diagnostic-motion.json \
  --pose-reference cel-5=runs/lpc-tool-swing/axe-west/poses/cel-5.png \
  --pose-reference cel-3=runs/lpc-tool-swing/axe-west/poses/cel-3.png \
  --pose-reference cel-0=runs/lpc-tool-swing/axe-west/poses/cel-0.png \
  --output runs/axe-pose-bank-export
```

The cross-body check reuses the saved west-facing profile on the LPC
female walk. Prepare the second body and rerun the comparison after
generating the profiles above.

```bash
PYTHONPATH=src python -m equipment_fitter fetch-lpc \
  --selection configs/lpc-rigid-tool-walk-female.json --output data/lpc-tool-walk-female
PYTHONPATH=src python scripts/measure_lpc_tool_body_transfer.py
```

In Grip Studio, load the new base sheet with the original profile, nudge
one frame into place, then use **Apply shift to all frames** to carry the
correction through the cycle. This changes positions in the saved profile
while preserving angles and timing.

## Reference appearance diagnostic

Run an existing checkpoint through the same benchmark without further training:

```sh
PYTHONPATH=src python -m equipment_fitter.appearance \
  --checkpoint runs/iris-6257117/last.pt \
  --manifest data/lpc-footwear/dataset.json \
  --output runs/appearance-check --device cpu
```

On Iris, submit `sbatch hpc/appearance.sbatch CHECKPOINT MANIFEST` from the project
root. This uses the shared module/venv setup and saves `runs/appearance-JOBID/`.

The diagnostic accepts development manifests and excludes reference frames and
reference-identical targets. It reports per-design and pooled split
scores after the same binary-alpha threshold and 8-bit quantization as PNG export.
Target-foreground composite MAE penalizes missing equipment pixels, unlike RGB
error that ignores predicted visibility. Comparisons include unchanged model
output, copy-reference, and nearest visible-reference-palette projection in sRGB.
The copy baseline uses the centered reference for canonical checkpoints.
Projection preserves predicted alpha and cannot repair missing geometry.

A separate **palette oracle** projects target colors onto the reference palette,
using true target geometry. It measures a representation bound; it is not a valid
prediction and must not be presented as model performance. Reference-color
inversion probes output sensitivity while holding bodies and alpha fixed. Because
inverted references are outside this tiny training distribution, weak response is
evidence of limited color control, not proof the entire reference is ignored.
These are project diagnostic hypotheses, not reproduced paper methods.

## Reference-transfer experiment

`TrainConfig.architecture` selects `unet` (the default, including old checkpoints)
or `reference_transfer`. The experimental model predicts alpha and spatial query
features from bodies, coordinates, and reference alpha. A separate reference-body
encoder provides keys. Attention over visible reference equipment locations mixes
their original RGB values to produce fitted colors. Equipment RGB cannot affect
alpha or attention weights; changing it changes only transferred colors.

This is a project-designed spatial attention ablation, not a reproduction of a
paper. It has a restrictive color basis, cannot produce colors outside the reference RGB convex hull,
and does not establish independent-illustration support. It separates appearance
from correspondence to test the observed failure, without generating body pixels
or motion. No color augmentation is used in this first comparison: architecture
is the intervention, with the existing training recipe held fixed. Parameter
counts are recorded; this is not a parameter-matched architecture study.

Run `sbatch hpc/compare.sbatch` on Iris. One allocated GPU runs both architectures
for 200 updates at seeds 42, 43, and 44, exports previews, and evaluates each final
checkpoint. Outputs go to `runs/compare-JOBID/`, including `comparison.json`.
All seeds are reported; validation is not used to choose a seed or stopping step.
A stronger color-transfer constraint may trade off silhouette quality, so compare
both foreground composite error and alpha recall by design.
