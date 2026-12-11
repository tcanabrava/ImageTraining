# Separately authored paired references

The pipeline now supports a separate reference image for canonical models. This is
an input/data capability, not evidence that a model handles independent artwork.
There is currently **no accepted real external-reference benchmark** in this project.

Add an optional `reference` object to a normal dataset sample:

```json
"reference": {
  "kind": "separately_authored",
  "image": "references/item.png",
  "provenance": "references/item.json"
}
```

The image must be nonempty RGBA at the dataset frame size. Provenance must contain
`creator`, `source` (source URL or full prompt/model details), `rights`,
`design_description`, `method` (`human_drawn` or `text_to_image`), `image_sha256`,
`target_design_id`, `target_fingerprint`, and a `pairing_review` with
`status: accepted`, a nonblank `reviewer`, and substantive `notes`.
The authoring command fills in the target design and fingerprint from the body,
equipment sheet, and frame layout. If those change, prepare and review a new pair.
Target inspection informing a text prompt must be disclosed; do not call that an
independently invented matching design. Rights records are declarations, not an
automated licensing determination.

Reference images and provenance bytes enter the dataset fingerprint. Validation
rejects missing/pending reviews, altered image hashes, incorrect sizes, empty
references, and exact visible target-frame duplicates even after translation.
It cannot establish authorship, detect every resize/edit/trace, or determine that
two drawings actually depict the same item. A review remains necessary.

Training reads the external image instead of cropping equipment targets. Only
`canonical_transfer` accepts it: no reference body is fabricated from the targets.
Export copies the supplied image and its provenance byte-for-byte. Canonical
inference centers the image in memory without a reference-body file. Inference receives
no target sheets. Prediction manifests omit the external-reference declarations
because those declarations describe supervision, not predicted assets.

For backwards-compatible evaluation, `reference_frame` remains an excluded target
index even with external art. It does not determine the external input image.
This sacrifices one target frame but keeps comparisons with old runs consistent;
a future all-target protocol must explicitly change that choice. The copy-reference
baseline copies the same centered image that canonical inference receives.

## Preparing review dossiers

```sh
PYTHONPATH=src python -m equipment_fitter.authoring \
  --manifest data/reference-authoring-targets/dataset.json \
  --output data/reference-authoring-review
```

This copies targets with their source credits/provenance, exports target contact
sheets, and creates pending per-sample reference metadata plus a deliberately
untrainable draft manifest. Add actual separate artwork, review it, and then run:

```sh
PYTHONPATH=src python -m equipment_fitter validate \
  data/reference-authoring-review/draft-dataset.json
```

Review matching silhouette, construction, color placement, component count and
view—not just category. Prefer agreeing a design specification first, then having
references and animation layers authored against it. A text-only redraw of an
existing sprite is unlikely to reproduce all details. Do not invent matching
labels or use model predictions as ground-truth equipment layers.

## First authoring trial

`configs/lpc-reference-authoring.json` pins a credited lace-cuff target subset.
It is an unscored authoring trial, not a new frozen test. The built-in image_gen
tool generated a candidate without image inputs, using a text description informed
by inspection of the targets. The exact [prompt](REFERENCE_CANDIDATE_PROMPT.txt)
and [review](benchmarks/reference-authoring-trial.json) are versioned. The candidate
is saved locally at `data/reference-authoring-candidates/lace-cuffs-v1.png`.

**Rejected:** the candidate has broad ornate frills, whereas targets are tiny,
narrow bands. It also has a 1536×1024 canvas instead of the required 64×64. It is
RGBA with transparency, but is not an accepted same-design pair. No resizing or
acceptance was used to hide the mismatch. No training/HPC model scores were run on
it. The draft review dossier remains pending; all assets under data/ remain ignored
by Git. The geometric software-test fixtures are not real paired-reference data.

Next obtain a coherent design-first reference/layer pair (artist-authored, or a
reviewed reference followed by separately authored target layers), keep new family
splits isolated, and freeze a fresh evaluation set. The consumed slippers/tabi
set remains unavailable as untouched evidence for subsequent model changes.

## Independent footwear evaluation draft

Start with two paired designs, the diagonal-strap shoe and split-cuff boot
below. Once these can be reviewed and reproduced, use the remaining briefs to
build a ten-family evaluation set. These are authoring specifications. None
currently has reviewed artwork or a frozen test entry.

Each design uses the existing 64×64 base body and the same four walk directions
as the LPC development benchmark. Author one standalone equipment reference
per direction on a transparent canvas, with no body. A separate fitting pass
draws equipment-only RGBA layers over the supplied body pose guides using the
same written spec. The reference author works from the spec and does not see
the fitted layers. The fitting author uses the spec and clean body guides.
Reviewers compare the two after both are drawn.

| Design brief | Features to match in review |
|---|---|
| Diagonal-strap shoe | Warm brown low shoe, one cream diagonal strap, one dark square buckle. |
| Split-cuff boot | Slate mid-height boot, a shallow V at the outer cuff, one copper rivet on each side. |
| Two-loop sandal | Tan sole, charcoal heel loop, one teal forefoot loop, open toe. |
| Quilted ankle shoe | Dark plum shoe, cream seam across the instep, two charcoal quilt panels on the side. |
| Split-toe raised sole | Pale gray fabric, dark split at the toe, thick navy outsole, teal heel pull. |
| Wide-toe rain boot | Mustard ankle boot, wide toe box, dark green outsole, two fine cuff rings. |
| Laced wrap | Deep red cloth, one cream X over the instep, narrow charcoal sole. |
| Capped hiking shoe | Muted blue body, round tan toe cap, dark outsole, one red lace crossing. |
| Layered heel boot | Charcoal upper, plum heel panel, ochre welt and a stepped heel. |
| Open-heel clog | Ochre closed toe, one inset brown vent on the side, exposed heel, dark sole. |

Review against the written features at native size, then inspect an enlarged
contact sheet and a whole walk cycle. Check handedness, left and right foot
placement, visible parts in each direction, transparent background, palette,
and attachment to the body. Record the creator, source, rights, reference hash,
target fingerprint, and any feature the reviewer could not confirm. Use the
existing dossier workflow for actual approval. Pilot two families before freezing
the sample and frame list. Keep all ten families out of training and leave paired
evaluation scores sealed until the Qwen and fitter checkpoints are selected.

Generate the two-family authoring kit from the local expanded development data:

```sh
PYTHONPATH=src python -m equipment_fitter.footwear_authoring \
  --manifest data/lpc-footwear-expanded/development.json \
  --output data/independent-footwear-authoring
```

The kit contains four clean body sheets, eight blank reference canvases, eight
blank fitted-layer sheets, and pending review records. It retains the original
body credits. After artwork and review, compute each reference PNG's SHA-256
and use `equipment_fitter.data.target_fingerprint` with the draft directory,
sample, and frame size to bind the review to the finished target. Run dataset
validation before freezing the manifest. The draft's `test` split keeps this
artwork out of development training.

### Single-icon pilot

The local kit at `data/icon-footwear-authoring/` uses one CC0 inventory icon
per design across all four walk directions. The designs are the green boot
by 7Soul1 and dark boots by ETTiNGRiNDER from the
[CC0 Footgear Icons collection](https://opengameart.org/content/cc0-footgear-icons).
The kit retains source filenames and checksums in its pending review records.

The eight sheets in `fitted-drafts/` are based on hand-placed landmarks and a
raster pass constrained to the clean body silhouette. Use them as drawing
guides. For evaluation, refine the equipment contours and icon-specific details
on all four views, then review the finished layers against the icons and record
the target fingerprints. The single-icon task leaves some views underspecified.
Record the accepted interpretation of unseen details before scoring and report
this pilot separately from any four-reference benchmark.

### Review the base and equipment as separate layers

The base PNG is copied byte-for-byte from the clean character guide. Each
equipment PNG has the same canvas and frame coordinates. It contains fitted
equipment over transparency. To review a pair, open the base PNG and import
the equipment PNG as a layer above it at offset (0, 0), without resizing.
Toggle the base off to inspect the equipment alone. The three-row preview
shows the base, the equipment layer, and their alpha composite, in that order.

The local `data/new-footwear-review/` draft covers 96 walk frames across a
wide armored boot, an open sandal, and a tall cuff-and-buckle boot. The
armored-toe drafts extend outside the body's alpha in all four views.
Review the isolated equipment and its placement on the base before approving
or freezing the targets. Keep the downloaded references, fitted layers, and
any composite previews separate. No model predictions have been scored on
these designs.
