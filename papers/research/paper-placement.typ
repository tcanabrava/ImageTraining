#set page(paper: "a4", margin: 2.5cm)
#set text(size: 11pt, lang: "en")
#set heading(numbering: "1.1")

= Results: Placement conditioning depends on reference and inference seed

We examined whether body-derived spatial conditioning improves footwear fitting
with Qwen-Image-2.1 and a rank-8 LoRA. The intervention centers a 40 by 40
crop on the lower body using the input body's alpha mask, enlarges it to
256 by 256, and presents it alongside the equipment reference. An explicit
prompt requests a transparent equipment layer aligned to the feet in the
crop. After generation, the layer is reduced to crop size and pasted at the
original coordinates. The adapter, inference seed (42), and 12-step denoising
budget were held fixed. We scored binary mask intersection over union (IoU),
exact-position boundary F1, and target-foreground composite mean absolute
error (MAE) at the native 64 by 64 output resolution.

== Diagnosing the placement failure

With a standalone green-boot icon, the original LoRA produced foreground
above the feet in all seven south-facing frames, yielding zero target-mask
overlap. Clipping its output to the body-derived feet region left IoU at
zero and produced three empty masks. Crop-only conditioning with the original
prompt also yielded zero overlap. The placement prompt with the full body
recalled 99.2% of the target foreground but achieved only 0.1787 IoU because
of excess foreground. The combined crop and prompt raised IoU to 0.7152 and
boundary F1 to 0.6789, and reduced foreground MAE from 0.2356 to 0.1395.
These comparisons diagnose a selected failure case. The full-body placement
prompt omitted the sentence describing the input as a crop.

== Performance across the two reference settings

We applied the combined intervention to 49 additional frames covering
the other design-view combinations in the single-icon pilot. We also
evaluated it on 55 LPC development frames with existing fitted targets
and frame-derived references. The 49-frame extension excludes the seven
frames used to diagnose the original failure.

#table(
  columns: (1.3fr, 1fr, auto, auto, auto),
  inset: 5pt,
  table.header([Reference setting], [Inference], [Alpha IoU], [Boundary F1], [Foreground MAE]),
  [Single icon, 49 frames], [Original LoRA], [0.3620], [0.4747], [0.1500],
  [Single icon, 49 frames], [Crop + prompt], [0.7468], [0.6273], [0.1291],
  [Frame-derived, 55 frames], [Original LoRA], [0.6794], [0.6512], [0.1565],
  [Frame-derived, 55 frames], [Crop + prompt], [0.6544], [0.6196], [0.1683],
)

The intervention improved IoU in all eight design-view combinations of the
single-icon pilot when all 56 frames were considered. On the frame-derived
set, recall fell from 0.8924 to 0.8153, while whole-frame premultiplied MAE
decreased slightly, from 0.00516 to 0.00463. The reduction in whole-frame
error therefore coincided with poorer reconstruction of the target
foreground. A post-run geometry audit found that all 4,174 binary foreground
pixels lay inside the selected crops, ruling out direct truncation of the
target mask by the crop boundary. The reduction in recall arose despite the
target fitting within the output window. The audit does not isolate whether
conditioning scale, loss of pose context, or prompt wording caused the
regression. The largest per-view IoU loss was on west-facing plate boots
(0.720 to 0.609, rounded).

The pilot and development benchmarks differ in reference source, designs,
and target authoring. The two single-icon designs have fitted targets awaiting
independent review, while the development set uses frame-derived LPC
references from two other design families. These experiments show that the
intervention can recover from severe placement errors and can also harm
fitting under a different input setting. A paired test that varies reference
source for the same reviewed targets is needed to attribute that difference
to the reference setting. The reserved LPC test was not used.

== Matching the body and target across reference sources

We repeated south-facing inference for the same 14 body frames and targets
from the two icon designs. For each design we replaced the standalone icon
with a centered equipment crop from the excluded walk frame. The adapter,
seed, and denoising budget remained fixed. This comparison varies the
reference supplied to the model while keeping poses and evaluation targets
constant.

#table(
  columns: (1.2fr, 1fr, auto, auto),
  inset: 5pt,
  table.header([Design], [Reference], [Original IoU], [Crop + prompt IoU]),
  [Green boot], [Standalone icon], [0.0000], [0.7152],
  [Green boot], [Excluded walk frame], [0.8765], [0.7638],
  [Dark boots], [Standalone icon], [0.6208], [0.7825],
  [Dark boots], [Excluded walk frame], [0.8676], [0.6864],
)

The intervention increased IoU for both standalone icons and decreased IoU
for both frame-derived references. On the dark boot icon, foreground error
nevertheless increased from 0.0926 to 0.1005. The excluded-frame references
share the target artwork's rendering conventions and authoring process, so
this comparison tests a bundled change in reference appearance and origin.
Both families remain provisional.

An extension to the 42 north, west, and east frames retained the pattern.
On the same targets, icon-conditioned IoU increased from 0.3274 to 0.7400
with the intervention, while frame-derived IoU fell from 0.7556 to 0.6558.
Pooling all 56 frames yielded 0.2667 to 0.7424 with icons and 0.7861 to
0.6730 with frame-derived references.

Changing the reference also improved the canonical fitter. Across all
56 frames, switching from an icon to an excluded-frame reference increased
IoU from 0.5829 to 0.8573 for the unconstrained checkpoint and from 0.6033
to 0.8845 for the feet-conditioned checkpoint. The latter's foreground MAE
decreased from 0.0996 to 0.0687. Better fitting from a frame-derived reference
therefore occurs in both models on these targets. The two-family sample and
the targets' shared drawing conventions limit the scope of this result.

On west-facing LPC plate boots, crop-only IoU was 0.5541 and prompt-only IoU
was 0.1471, compared with 0.7201 for the original LoRA and 0.6085 for the
combined intervention. Prompt-only recall was 0.8508, indicating that the
model drew substantial extra foreground. These results argue against applying
the placement prompt unconditionally.

Across the two frame-derived, south-facing runs, median recorded denoising
time per frame was 105 and 126 seconds for full-body inference and 156 and
157 seconds with the crop and prompt. The logs exclude model loading, image
conditioning, and output writing. Each run used 64 Aion CPU cores, and node
variation was uncontrolled, so these timings characterize the observed cost
without isolating the effect of cropping.

== Matching icon scale

We tested whether apparent item size accounted for part of the gap between
reference sources. Each south-facing icon was resized by nearest neighbor to
match the longest visible dimension of its excluded walk-frame reference.
We retained the icon's aspect ratio and kept the full-body input, original
prompt, adapter, seed, and denoising budget fixed.

Reducing the green icon from 32 by 26 to 21 by 17 pixels raised mask IoU
from zero to 0.5191 and reduced foreground MAE from 0.2356 to 0.1594.
The dark icon was resized from 20 by 17 to 21 by 18 pixels, with IoU moving
from 0.6208 to 0.6253 and foreground MAE from 0.0926 to 0.0904. The intervention
recovered substantial overlap for the oversized green icon. Its IoU remained
below the 0.7152 from the crop and placement prompt. This diagnostic covers
14 south-facing frames from two provisional designs. Resampling changes the
pixel representation, and scale matching leaves viewpoint, proportions,
and drawing style distinct.

== Sensitivity to inference seed

We repeated the matched comparison on all 14 south-facing frames with
inference seed 43. With the green icon, full-body IoU rose from zero at
seed 42 to 0.7433 at seed 43. At seed 43, cropping increased IoU further
to 0.8060 while foreground MAE increased from 0.1198 to 0.1626. With the
dark icon, cropping reduced IoU from 0.8000 to 0.6511. With excluded-frame
references, cropping reduced IoU for both designs at seed 43, from
0.8788 to 0.6826 and from 0.8611 to 0.5817. The crop can recover misplaced
standalone-icon outputs, but the result varies by design, seed, and metric.

Seed 44 reproduced the seed-43 direction of effects on the same poses.
Cropping increased green-icon IoU from 0.7186 to 0.7740 and decreased dark-icon
IoU from 0.8406 to 0.6210. For the excluded-frame references, full-body
inference led on both designs. Across three seeds and two south-facing
designs, cropping improved IoU in four of six icon comparisons and zero
of six excluded-frame comparisons. This is inference-seed sensitivity on
fixed targets and a single trained adapter.

On a local CPU with four PyTorch threads, median time per seven-frame walk
was 2.76 ms for geometric placement and 95.57 ms for the feet-conditioned
canonical fitter across 40 timed walks per method. These times cover prepared
inputs through prediction, compositing, and in-memory PNG encoding.
Canonical model loading took 22.78 ms separately. The Aion Qwen measurements
above cover only denoising on different hardware and do not provide a
controlled speed ratio.

#text(size: 9pt)[
  Experiment records: Aion jobs 16663724, 16665151, 16667348–16667349,
  16668601–16668602, 16670427, 16670503, 16675065–16675066, 16676138, 16676681, and 16678232. Detailed scores and the
  crop-coverage audit are archived in the repository under `docs/benchmarks/`.
]
