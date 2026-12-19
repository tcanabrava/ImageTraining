#set document(title: "Equipment fitting: audit findings and data plan")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm), numbering: "1")
#set text(size: 10.5pt, lang: "en")
#set par(justify: true)
#set heading(numbering: "1.1")
#show table.cell.where(y: 0): strong
#let tbl(..args) = table(stroke: 0.5pt + luma(160), inset: 6pt, ..args)

#align(center)[
  #text(size: 17pt, weight: "bold")[Equipment fitting: audit findings and data plan]

  #text(fill: luma(90))[Initial audit at `b474d0f` on 2026-11-11. Updated 2026-12-19 with boot projection tests.]
]

= Summary

*Latest result.* Supplying the exact neutral mesh raised boot pair
IoU from 84.66% to 88.08% on 960 synthetic replays. With ordinary
inputs, refining boot dimensions and searching both ankle poses
together raised IoU from 83.79% to 85.38% on a new lunge. See
@boot-projection for the controlled comparisons.

*Initial audit.* The following findings describe the original footwear study.

- The numbers reported in `docs/RESULTS.md` and `docs/PLAN.md` are reproduced by the
  versioned benchmark files, and the training code has no defect that invalidates training.
- The multi-seed comparisons are weaker than presented, because the three seeds share
  almost the same batch order.
- The plan's own research gates were skipped, and the only reserved test set was spent on
  the engineering baseline.
- The papers support the reference-attention direction already taken. They do not support
  moving to a diffusion pipeline for 64 by 64 sprites at this stage.
- Limited data is a plausible constraint: six training design families, one body, one
  animation. @plan describes how to test the effect of expanding coverage.

= Scope of the initial audit

#tbl(
  columns: (auto, 1fr),
  [Material], [Coverage],
  [`docs/` (plan, results, protocols)], [Read in full.],
  [`src/equipment_fitter/`, `configs/`], [Read in full.],
  [`tests/`], [Run (41 pass); not read line by line.],
  [`hpc/`], [Batch scripts skimmed; environment setup not reviewed.],
  [Benchmark JSON in `docs/benchmarks/`], [Headline metrics recomputed.],
  [Local data in `data/lpc-footwear-expanded/`], [Checked for duplicate frames and foot-region coverage.],
  [Sprite Sheet Diffusion; Surrey poster], [Read in full (text only, figures not viewed).],
  [Other eight papers], [Method, training, ablation and limitation passages only.],
)

The initial audit at `b474d0f` was read-only. The follow-up verification section
records the checks performed after the fixes.

= What the initial audit verified

- *Headline metrics.* The 22.1% and 39.0% foreground-error improvements, the canonical
  IoU of about 0.76, the stress-test table and the canonical ablation means all match
  the benchmark JSON.
- *Tests.* 41 pass locally, matching the documented count.
- *Foot-region audit.* Recomputed with the current code: 22,764 of 22,764 development
  target pixels fall inside the region. The same holds for the 4,245 reserved-test pixels.
- *Colour independence.* In both transfer models, alpha and attention weights cannot see
  reference RGB, as documented.
- *Leakage guards.* Test-split rejection, hash-frozen checkpoints and dataset fingerprints
  behave as described.

= Inconsistencies

== Affecting the science

#tbl(
  columns: (auto, 1fr, 1fr),
  [No.], [Finding], [Consequence],
  [1],
  [`training.py` seeds each batch with `seed + step`. Seed 43 at step _s_ draws exactly
   the batch seed 42 draws at step _s_ + 1 (confirmed by experiment).],
  [Weight initialisation differs, but nearly the entire batch sequence is shared.
   The reported seed spread gives little evidence about sensitivity to batch order.],

  [2],
  [The plan requires three gates before milestone 6: RGBA reconstruction benchmark,
   pretrained-component check, independent-reference supervision. None is done.],
  [Milestone 6 comparisons ran anyway, and the slippers and tabi test set was consumed
   on the engineering baseline.],

  [3],
  [`configs/train-overfit.json` (1,000 steps) was never run.],
  [Step 5 asks for a tiny-set overfitting demonstration before interpreting held-out
   results. Only the 200-step glove smoke run (train IoU 0.987) stands in for it.],

  [4],
  [In the north view, frame 4 equals the reference frame for several designs.],
  [1 of 56 validation targets, 1 of 56 test targets and 4 of 168 training targets are
   pixel-identical to their reference. Four more training targets duplicate each other.],

  [5],
  [For canonical models the copy-reference baseline scores the original aligned frame,
   while the model receives the centred one.],
  [The baseline is identical to the aligned run's (IoU 0.390) and is not a like-for-like
   comparison under the canonical contract.],

  [6],
  [`canonical-roi-audit.json`, `expanded-data-audit.json` and the per-view and per-family
   tables have no generating code in the repository.],
  [These results cannot be regenerated from versioned code.],
)

== Smaller drift

- `reference_stress.py` checks checkpoint hash and dataset fingerprint, but not
  architecture, seed or step as `heldout.py` does.
- "Canonical" has two meanings: the plan's first-model section pairs a canonical reference
  with a reference base frame, while the `canonical_transfer` contract has no reference body.
- `README.md`, `TRAINING.md` and the `infer` help text still describe aligned references only.
- `TRAINING.md` omits architecture and attachment from the list of fields checked on resume.
- The temporal ablation and serving-cost criterion of step 6 are not listed as outstanding.

= Is the training code correct?

Yes, mechanically. The loss ignores RGB under zero alpha and balances foreground against
background. Reference frames are excluded as targets, and inference never reads target
equipment. Checkpoint, resume and export behave as documented. The one real flaw is
finding 1, which weakens the statistics but not the training itself.

= Follow-up verification at `00fcd3c`

- *Automated tests.* All 44 tests passed locally. Coverage includes checkpoint
  resume equivalence, reserved-split rejection in development commands,
  reference-identical target exclusion, and external-reference export and review
  validation.
- *End-to-end CPU smoke test.* A one-update canonical pilot ran on the expanded
  footwear development manifest and generated previews for all 32 samples.
  Training and the appearance diagnostic scored 164 training targets and 55
  validation targets and agreed on copy-reference alpha IoU. The copy baseline
  now uses the same centered reference as the model.
- *Dataset audit.* Validation identified four training targets, one validation
  target, and one reserved-test target with visible RGBA identical to their
  reference at the same position. The scoring policy excludes those six targets
  and preserves every frame in animation previews. The reserved split was
  inspected for duplicate counts only.
- *Reproducibility.* New runs seed one batch generator per run and persist its
  state in checkpoints. The published GPU benchmarks remain historical results
  from the original sampler and target selection.
- *External references.* Regression tests verify byte-for-byte export of the
  reviewed image, rejection when the target assets change, and frozen-evaluation
  preflight for canonical checkpoints. These tests use synthetic fixtures.
- *Aion CPU verification.* Slurm job `16617598` completed successfully on
  `aion-0117`. All 44 tests passed in 9.42 seconds with Python 3.11.5,
  PyTorch 2.3.0, and the cluster's pytest 7.4.3. The canonical pilot reproduced
  the local target counts, generated 32 previews, and confirmed agreement on
  copy-reference IoU between training and the appearance diagnostic.

Both smoke runs used CPU and exercised the pipeline and scoring contract.
Model quality, GPU execution, and performance on real separately authored
references remain unverified for this commit.

= Qwen-Image-2.1 RGBA codec gate

The frozen Qwen-Image-2.1 codec round-tripped 16 development validation targets
from plate boots and ghillies in all four views. Each condition used the same
targets, with nearest-neighbor enlargement and alpha-aware box reduction to
64 by 64 pixels. Training and reserved-test scoring were outside this experiment.

#tbl(
  columns: (auto, auto, auto, auto, auto),
  [Working size], [Alpha IoU], [Boundary F1], [Foreground composite MAE], [Pooled gate],
  [64 by 64], [0.9538], [0.9298], [0.0830], [Fail],
  [128 by 128], [0.9840], [0.9682], [0.0339], [Pass],
  [256 by 256], [1.0000], [1.0000], [0.0097], [Pass],
)

The pooled criteria were at least 0.95 alpha IoU and 0.90 boundary F1, with
foreground composite MAE at most 12/255. At 128 by 128, two ghillies views
missed individual thresholds. At 256 by 256, all eight samples recovered the
exact binary alpha mask. Small color differences remained. The FP32 CPU run
took 158 seconds for reconstruction, scoring, and previews.

Use 256 by 256 for the first adapter experiment. Codec reconstruction provides
a fidelity check before training. Fitting to new poses and independent
references still requires separate evaluation. The reproducible command and
per-sample metrics are recorded in `docs/RESULTS.md` and
`docs/benchmarks/qwen21-rgba-roundtrip.json`.

= Qwen-Image-2.1 LoRA training and evaluation

Aion job `16641132` completed one rank-8 FP32 LoRA epoch on 64 CPUs in
2 hours 47 minutes. All 164 updates had finite loss. The final adapter was
saved as `step-164.safetensors`.

Evaluation array `16644870` and summary job `16644871` scored all 55 eligible
development validation targets across eight design-view samples from two
footwear families. Frozen Qwen and Qwen with the LoRA used the same exported
inputs, prompts, seed (42), and 12 denoising steps. Outputs were reduced from
256 by 256 to 64 by 64 pixels for scoring. The existing canonical fitter
checkpoint (seed 42, no attachment region) was scored on the same targets.

#tbl(
  columns: (auto, auto, auto, auto),
  [Model], [Alpha IoU], [Boundary F1], [Foreground composite MAE],
  [Frozen Qwen], [0.0089], [0.0257], [0.2880],
  [Qwen + LoRA], [0.6794], [0.6512], [0.1565],
  [Canonical fitter], [0.7537], [0.6760], [0.1244],
)

The adapter reduced foreground error by 45.6% relative to frozen Qwen.
The canonical fitter led on all three metrics, with about 20.5% lower
foreground error than Qwen with the LoRA. This comparison used frame-derived
references, one inference seed, one denoising budget, and one LoRA checkpoint.
It leaves open whether the pretrained model handles independently drawn items
better. Keep the canonical fitter as the baseline for that comparison.

The full Qwen scores are in `eval-16644870/comparison.json` in the Aion
scratch run directory `image-training-qwen-cpu.uRHXivQW`.

= Single-icon workflow check

Aion jobs `16651873` and `16651874` scored 56 walk frames across four views
of two footwear designs. Each design used the same downloaded CC0 icon in
every view. Fitted targets were drafted from clean body guides and hand-placed
landmarks. The target artwork awaits independent review, so these are
provisional workflow scores.

#tbl(
  columns: (auto, auto, auto, auto),
  [Model], [Alpha IoU], [Boundary F1], [Foreground composite MAE],
  [Frozen Qwen], [0.0170], [0.0416], [0.2119],
  [Qwen + LoRA], [0.2667], [0.3984], [0.1607],
  [Canonical fitter], [0.5829], [0.5513], [0.1345],
)

The canonical fitter led on the pooled scores. The LoRA had higher alpha IoU
on the green boot's east and west profiles, but scored zero IoU on its south
view. In all seven scored south frames, the LoRA produced hundreds of visible
pixels above the feet with no overlap with the target mask. That failure is
about placement and is worth checking before another training epoch. The
per-view scores are in `docs/benchmarks/qwen21-single-icon-workflow.json`.

== Body-derived feet region

The existing feet region covered every binary target pixel on the 56 provisional
frames. Clipping the canonical fitter's output to that region raised alpha IoU
from 0.5829 to 0.6378 and boundary F1 from 0.5513 to 0.6057 without changing
foreground composite MAE. The separately trained feet-conditioned checkpoint
had lower foreground error (0.0996 versus 0.1345) and alpha IoU of 0.6033.

Clipping Qwen + LoRA raised alpha IoU from 0.2667 to 0.4623, but produced five
empty frames and left foreground error at 0.1607. A mask removes misplaced
pixels and cannot recover boots that the model never drew at the feet. This
supports testing an explicit placement cue before another LoRA epoch.
Per-view scores and empty-frame counts are in
`docs/benchmarks/qwen21-single-icon-placement.json`.

== Foot-centered Qwen diagnostic

Aion job `16663724` tested a body-derived lower-body crop and an explicit
placement prompt on the seven green-boot south frames that originally had
zero mask overlap. It reused the step-164 adapter, seed 42, and 12 denoising
steps. The generated crop was pasted back at its original coordinates.
Mask IoU rose from 0 to 0.7152 and boundary F1 from 0 to 0.6789.
Foreground error decreased from 0.2356 to 0.1395, with no empty frames.
Post-generation clipping alone gave zero IoU and three empty frames.

The crop and prompt changed together on a known failure slice with unreviewed
targets. This result measures recovery on that slice. It leaves open how much
each change contributed and how well it transfers to other views and designs.
See `docs/benchmarks/qwen21-7soul-south-foot-crop.json`.

Aion array `16665151` compared both changes separately on the same seven
frames. Crop only with the original prompt had zero alpha IoU and foreground
error of 0.2356. The explicit placement prompt on the full body reached
0.1787 IoU, 0.2745 boundary F1, and 0.1590 foreground error. It recalled 99.2%
of target mask pixels while also drawing substantial extra foreground.
The crop and placement prompt together gave the tightest masks on this
slice. The full-body placement prompt omits the sentence describing the
input as a crop. See `docs/benchmarks/qwen21-7soul-south-foot-controls.json`.

Aion jobs `16667348` and `16667349` extended the combined crop and prompt to
the other 49 frames. Alpha IoU increased from 0.3620 to 0.7468, boundary F1
from 0.4747 to 0.6273, and foreground error decreased from 0.1500 to 0.1291.
The crop produced no empty frames. Across all 56 frames, its alpha IoU was
0.7424, boundary F1 was 0.6344, and foreground error was 0.1304. It improved
IoU in all eight design-view combinations relative to the original LoRA.
The clipped canonical fitter reached 0.6378 IoU and the feet-conditioned
canonical fitter retained the lowest foreground error at 0.0996.

The extension covers new frames and views within the same two icon families.
The fitted artwork still awaits independent review. The complete results are
in `docs/benchmarks/qwen21-single-icon-foot-extension.json`.

On the 55 established LPC development targets, the same crop and prompt
reduced IoU from 0.6794 to 0.6544 and increased foreground error from 0.1565
to 0.1683. All 4,174 target foreground pixels were inside the crop. On a
matched 14-frame south-view diagnostic, the intervention raised IoU for both
standalone icons and lowered it for both excluded-frame references. Body
poses and fitted targets were identical within that comparison. These two
provisional families support reporting the placement intervention separately
by reference type. See `papers/research/paper-placement.typ` and the detailed
`qwen21-development-foot-crop.json` and
`qwen21-matched-reference-placement.json` reports under `docs/benchmarks/`.

The 42-frame extension across north, west, and east retained the reversal
with poses and targets fixed. With standalone icons, the Qwen crop and
prompt raised IoU from 0.3274 to 0.7400. With excluded-frame references,
it lowered IoU from 0.7556 to 0.6558. The original south-view diagnostic
is reported separately in the archived results.

The canonical fitter also benefited from receiving an excluded-frame
reference on the same 56 frames. Its IoU rose from 0.5829 to 0.8573 without
a feet region, and from 0.6033 to 0.8845 with the feet-conditioned checkpoint.
With that checkpoint, foreground error fell from 0.0996 to 0.0687.
These results show that reference choice affects both architectures on
these provisional families. See the four-view Qwen and canonical
matched-reference JSON reports in `docs/benchmarks/`.

== Standalone icon scale

Aion job `16676138` resized each southern-view icon to match the longest
visible dimension of its excluded-frame reference, retaining aspect ratio.
The LoRA, full-body input, original prompt, seed, and denoising budget were
held fixed. Shrinking the green icon from 32 by 26 to 21 by 17 pixels raised
IoU from zero to 0.5191 and reduced foreground error from 0.2356 to 0.1594.
The dark icon changed from 20 by 17 to 21 by 18 pixels, and IoU changed from
0.6208 to 0.6253. Scale contributed to the green boot failure on this slice.
The crop and placement prompt still gave higher IoU (0.7152). Viewpoint,
silhouette proportions, and drawing style remain distinct across reference
types. See `docs/benchmarks/qwen21-single-icon-scale.json`.

== Sensitivity to inference seed

Aion job `16676681` repeated the matched south-view comparison with inference
seed 43. Full-body inference with the standalone green icon achieved 0.7433
IoU, compared with zero at seed 42. Cropping at seed 43 raised it to 0.8060,
but increased foreground error from 0.1198 to 0.1626. With the standalone
dark boot icon, cropping decreased IoU from 0.8000 to 0.6511. With the
excluded walk-frame references, cropping reduced IoU on both designs
(0.8788 to 0.6826 for green and 0.8611 to 0.5817 for dark).

The frame-derived result held across both tested seeds on this slice.
The icon crop rescued some failures, while its benefit depended on the
design, inference seed, and metric. See
`docs/benchmarks/qwen21-matched-reference-seed43.json`.

Aion job `16678232` completed the seed-44 replicate. Cropping increased
green-icon IoU from 0.7186 to 0.7740 and decreased dark-icon IoU from
0.8406 to 0.6210. With excluded-frame references, it reduced IoU for both
designs (0.8929 to 0.7065 and 0.8713 to 0.5561). Across seeds 42–44 and
the two south-facing designs, cropping improved IoU in four of six
standalone-icon comparisons and zero of six excluded-frame comparisons.
The same 14 target frames were reused. See
`docs/benchmarks/qwen21-matched-reference-seed44.json`.

A local CPU timing check on the 56 icon poses measured a median of 2.76 ms
per seven-frame walk for geometric placement and 95.57 ms for the
feet-conditioned canonical fitter. Timings include compositing and in-memory
PNG encoding. The canonical checkpoint loaded in 22.78 ms. These timings
use a different host and scope from the Aion Qwen denoising logs.
See `docs/benchmarks/single-icon-local-runtime.json`.

== Non-footwear transfer

Two frozen fitters trained on five poses of a single metal glove were tested
on cuffs and lace wristwear. The test used the same body and south-facing
walk, with a frame-derived reference for each design. On six cuff frames
and seven lace frames, copying the reference scored mask IoU of 0.5321
and 0.4333 respectively. The aligned fitter scored 0.3680 and 0.3860.
The centered fitter scored 0.2391 and 0.2990. The centered fitter reduced
lace foreground error from 0.4252 to 0.3031 relative to the copy baseline.
The preview showed that the generated layers covered more of the hands than
the narrow target bands. See `docs/benchmarks/lpc-wrist-unseen-probe.json`.

The helmet probe trained on the LPC barbuta and flattop and held out the
greathelm. All three designs came from the same artist and asset pack.
The evaluation used one body and four walk directions, with a separate
frame-derived reference for each direction. Integer translation by the
displacement of the visible head reproduced the target helmet on all
16 scored frames after excluding reference-identical poses. This result
applies to a rigid item with aligned, view-specific references.
The canonical fitter trained for 400 steps and reached mask IoU of
0.8974. Copying the reference reached 0.9116, and head translation
reached 1.0000. Foreground composite MAE was 0.1480, 0.1217, and 0.0000,
respectively. See `docs/benchmarks/lpc-helmet-probe.json`.

We repeated the evaluation using one aligned greathelm reference for
all directions, once for each source direction. Across the other three
directions, canonical mask IoU ranged from 0.8851 to 0.9198. Relative
to matched references on the same target frames, it improved for north
and south references and declined for east and west. Head translation
scored highest for three source directions and the canonical fitter
scored highest for south. The four comparisons reuse the same design
and walk cycle. See `docs/benchmarks/lpc-helmet-single-direction.json`.

A three-fold follow-up held out each helmet in turn. We used the
canonical fitter's first equipment prediction for each missing
direction and translated it with the head across the walk. Mean
mask IoU was 0.7866 with reuse and 0.7842 with frame-by-frame
prediction. Foreground composite MAE was 0.1688 and 0.1682,
respectively. Translating the supplied sprite directly led on both
aggregate metrics (0.7960 IoU and 0.1595 MAE). When given the
correct authored view, translation matched all 48 scored RGBA
targets exactly. The folds share one LPC artist, body, and walk.
See `docs/benchmarks/lpc-helmet-reuse.json`.

For east-to-west and west-to-east transfer, horizontally flipping the
equipment reference and its reference body before head translation
increased mean IoU from 0.8278 to 0.9114 and reduced foreground
composite MAE from 0.1311 to 0.0753. Mirroring improved IoU in
all six helmet and direction comparisons and exactly reproduced
the 12 scored greathelm RGBA tiles. The result covers opposite
side views on the same three LPC helmets and walk cycle.
See `docs/benchmarks/lpc-helmet-mirror.json`.

Calibrating a mirrored sprite's position from the two training helmets
raised mean IoU from 0.9114 to 0.9265 and increased foreground error
from 0.0753 to 0.0780. Using the target frames to select offsets matched
all 36 scored RGBA tiles exactly. Both side views of the barbuta and
flattop needed a one-pixel shift left, and the greathelm needed no
shift. This target-informed diagnostic isolates placement error in
these sprites. See `docs/benchmarks/lpc-helmet-mirror-offset.json`.

We also tested a procedural helmet rendered on the same MakeHuman body
under two skeletons and three orthographic views. For 18 non-neutral
pose and view combinations, shifting the neutral helmet by the body
silhouette's head displacement increased mean IoU from 0.6626 to 0.7866.
Alignment using the target helmet mask reached 0.8514 overall and
0.7167 on the look-down pose. The latter pose rotates the helmet in
3D and changes its projection. This is a synthetic pilot on one body
and equipment design. See `docs/benchmarks/mpfb-head-translation.json`.

A MakeClothes pilot rendered an unmodified base and one equipment layer
per garment for boots, pants, a jacket, and a hat. We trained an aligned
U-Net on 28 synthetic poses and evaluated 10 held-out poses in two
matched camera views. The four garment designs and body were shared.
Across the 80 garment layers, mean mask overlap was 0.5870 for copying
the neutral reference, 0.7024 for copying from the closest training-body
silhouette, and 0.7680 for the fitter. The closest-pose baseline led for
pants. Several rendered targets show garment clipping. See
`docs/benchmarks/mpfb-clothes-heldout-poses.json`.

We moved boot, pants, and jacket clearance after skinning and repeated
training with the same schedule. Evaluated on the same revised renders,
mean mask IoU increased from 0.7665 with the original weights to 0.8006
after retraining, and foreground error rose from 0.0681 to 0.0715.
The revised targets retain some clipping.
See `docs/benchmarks/mpfb-clothes-clearance.json`.

The expanded experiment varied garment cut, color, body shape, and
pose coverage. Training on eight designs and two bodies raised mask
IoU on the held-out body and held-out designs from 0.7057 to 0.7793
on the same evaluation renders. Conditioning on 16 exact projected
body joints changed IoU to 0.7593 on that group, while improving
boundary F1 from 0.5867 to 0.6165 for the known body and designs.
See `docs/benchmarks/mpfb-clothes-expanded.json` and
`docs/benchmarks/mpfb-clothes-joints.json`.


An explicit alpha edge loss improved boundary F1 from 0.5867 to
0.6475 on the known body and designs. For the held-out body and
designs, mean mask IoU declined from 0.7793 to 0.7619 and boundary
F1 declined from 0.4973 to 0.4613. The expanded image-only fitter
retained the highest overlap on the unseen garment groups.
See `docs/benchmarks/mpfb-clothes-boundaries.json`.

A rigid equipment pilot held out a helmet, shield, and sword design
and tested each on 12 pose-and-view combinations of the same synthetic
body. Translating the neutral sprite by the exact projected attachment
point reached mask IoU of 0.6534, 0.4963, and 0.1603, respectively.
The learned fitter reached 0.5875, 0.3518, and 0.1143. The sword
poses vary wrist rotation and projected blade length.
See `docs/benchmarks/mpfb-props-pilot.json`.

Using the rig-projected grip, guard, and tip, we rotated the neutral
sword sprite in the image plane and optionally scaled it along the
blade axis. On the held-out sword, mean mask IoU rose from 0.1603
with translation to 0.7081 with rotation and 0.7527 with length
scaling. Mean visible blade direction error fell from 23.2 to 0.62
degrees. The projections came from Blender and the experiment used
one synthetic rig. See `docs/benchmarks/mpfb-sword-warp.json`.

The 2D grip estimation probe reused the 12 held-out crystal sword
frames. With a supplied blade angle and its neutral length, mean
per-frame IoU was 0.7079 with a rig-projected grip standing in for a
manual mark. A silhouette rule reached 0.3954 with 2.98 pixels mean
grip error. A small silhouette regressor reached 0.2506 with 4.26
pixels mean grip error. Estimating the entire placement from the
silhouette reached 0.1335. See `docs/benchmarks/mpfb-sword-grip.json`.

A six-frame sword swing on a second body and camera reached mean
IoU of 0.5705 with exact rig guides. Marking the grip on the clean
base and the blade on the rendered motion yielded 0.3089. Retaining
the marked blade with an exact grip yielded 0.5195. The manual
grip was 2.78 pixels off on average, with two zero-overlap frames
when both guides were manually marked. The body, motion, and camera
changed together. See `docs/benchmarks/mpfb-sword-swing.json`.

Matching the projected blade width and thickness increased mean frame
IoU on the swing from 0.5705 to 0.7075. A body-depth mask increased it
to 0.7309. Using the original manual grip with exact blade geometry,
the width and thickness correction increased IoU from 0.3032 to
0.3573. On the 12 earlier crystal sword frames, the same correction
without depth masking increased IoU from 0.7586 to 0.8288.
See `docs/benchmarks/mpfb-sword-visibility.json`.

Cubic interpolation of four manually marked grips reached 0.3168
mean IoU and 1.92 pixels of grip error on 15 newly rendered
in-between frames, with exact blade guides. Four exact grip marks
raised mean IoU to 0.3759 and six exact grip marks raised it to
0.6150. Supplying the exact grip for every frame reached 0.7364.
See `docs/benchmarks/mpfb-sword-keyframes.json`.

An equal-count follow-up scored the same 13 unmarked frames for all
layouts. Adding two exact grip marks near the hand crossing reached
mean IoU of 0.6378, compared with 0.4436 when the marks were added
elsewhere. With simulated mark offsets up to one pixel, the two
layouts reached 0.5827 and 0.3987. This is a placement comparison
on the same synthetic swing with exact blade guides.
See `docs/benchmarks/mpfb-sword-anchor-density.json`.

On two additional motions with a different body and camera from the
original swing, adding two marks in the middle phase reached mask
IoU of 0.5226 on the backhand and 0.6139 on the overhead swing.
Adding two outer-phase marks reached 0.3771 and 0.3405. With
simulated errors up to one pixel, the respective scores were 0.4898
and 0.5824 for middle marks and 0.3493 and 0.3083 for outer marks.
The tested keyframe locations were fixed from the original protocol
before rendering either motion.
See `docs/benchmarks/mpfb-sword-anchor-replication.json`.

A learned residual warp and visibility mask were trained on 72 sword
layers and evaluated on 63 frames of an unseen sword across three
swings. Compared with geometry alone, refinement reduced IoU from
0.7625 to 0.6332 with exact guides, from 0.5872 to 0.5341 with mild
perturbation, and from 0.4297 to 0.3965 with moderate perturbation.
The displacement-only diagnostic reproduced most of the loss.
Visibility alone changed IoU by less than 0.001 in all conditions.
See `docs/benchmarks/mpfb-sword-refiner.json`.

A whole-sword correction predicted a grip shift, screen-space angle,
and projected length adjustment. On the same held-out inputs, the
full correction reached mask IoU of 0.5416 with exact guides, 0.4858
with mild perturbation, and 0.4217 with moderate perturbation. The
geometry baselines were 0.7625, 0.5872, and 0.4297. The moderate
overhead motion improved from 0.4882 to 0.5282 with the full
correction, while the other motions declined. The full correction
moved exact grips by 0.86 pixels on average.
See `docs/benchmarks/mpfb-sword-transform.json`.

A grip heatmap trained on 192 clean body renders reduced overlap
relative to keyframe interpolation, from 0.3756 to 0.2574 with four
marks and from 0.5952 to 0.3316 with six marks. A post-hoc diagnostic
using the true grip error showed a gain from 0.1729 to 0.2960 on ten
cases starting three to nine pixels away. For the 39 cases starting
within one pixel, overlap fell from 0.6830 to 0.3554. The comparison
uses exact blade guides across three held-out motions.
See `docs/benchmarks/mpfb-grip-heatmap.json`.

A confidence gate fitted and tuned on two additional synthetic
body profiles reached 0.3816 mean IoU on the same 78 cases. Always
applying the heatmap reached 0.2945, and interpolation alone reached
0.4854. A conservative outline rule changed three cases and reached
0.4877. A target-informed choice between interpolation and the heatmap
reached 0.5463. The calibration offsets were sampled independently,
while test errors came from trajectory interpolation.
See `docs/benchmarks/mpfb-grip-gate.json`.

Calibrating the confidence gate on six newly rendered motions and
interpolated grip errors changed mean IoU from 0.3816 to 0.4877
on the same evaluation cases. Interpolation alone reached 0.4854.
The updated gate applied 19 corrections, of which 11 improved
overlap and seven reduced it. Overall overlap matched the simple
outline rule to four decimal places. See
`docs/benchmarks/mpfb-grip-trajectory-gate.json`.

On two fresh motions and body profiles, the frozen motion-calibrated
gate raised mean IoU from 0.4108 with interpolation alone to 0.4570.
It accepted 11 corrections, improving eight and worsening one.
The return cut accounted for most of the gain. Each of the 26
unique evaluation frames was scored with two keyframe layouts.
See `docs/benchmarks/mpfb-grip-gate-fresh.json`.

Using visually marked grips on the same two motions, mean IoU
was 0.2575 for interpolation, 0.3148 for the motion-calibrated
gate, and 0.3167 for the random-offset gate. Three of the twelve
manual keyframe marks were over five pixels away from the rig grip.
The motion-calibrated gate improved eight of eleven accepted cases
and tied interpolation in three. The clips had been used for the
simulated-mark experiment and the blade guides were rig-projected.
See `docs/benchmarks/mpfb-grip-gate-manual.json`.

On the same two motions, placing six visual grip marks directly on
384 × 384 frames reached mean IoU of 0.1913 for the diagonal swing and
0.4288 for the return cut. Scaling the original six low-resolution
marks to the same canvas reached 0.1905 and 0.4986. In a post-hoc check,
we used the exact Blender grip on the windup frame to estimate a
constant offset for the visual marks. This increased overlap on the
unmarked frames to 0.3694 and 0.5165. Exact grips on eight keyframes
reached 0.5622 and 0.5620, and exact grips on every frame reached
0.7451 and 0.8153. All conditions used the same projected blade
geometry and were scored on the same 13 frames per motion. The
correction simulates an accurately corrected first mark and remains
to be tested with an artist's correction. See
`scripts/measure_grip_editor_native_marks.py`.

On two newly rendered 384 × 384 motions, an assistant marked six grips
and selected a windup adjustment while viewing the fitted overlay on
the clean body. The target layers were hidden during editing. With
shared Blender blade guides, the ordinary marks scored 0.3598 and
0.4664. Adjusting just the windup scored 0.3529 and 0.4626. Applying
the windup shift to all marks scored 0.3132 and 0.4228. Tracking a
wrist point and two knuckle points from the windup contributed to four
of 15 high-cross frames and zero inside-sweep frames. Its mean IoU
was 0.3132 and 0.4310. With visually supplied blade tips and exact
grips on every frame, mean IoU was 0.2120 and 0.3431. Exact grips with
Blender blade guides scored 0.7856 and 0.8055. Each condition used the
same 15 unmarked frames per clip. The pilot used one assistant and
did not measure human editing time. See
`scripts/measure_grip_overlay_trial.py`.

A CPU-trained model predicted the grip offset, projected blade vector,
and blade width from a 96 × 96 clean-body crop centered on each
interpolated grip. It trained on 640 native renders from five synthetic
bodies, with checkpoint selection on 126 renders from two separate
bodies. On the 30 unmarked frames of the overlay pilot, mean IoU rose
from 0.1857 with visual marks to 0.3057 using the learned blade while
retaining the original grips, and to 0.3711 when predicting the grip
as well. An exploratory three-frame filter raised mean IoU to 0.4103.
It improved 22 of 30 frames relative to the visual marks, and mean
grip error fell from 6.27 to 2.01 pixels at 384 × 384. The model was
evaluated on the same crystal sword design used for projected training
labels. See `docs/benchmarks/mpfb-blade-basis.json`.

The headwear workflow was evaluated with one marked reference per body
and view. Helmet meshes and labels were attached to the evaluated MPFB
head after body shape changes. On 128 unoccluded layers from two held-out
bodies, four facing directions, and two helmet designs, static placement
reached 0.6685 mean mask IoU. Local silhouette tracking reached 0.6235.
A model trained on individual head crops reached 0.7768, and a model
trained on paired reference and target crops reached 0.7789. Pairing
reduced mean anchor error from 3.84 to 2.48 pixels relative to the
single-frame model. Exact rig translation reached 0.8036. On 48 matched
LPC frames, local silhouette tracking reached 1.0000 and the paired
model rounded to the static placement. The LPC frames share one body
and walk cycle. See `docs/benchmarks/mpfb-headwear-fit.json`.

On those 128 headwear layers, turning a single neutral reference by
the projected in-plane head rotation increased IoU from 0.8036 with
exact translation to 0.9043. Selecting among five fixed source
orientations increased IoU to 0.9177, and selecting among 49 reached
0.9576. A paired head-pose estimator using one starting head position
per facing reached 0.8914 with 49 item views. Averaging crop and flip
predictions from two independently seeded models increased IoU to
0.9076. The frozen ensemble reached 0.8969 on 128 new layers from
two reserved body profiles and poses. With five item views it reached
0.8834 on that reserved set. Exact position and in-plane rotation
with one view reached 0.9021 on the reserved set. Measurements used
unoccluded synthetic targets and the same two helmet designs. See
`docs/benchmarks/mpfb-headwear-projection.json`.

== Sword, axe, shield, and armor variants

Sixteen new mesh designs covered four swords, four axes, four shields,
and four sets of stylized medieval armor. Every design was evaluated
on two MakeHuman body profiles, two camera views, and six test poses.
Each body and view had three separate source poses of the same
equipment. The test covered 384 native 576 × 576 layers. Blender
rendered the clean body and ground-truth equipment separately, with
occluded equipment removed using a render matte. Fitting used the
projected attachment point and axes from the rig. The final method
also estimated visibility from the posed body's depth.

#tbl(
  columns: (auto, auto, auto, auto, auto),
  [Equipment], [Translation], [Neutral warp], [Three references], [With body depth],
  [Swords], [13.24%], [67.79%], [75.32%], [76.63%],
  [Axes], [8.78%], [57.81%], [66.34%], [68.23%],
  [Shields], [71.20%], [89.25%], [90.38%], [94.85%],
  [Armor], [71.42%], [78.54%], [78.88%], [75.60%],
  [Overall], [41.16%], [73.35%], [77.73%], [78.83%],
)

Each cell is mean visible silhouette IoU at alpha ≥ 128. All four
shield designs averaged above 90% with the estimated visibility mask.
Axes gained 8.53 percentage points from the reference bank and reached
68.82% when compared with fully visible targets. Armor's unoccluded
score was 93.16% with three references. Comparing to visible targets
reduced it to 78.88%, and the approximate depth mask reduced it by a
further 3.28 points. The mask treats curved parts as planes, and these
results isolate visibility handling as a larger problem for armor
than for the handheld blades. See
`docs/benchmarks/mpfb-equipment-variations.json`.

The frozen 400-step U-Net from the original rigid-prop pilot was
evaluated on the same poses at its trained input size of 96 × 96.
With a clean body and an aligned, same-design neutral reference, mean
visible IoU was 4.31% for swords, 3.36% for axes, 44.78% for shields,
and 57.01% for armor. Overall it achieved 27.37%, compared with 25.11%
for copying the neutral reference and 78.56% for projecting the rig
and resizing its output to the same evaluation grid. The checkpoint
had previously seen swords and shields. Axes and armor were new
categories, and the test also changed pose, camera framing, and body
profile. The rig-assisted scores measure fitting when the attachment
geometry is supplied. See `docs/benchmarks/mpfb-equipment-frozen-prop.json`.

== Learned placement and visibility pilot

The pilot used 1,024 layered training cases and 256 layered validation
cases with separate MakeHuman body profiles and motion templates.
The placement stage also used 768 clean training poses with projected
attachment labels. The inference inputs were the clean target and
reference frames, an aligned equipment reference, and its source
attachment guides. The model predicted the target guide and warped the
source artwork. A second model estimated occlusion, with each equipment
type's cutoff selected on validation cases.

The original 384-case Blender benchmark was excluded from training.
Its designs share procedural families with the altered training meshes.
At 576 × 576, mean visible IoU was 0.3380, with 0.0360 for swords,
0.0363 for axes, 0.5827 for shields, and 0.6970 for armor. The mean
attachment error was 18.11 pixels. On the common 96 × 96 grid, the
pilot reached 0.3390 against 0.2737 for the frozen U-Net. The gain
was at least 0.02 IoU on 227 of 384 frames and the decline was at least
0.02 on 72 frames. The U-Net uses an aligned source image, while the
pilot also receives Blender's source attachment guides.

With target rig placement supplied, the learned visibility stage
reached 0.7918, compared with 0.7773 before masking on the same fit.
With Blender's unoccluded artwork supplied at its correct target
position, the visibility stage reached 0.9145. Supplying one exact
target attachment point while keeping the predicted rotations lifted
mean IoU to 0.4964. Swords reached 0.2539 and axes reached 0.2164 in
that condition. The simulated mark quantifies how much of the error
comes from the attachment position. Thin weapons still need more
accurate orientation and projection.

A separate probe used 18 native 64 × 64 frames from three independently
authored Universal LPC items. Each reference used one set of marks
placed on the source frame, with approximate depth. The Blender-trained
pipeline reached 0.7423 mean IoU and the static reference reached
0.8265. Unmasked placement reached 0.8131. The visibility stage removed
areas already authored as visible in the armor layers. This probe uses
one LPC character and one walk cycle. See
`docs/benchmarks/mpfb-equipment-fitting-pilot.json`.

== Expanded equipment training and weapon placement controls

The expanded run used 6,144 layered training examples, 768 separate
validation examples, and 3,072 distinct clean training frames with
attachment labels. The architecture matched the pilot. The dataset
covered more bodies, views, and poses, and the placement optimizer ran
for 1,600 steps compared with the pilot's 700. These changes were tested
together.

On the same 384 reserved equipment cases scored at 96 × 96, mean visible IoU
increased from 0.3390 in the pilot to 0.4081. The frozen U-Net scored
0.2737. The expanded fit improved by at least 0.02 IoU on 276 cases
relative to the U-Net and on 242 relative to the pilot. The fitting
model received the same source attachment guides as in the pilot.
At 576 × 576, mean attachment error fell from 18.11 to 10.68 pixels.
Scores were 0.0985 for swords, 0.0926 for axes, 0.6973 for shields, and
0.7382 for armor. Validation selected the final placement checkpoint
and selected step 400 of 900 for visibility.

For swords and axes, mean grip error was approximately 15 pixels,
while the projected end of the item axis missed by 39.84 and 34.41
pixels, respectively. Supplying the exact grip alone yielded 0.2532
and 0.2288 IoU. In a separate control, two exact screen-space marks
fixed both the grip and axis endpoint. The selected reference view
and estimated thickness stayed fixed. The resulting IoU was 0.7143
for swords and 0.5625 for axes. Both points came from Blender and
the test measures the potential value of predicting those guides.

On the 18 authored Universal LPC test frames, static placements
averaged 0.8265 IoU. The expanded model averaged 0.8435 before masking
and 0.7502 with the learned mask. Most of the loss came from cutting
the two already occluded armor overlays. This probe indicates that
the visibility stage needs validation with authored, pre-cut art
separately from isolated render layers. See
`docs/benchmarks/mpfb-equipment-fitting-full.json`.

== Learned sword and axe guides on Iris

Iris job `6525069` completed 1,400 updates on one V100 in 134 seconds,
using 12,288 training examples and 384 validation examples. The model
predicted a grip and a projected axis endpoint from clean body frames
and supplied reference guides. The test kept the reference view and
visibility model fixed and scored 96 sword and 96 axe overlays at
576 × 576.

#tbl(
  columns: (auto, auto, auto, auto),
  [Item], [Existing fit], [New grip only], [New grip and axis],
  [Sword], [0.0985], [0.1729], [0.2229],
  [Axe], [0.0926], [0.1596], [0.2021],
)

The two guides improved visible IoU by at least 0.02 on 136 of the 192
frames and reduced it by at least 0.02 on 37. Mean grip error fell from
15.17 to 6.76 pixels for swords and from 15.30 to 6.82 pixels for axes.
Axis endpoints still missed by 30.90 and 22.35 pixels, respectively.
The six independently authored LPC axe frames fell from 0.6120 to
0.0361 IoU with the new guides. The improvement is established on the
Blender test. The LPC probe shows a substantial remaining style gap.
See `docs/benchmarks/mpfb-weapon-guides-iris.json`.

A follow-up kept the learned grip and supplied Blender's projected
grip-to-end vector. IoU rose from 0.2229 to 0.4663 for swords and
from 0.2021 to 0.3748 for axes. Keeping the learned vector and
supplying the exact grip yielded 0.2902 and 0.2585, respectively.
Both controls held the selected reference and visibility model fixed.
Selecting a reference from the corrected learned guides instead of
the original pose estimate changed either mean IoU by under 0.001.
Better prediction of projected orientation and length offers the
largest gain measured in these controls.

On the LPC axe source frame, running the same image as both reference
and target put the grip about 20 pixels left of its supplied mark on
the 64 × 64 canvas. Subtracting the source-frame prediction bias
increased the six-frame mean IoU from 0.0361 to 0.1695. The weapon
renderer attaches to the right wrist, while the LPC source was
marked on the other side of the image. An exploratory test mirrored
the clean images and source guides, reflected the predictions back,
and removed the source-frame bias. Mean IoU reached 0.4244, compared
with 0.6120 for the existing fitter. These results concern one
character and one axe design.

== Handedness and source-frame identity experiment

Iris array `6525420` compares two 1,400-update runs with the same seed
and training split. In both runs, half the body pairs are mirrored in
expectation. The hand label, grip, and projected axis are transformed
together. The second run also uses the target body as its own reference
in 15% of training pairs, with the supplied grip and endpoint as the
desired output. These pairs teach the model to preserve the user’s marks
when the reference and target match.

The evaluation scores swords and axes on the original and mirrored
Blender holdouts with fixed reference selection and visibility weights.
It also scores the six authored LPC axe frames and measures how far the
predicted grip and endpoint drift from the supplied source marks on an
identical pair. A second LPC score subtracts this measured drift before
fitting. Mirroring tests consistency under reflection. The LPC case tests
transfer to one authored sprite and equipment design.

Both jobs completed. On the original Blender views, mean sword and axe IoU
fell from 0.2229 and 0.2021 for the prior checkpoint to 0.1847 and 0.1454
with handedness, and to 0.1790 and 0.1396 with handedness and identity pairs.
On the authored axe, direct IoU rose from 0.0361 to 0.2770 and 0.4415.
Source-frame correction raised the last result to 0.5965, compared with
0.6120 for the existing placement model.

With the identity checkpoint, supplying the exact Blender grip but retaining
the predicted axis yielded 0.3116 for swords and 0.2424 for axes. Supplying
the exact projected angle and length but retaining the predicted grip yielded
0.3401 and 0.2931. Supplying both reached 0.7143 and 0.5625 with the original
reference policy. Applying the learned visibility mask added 0.0075 for
swords and 0.0047 for axes with both guides predicted. Guide accuracy drove
the measured error gap, and the remaining gap with exact guides also warrants
testing reference coverage and the warp.

== Marked hand tracking on the authored axe walk

A CPU experiment matched a 9 × 9 patch centered on the supplied grip in
the clean source body to the clean target body. It searched integer shifts
within nine pixels on each axis and applied the best shift to the source
equipment pixels. The only equipment image used by this fit was the approved
reference for that view. An offline control used each authored target to find
the best shift within 16 pixels on each axis.

#tbl(
  columns: (auto, auto, auto, auto, auto),
  [View], [Scored frames], [Static], [Tracked], [Best shift],
  [South], [6], [0.5633], [1.0000], [1.0000],
  [North], [6], [0.3127], [0.8553], [0.8553],
  [West], [7], [0.3469], [0.2645], [0.6159],
  [East], [7], [0.3469], [0.2859], [0.6159],
)

The side views contain pose-dependent changes to the authored layer. A
second approved reference at the opposite phase of the walk improved those
views. The fit chose the closest reference by clean-body appearance. On the
six unseen frames per side, patch tracking with the second reference reached
0.4645 west and 0.4691 east, compared with 0.2898 and 0.3210 on the same
frames with one reference. Interpolating the two marked grip positions over
the loop reached 0.6690 on each side. All four views use the same body, walk,
and axe design. The south view was used to develop the patch matcher.
See `docs/benchmarks/weapon-placement-controls.json`.

== Reusing side-view motion across three rigid tools

For the left and right views, the authored tool layers sit behind the
body. Warping the already cut side reference using a second axis mark
reduced mean axe IoU from 0.6895 for translation with body masking to
0.6524. We instead used the complete front-facing drawing, registered
its translation and rotation to two approved side frames, and removed
the pixels behind the clean body after placing it. Uniform interpolation
reached 0.6941. Reusing the end angles for one extra frame and easing
translation raised the mean to 0.7891. The rotation holds were chosen
after inspecting the axe’s target-fit diagnostic, so the axe result
is exploratory.

#tbl(
  columns: (auto, auto, auto, auto, auto),
  [Item], [Side-art shift], [Complete art], [Axe motion], [Best pose],
  [Axe], [0.6690], [0.7891], [—], [0.9244],
  [Hammer], [0.6986], [0.7901], [0.7807], [0.9180],
  [Pickaxe], [0.6344], [0.7593], [0.7486], [0.8858],
)

Each row scores the same six frames per side. The complete-art column
uses the item's own two approved side frames. The axe-motion column
uses the already calibrated axe placement for both transferred designs
with only their front-facing source artwork. The best-pose control can
inspect the authored target to search for its translation and rotation.
For the axe, the eased prediction reached 0.9158 when only its translation
was corrected by that search and 0.8222 when only its angle was corrected.
All three designs come from the same LPC hand-tools collection and use
one body and one walk cycle. The test establishes transfer across these
designs on that shared animation. See `docs/benchmarks/lpc-tool-side-poses.json`
and the #link("https://opengameart.org/content/lpc-hand-tools")[LPC Hand Tools artwork and credits].

== Transferring precise position corrections to other tools

We fitted integer translations within two pixels of the existing motion
on selected west-facing axe frames. This simulated an approved per-frame
position correction with the previous rotation and body mask fixed.
Frames 2 and 6 were selected as the midpoints of the two strokes. The
six-correction condition used all six scored west-facing axe frames as
calibration. The east-facing export mirrored the west-facing motion.

#tbl(
  columns: (auto, auto, auto, auto, auto),
  [Item], [Baseline], [Two edits], [Two with interpolation], [Six edits],
  [Axe east], [0.7891], [0.8345], [0.8268], [0.9158],
  [Hammer], [0.7807], [0.8128], [0.8004], [0.8781],
  [Pickaxe], [0.7486], [0.7762], [0.7448], [0.8389],
)

Each score uses six frames per view. The hammer and pickaxe use their
front-facing artwork and the transferred axe motion. Neither supplies
side-frame labels for fitting. The axe east result is a mirrored check
of the same design and walk. On the four uncorrected axe west frames,
interpolation reduced mean IoU from 0.8000 to 0.7885. Applying corrections
only on the two edited frames preserved the 0.8000 score on the other
four. The six-edit condition demonstrates reuse of a fully corrected
walk across items on the same body.

The `fit-rigid-motion` command exported a full target-free cycle from
the clean body atlas, aligned item reference, and corrected profile.
It produced an equipment-only RGBA atlas and preserved the original
frame layout and timing. See `docs/benchmarks/lpc-tool-motion-corrections.json`.

== Retargeting the rigid motion to a second character body

The corrected male LPC walk was applied to the female LPC walk with
independently authored thin-body tool layers as targets. The renderer
kept the original complete item art, per-frame angles, and walk timing,
and cut the hidden pixels using the new body. One approved west-facing
axe reference calibrated a constant shift of one pixel left and one
pixel down. The east profile mirrored the horizontal shift. The hammer
and pickaxe used the same placement without item-specific side labels.

#tbl(
  columns: (auto, auto, auto, auto, auto),
  [Item], [Reused motion], [New front art only], [One shared shift], [Dense correction],
  [Axe], [0.6614], [0.6826], [0.8083], [0.9108],
  [Hammer], [0.6926], [0.7088], [0.8119], [0.8746],
  [Pickaxe], [0.5926], [0.6292], [0.7377], [0.8347],
)

Each score uses six frames per side. The dense correction fitted
positions on all west-facing axe frames, so its axe score comes from
the mirrored east check. Using two approved poses to choose one shared
shift returned the same offset as using one pose. Interpolating two
independent shifts reduced mean IoU to 0.7603, 0.7888, and 0.6949 for
the axe, hammer, and pickaxe respectively. This experiment transfers
across bodies within the same authored eight-frame walk and tool set.
See `docs/benchmarks/lpc-tool-body-transfer.json` and the
#link("https://opengameart.org/content/lpc-hand-tools")[LPC Hand Tools artwork and credits].

== Rigid motion on an independently authored LPC swing

The tool swing fits use 128 × 128 cells, with the original 64 × 64 body cel
centered in each. We followed the pinned LPC custom animation map. It maps
the axe and pickaxe to ten display cells and the hammer to nine. The test
scores two distinct source cels, 4 and 1, for each item in west and south.
Repeating a cel in the animation affects timing and contributes one score
at most. Authored foreground and background layers define the visible
targets. Their front or behind assignments were available to the fitter.
#link("https://raw.githubusercontent.com/LiberatedPixelCup/Universal-LPC-Spritesheet-Character-Generator/86160e7507d6841259cff624a51a63c1d4847ee3/sources/custom-animations.ts")[Pinned animation map].

#tbl(
  columns: (auto, auto, auto, auto, auto, auto),
  [View], [Item], [Three axe poses], [Rigid search], [Length search], [Swing references],
  [West], [Axe], [0.3318], [0.5497], [0.6240], [0.6955],
  [West], [Hammer], [0.1678], [0.6132], [0.6289], [0.5922],
  [West], [Pickaxe], [0.1308], [0.7689], [0.7689], [0.7232],
  [South], [Axe], [0.1235], [0.5436], [0.5521], [0.7213],
  [South], [Hammer], [0.1101], [0.5379], [0.5461], [0.5776],
  [South], [Pickaxe], [0.0487], [0.6806], [0.6806], [0.6304],
)

The first condition fits the axe on three approved poses, interpolates
the track, and applies it to each item's walk reference. The three search
columns fit directly to each scored target. The last column also selects
from artwork on approved swing cels, excluding the two scored cels. These
are diagnostic scores. The fitted axe track from all five distinct cels
transferred at 0.2144 to the west hammer and 0.1449 to the west pickaxe.
The visible shapes include changes in projection and painted motion
trails. A track calibrated on one design provided weak alignment across
these swings even though they reuse the same character poses.

The measured west axe cels are mostly behind the body. Source cel 1 is
in front. The rigid profile now stores an optional layer-order override
per frame. Grip Studio can preview and edit that override independently
of position and uses the same rendering path for export. See
`docs/benchmarks/lpc-tool-swing.json` and the
#link("https://opengameart.org/content/lpc-hand-tools")[LPC Hand Tools artwork and credits].

== Selecting approved artwork within the swing

We fitted each item's own approved swing cels, interpolated that item’s
track, and compared its default walk sprite with the approved swing
drawing closest in time. Both methods used the same placement and layer
order. The two measured cels remained excluded from calibration.

#tbl(
  columns: (auto, auto, auto, auto),
  [View], [Item], [Walk sprite], [Nearest approved drawing],
  [West], [Axe], [0.3318], [0.3974],
  [West], [Hammer], [0.0633], [0.0633],
  [West], [Pickaxe], [0.1681], [0.1733],
  [South], [Axe], [0.1235], [0.1232],
  [South], [Hammer], [0.1872], [0.1129],
  [South], [Pickaxe], [0.0455], [0.0477],
)

The west axe benefited most from time-based selection. The same approved
artwork reached 0.6955 in the target-guided position and artwork search.
The gap measures the combined effect of pose estimation and reference
selection on this clip. The rigid profile now stores alternate source
grips and drawing angles. Selecting another drawing preserves the target
grip and applies only the difference between its authored angle and the
desired angle. The CLI and Grip Studio replayed the diagnostic profile
with identical equipment-only pixels.

== Separating swing rotation error from position error

We held the nearest approved artwork and body layer order fixed, then
searched each of the 12 scored swing cels for corrections to its current
rotation and position. The rotation search allowed up to 90 degrees in
one-degree steps. The position search allowed up to 12 pixels on each
axis. Both searches scored against the authored target silhouette.

#tbl(
  columns: (auto, auto, auto, auto, auto, auto),
  [View], [Item], [Starting fit], [Rotation], [Position], [Both],
  [West], [Axe], [0.3974], [0.4738], [0.4654], [0.6321],
  [West], [Hammer], [0.0633], [0.1282], [0.4900], [0.5833],
  [West], [Pickaxe], [0.1733], [0.2259], [0.3948], [0.7708],
  [South], [Axe], [0.1232], [0.5061], [0.3297], [0.7275],
  [South], [Hammer], [0.1129], [0.3197], [0.4090], [0.5560],
  [South], [Pickaxe], [0.0477], [0.1828], [0.3582], [0.6240],
)

The front-facing axe gained more from rotation. The side-facing hammer
gained more from positioning the grip. Correcting both gave the largest
gain in each condition. The corrected profiles replay these diagnostic
edits while preserving the original art selection and frame timing.
Grip Studio exposes editable per-frame rotation around the supplied grip.
See `docs/benchmarks/lpc-swing-pose-corrections.json`.

== Fitting a swing from two marked points

We marked corresponding points along the shaft on each approved drawing
and on the 12 authored target cels. The marks were read visually before
scoring. When the far shaft endpoint was hidden on the south hammer, we
used the head socket as the second point. The fitter used the two target
marks to place and orient the selected drawing. It retained the same
artwork slots, layer order, and timing as the nearest-reference baseline.
The target silhouette was used only to score this fit.

#tbl(
  columns: (auto, auto),
  [Fitting condition], [Mean IoU],
  [Nearest-reference starting fit], [0.1530],
  [Two marks, rigid], [0.5081],
  [Two marks, affine renderer with unit length], [0.5073],
  [Two marks, stretch along the marked axis], [0.5697],
  [Target silhouette search for position and rotation], [0.6490],
)

Matching length helped the west axe most, increasing its mean IoU from
0.3775 with rigid marks to 0.5187. The west pickaxe scored 0.7601 with
rigid marks and 0.7251 with length matching. Grip Studio therefore lets
the artist choose whether to match the marked distance. The saved pose
applies both points in one edit and preserves the approved artwork and
the clean body file. The marks provide placement supervision for the
scored cels. See `docs/benchmarks/lpc-swing-two-point-marks.json`.

== Automating the swing marks

We tested whether the four clicks used for a two-point correction could
be replaced with suggestions. A reference-only heuristic selected the
wood-colored pixels, fitted the shaft axis, and identified the head
end from nearby non-wood pixels. Across the 24 reference marks used in
the benchmark, the median distance from the hand-read point was
0.82 pixels. The largest error was 5.07 pixels at the head end of
the partly hidden shaft on the front-facing hammer.

#tbl(
  columns: (auto, auto),
  [Fitting condition on all 12 held-out cels], [Mean IoU],
  [Nearest-reference starting fit], [0.1530],
  [Manual reference and manual destination marks], [0.5697],
  [Detected reference marks and manual destination marks], [0.5301],
  [Detected reference marks and interpolated destination marks], [0.0859],
)

For the interpolation condition, we detected the shaft endpoints in
approved cels of the same tool and interpolated both point coordinates
over the clip timeline. Rendering retained the starting profile's
per-cel layer order. The authored target overlays were used only for
scoring this condition. The manual-destination conditions received
points read from those overlays.

We also applied the axe's marked destination pairs to the hammer and
pickaxe while retaining their own manual reference points. The scored
body cels were pixel-identical across tools within each view. Across the
eight hammer and pickaxe cels, this transfer scored 0.1193 mean IoU,
compared with 0.0993 for their starting fit and 0.5897 with their own
manual destinations. On these swings, the equipment design and motion
are needed to interpret the target direction from the same body pose.
Shaft detection is suitable for testing as an editable reference suggestion
on this LPC palette. Destination proposals need a separate evaluation
with hand tracking and tool-specific motion. See
`docs/benchmarks/lpc-swing-mark-assistance.json`.

== Cross-action transfer on The Mana World

We ran the rigid-motion workflow on independently authored artwork from
The Mana World, pinned at `fe76a0ca87ba41034c4aba4faa3e13650d57c540`.
The split and the marked grips on standing references were committed
before scoring. We fitted one short-sword track from the chop and another
from the regular attack. Each track received four donor cels per side.
Both tracks were applied by frame phase to the same longsword and
axe chop animations. The 16 test layers remained out of calibration,
and their native timing was retained. Both authored lateral views were
used directly.

#tbl(
  columns: (auto, auto),
  [Placement condition], [Mean visible IoU],
  [Standing art], [0.0055],
  [Track from the regular attack], [0.0618],
  [Track from the same chop], [0.4526],
  [Search against scored target silhouettes], [0.8318],
)

The matched action helped on both items and both sides. On the axe,
one phase in each direction still had zero overlap with the matched
track. The search diagnostic used the same reference artwork and
reached 0.8207 mean IoU on the axe in each direction. This shows room
for better item-specific placement, even with a track from the same
action. Each item supplied its own standing reference. Both donor
tracks came from the same short-sword design. See
`docs/benchmarks/mana-world-chop-transfer.json` and the
#link("https://github.com/themanaworld/tmwa-client-data/blob/fe76a0ca87ba41034c4aba4faa3e13650d57c540/license.md")[pinned art credits].

== Testing sparse corrections on the Mana World chop

We took each frame of each Mana World test clip as the sole approved
frame in turn and scored the other three. We simulated an accurate
edit by fitting to the approved frame's authored silhouette. For the
same-action track, mean IoU on unmarked cels fell from 0.4526 to 0.3311
with a position shift across the clip, 0.2866 with a shared position
and angle correction, and 0.3030 when the shift rotated with the
equipment. The shared position and angle correction reached 0.8318
on the approved cels themselves. Each mean uses 48 predictions across
16 distinct source cels.

An exploratory follow-up approved each pair of frames. Holding the
correction outside the approved interval reduced unmarked-cel IoU
to 0.3013. Restricting the interpolation to the interval yielded
0.4223. On the bracketed cels alone, the original scores averaged
0.3835 and the interpolated fits averaged 0.2926.

Applying edits only to the approved frames raised whole-clip mean
IoU to 0.5474 with one approval and 0.6422 with two. These means
include the edited frames. Every unmarked equipment cel matched
the original output pixel for pixel. The test used silhouette-fitted
edits to isolate the effect of propagation from annotation error.
See `docs/benchmarks/mana-world-sparse-corrections.json`.

== Controlled CPU training pilots for improved fitting

We ran twelve training jobs in three small experiments. The test protocols,
source papers, and commands are in `docs/PLACEMENT_TRAINING_PLAN.md`.

We froze the grip predictor and image features of the handed identity
checkpoint. We trained an axis head for 320 steps in each run, comparing
endpoint supervision with a grip-relative objective for direction and
length, at seeds 42 and 43. The direction-and-length runs averaged
0.1753 and 0.1436 visible IoU on the 96 Blender sword and 96 axe layers.
The starting checkpoint reached 0.1790 and 0.1396 respectively.
The updated runs averaged 0.6178 on the six LPC axe cels after correcting
reference-frame drift, compared with 0.5965 for their starting checkpoint
and 0.6120 for the existing placement model. The two updated seeds
scored 0.6246 and 0.6109. The checkpoint comparison confirmed that only
axis weights changed.

The second experiment trained small networks to blend the frozen
Blender blade predictor with an interpolated guide from six marks.
Both models trained on simulated noisy marks from five clips and used
the same three calibration clips. Three seeds per model averaged
0.4124 mean visible IoU for framewise blending and 0.4095 for blending
with neighboring predictions. The existing three-frame smoother reached
0.4103 on the same 30 unmarked frames. Framewise blending improved
inside sweep from 0.3580 to 0.4335 and reduced high cross from 0.4626
to 0.3914. Both test clips use the crystal sword and visual marks from
the prior overlay trial.

The visibility pilot compared 240 updates on isolated equipment with
240 updates that also included partially pre-cut layers. Both runs
used paired validation and kept placement fixed. Mean visible IoU on
the 384 Blender layers was 0.3993 on isolated training and 0.3979 on
mixed training. Plain placement scored 0.3970. Both trained masks
selected a zero cutoff for armor on validation. That preserved the
placement-only scores of 0.9692 and 0.9492 on the two authored
LPC armor probes, where the original mask had reduced the scores to
0.8220 and 0.8166. Mixed training did not improve the test mean over
the matched isolated-only run.

These pilots identify tradeoffs between motion clips and between
synthetic and authored art. The `placement-training-plan.json` record
under `docs/benchmarks` includes the checkpoints used, per-motion scores,
and results for each seed.

== Learning to rank placements on authored Mana World cels

We reconstructed 223 authored body-and-equipment correspondences from
six Mana World designs and 80 validation correspondences from two
other designs. The training correspondences contain 72 unique clean
frames from one body template. The importer used the published XML
timelines, recorded attribution, and rejected mismatched durations,
empty equipment cels, and exact duplicates. The original chop action,
its three gear designs, and its exact clean body frames were excluded
from the constructed corpus.

We trained two small CNNs for 500 updates to predict visible IoU from
the clean body and a rigid placement candidate. The authored condition
used the original equipment masks as supervision. In the control,
we replaced each training target with the standing artwork rigidly
registered to that mask. Both conditions used the same training
candidate poses and the same authored validation targets. Validation
used complete gear designs, with actions available in training.

#tbl(
  columns: (auto, auto, auto),
  [Selection rule], [Validation designs], [Held-out chop],
  [Starting transferred motion], [0.2818], [0.4526],
  [Ranker with authored labels], [0.2915], [0.3089],
  [Ranker with rigid reconstruction labels], [0.3015], [0.3560],
  [Best candidate using the scored silhouette], [0.4536], [0.5952],
)

The two models ranked the same 175 candidates per test cel. The
candidate-search condition uses the target silhouette after predictions.
The authored-label ranker changed seven of 16 held-out cels, improving
one and worsening four. The rigid-label ranker changed four cels,
worsening three. Candidate coverage left room for an improvement,
while ranking from the clean body and candidate alpha failed to transfer
to the unseen action. See `docs/benchmarks/mana-world-authored-ranker.json`.

== Calibrating the ranker on unseen Mana World actions

We separated validation by action as well as by equipment design. The
three validation folds used regular attack, two-handed attack, and walk.
Each fold excluded from model fitting every action sharing an exact
body cel with its validation action. Regular attack and sword stab
therefore left training together. Each validation clip still received
a starting track from a separate item in its own action, as in the
reserved chop test.

The matched rankers used identical candidate pairs, with a starting
pose perturbed from an authored fit. One regressed visible IoU for
both poses. The other regressed the difference in IoU between the
candidate and the starting pose. We selected checkpoints and score
margins across two seeds and three validation folds. The guarded
policy also required at least the starting-track IoU in each validation
fold, averaged across seeds. All settings were fixed before testing
the refitted models on the 16 reserved chop cels.

#tbl(
  columns: (auto, auto, auto, auto),
  [Evaluation action], [Cels], [Starting track], [Best candidate using the target],
  [Regular attack], [16], [0.2885], [0.4108],
  [Two-handed attack], [16], [0.5017], [0.5278],
  [Walk], [48], [0.2063], [0.4432],
  [Validation action mean], [80], [0.3322], [0.4606],
  [Reserved longsword and axe chop], [16], [0.4526], [0.5952],
)

Neither objective improved any validation action at the tested settings
when averaged across seeds. At a zero acceptance margin, the best
absolute and relative checkpoints reached only 0.0409 and 0.0387
on the validation action mean. Both selection policies required a
margin of 1 at step 100, preserving all 16 chop placements at
0.4526. Each fold used an authored donor track and 80 to 207
training correspondences from one body template. The grid diagnostic
still identifies room to improve, especially on walk and the reserved
chop. See `docs/benchmarks/mana-world-action-held-out.json`.

== Learning from actual equipment transfer errors

We compared two ways to supervise a model that predicts grip shifts and
angle changes. Both conditions use the shape of the standing target
and donor artwork, the current pose, and the body silhouette near
the proposed grip. One starts from a real same-action transfer from
another design. The other starts from a random perturbation of the
target item's fitted pose. A grid search against the authored layer
supplies the training correction. The matched subset contains 175
frames, 143 walk and 32 regular attack. No other training action
contains overlapping examples from two designs at matching phases.

Using the full predicted change, the best validation action mean was
0.1491 for real transfers and 0.0906 for random perturbations across two
jitter seeds. The transfer fit was deterministic. Both validation
policies selected zero correction, preserving 0.4526 mean IoU on the
16 reserved chop cels.

#tbl(
  columns: (auto, auto, auto, auto),
  [Target-guided diagnostic], [Longsword], [Axe], [Pooled],
  [Starting track], [0.6158], [0.2893], [0.4526],
  [Shift only], [0.6528], [0.4115], [0.5321],
  [Rotate only], [0.6158], [0.4700], [0.5429],
  [Shift and rotate], [0.6528], [0.5375], [0.5952],
  [Wider rigid search], [0.8428], [0.8207], [0.8318],
)

The wider search is the target-guided measurement from the original
chop study, with a different search range and angular resolution.
In the local grid, the longsword benefits from shifts and the axe
benefits from shifts and rotations. The difference between the two
searches leaves a proposal-coverage gap alongside the observed
selection errors. See `docs/benchmarks/mana-world-transfer-correction.json`.

== Matching the proposal budget before comparing selectors

We saved three 175-pose candidate lists per Mana World frame before
scoring the authored validation layers. The original grid reached
0.4606 best-candidate mean IoU across the three validation actions.
A wider but coarser grid reached 0.4159. Searching around multiple
torso-height contour points reached 0.4593. Validation selected the
original grid. Across the 16 reserved chop cels, the corresponding
best-candidate means were 0.5952, 0.5572, and 0.5818. The wider
target-guided search from the original benchmark used a different
search budget.

On the frozen original grid, we compared a geometry score with a
pairwise ranker trained on 175 examples of transfers between different
designs. The pairwise model learns from near misses and stronger
errors in each frame's candidate list. Both methods selected unchanged
transfer on held-out-action validation and on all 16 chop cels. The
reserved score was 0.4526 with a 0.1426 mean gap to the best candidate.
This pilot used one clean body template. See
`docs/benchmarks/mana-world-placement-stages.json`.

== Learned attachment proposals on reserved Blender bodies

We trained two heatmap models on 9,216 rendered frames covering
eight body profiles and six sword, axe, and shield designs. The
labels were the projected attachment point and primary-axis endpoint.
Two other bodies and three distinct designs supplied 144 validation
examples. The test used another two bodies, six posed states, and
three reserved designs for 72 frames. The existing Blender model
provided the starting guide and visibility model for all conditions.
It had seen proportion variants based on the test prototypes.

At 175 candidates per frame, the mean best unoccluded IoU across
seeds rose from 0.5062 with the local grid to 0.5126 with heatmap
proposals. Sword coverage rose from 0.3534 to 0.3829, axe coverage
fell from 0.3664 to 0.3519, and shield coverage rose from 0.7987
to 0.8030. Applying the heatmap estimate directly lowered the
mean visible IoU from 0.3066 to 0.2730. Providing the exact rig
mount and primary axis reached 0.6607 unoccluded IoU under the
same geometry renderer. See
`docs/benchmarks/blender-attachment-shortlists.json`.

== Predicting the axis relative to a frozen grip

We kept the heatmaps and their shared image features fixed and
trained a grip-relative axis head for 320 updates per seed.
On the same 72 reserved frames, direct visible IoU rose from
0.2730 to 0.3115, above the existing placement's 0.3066.
Best-candidate overlap increased from 0.5126 to 0.5180.
The sword's shortlist declined slightly, while axe and shield
shortlists improved. Mean projected length error fell from
30.84 to 15.62 pixels and mean angle error rose from 14.08 to
19.61 degrees. Grip predictions stayed fixed. See
`docs/benchmarks/blender-attachment-relative-axis.json`.

== Combining direction and length from two predictors

We combined direction and length independently from the two
checkpoints while holding the grip and renderer fixed. Across
144 validation frames, the relative head supplied both components
under the pooled selection rule. It retained 0.3115 mean visible
IoU on the 72 reserved frames. The heatmap direction paired with
relative length reached 0.3148 on those frames and 0.3173 on
validation, just below the selected model's 0.3179.

Selecting a separate pair by validation category improved the
shield's reserved IoU from 0.7041 to 0.7221, but reduced the pooled
IoU to 0.3024. Each category had one validation design.
See `docs/benchmarks/blender-attachment-axis-components.json`.

#pagebreak(weak: true)

== What limits right-palm placement?

The later studies isolate two sources of error. The model can locate the
wrong part of the body, or it can place the grip accurately and still
misjudge the projected direction and length. We use visible alpha IoU
after occlusion to measure their combined effect. The right-palm studies
exclude the forearm-mounted shield. Two designs share each body pose.

*Rotating around a misplaced grip.* On the earlier 72-frame regression
set including shields, a selector trained on predictions for held-out
bodies improved validation IoU from 36.87% to 37.60% but fell from
36.98% to 36.51% on regression. Even choosing the best of three directions
with the target mask left nine of 144 observations at zero overlap.
Each equipment frame appeared once per upstream seed.

*Which way the grip moves matters.* On 640 new palm observations,
training on errors from unfamiliar bodies reduced mean grip distance
from 9.68 to 9.30 pixels. The component perpendicular to the true axis
grew from 7.06 to 7.23 pixels. A shift across a narrow shape can remove
most of its overlap. Swapping the two models' grips and projected axes
independently attributed +0.43 IoU points to the new axis and −0.38 to
the new grip, averaged over both swap orders. This measures the whole
grip change. It cannot isolate the effect of perpendicular error alone.

*Preserving spatial detail.* A local heatmap let the direction model read
features at the predicted grip. With the same expanded training data and
2,000 updates, this raised IoU from 28.19% with pooled features to 37.37%
across 252 new body frames. In a separate study of 360 frames, the
spatial baseline scored 35.62%. Refining a rotated crop and estimating
relative length from two marks on the neutral artwork reached 59.41%.
Holding length fixed in that two-mark model gave 54.90%. Each study
scored the two seeds separately before averaging.

== What remains visible on a flat sprite? <palm>

We replaced body color with constant gray, preserving alpha, pose,
artwork and targets on 378 body frames. With the same two marks, the
clip tracker scored 60.40% in studio lighting and 40.74% on flat bodies.
Using neighboring frames added only 0.39 points on flat inputs over
combining both seeds independently per frame. Thirteen of the 16 flat
misses came from one clip.

Each row below compares two methods on the same flat layers at
576 × 576 pixels. Motion and camera mix change between rows. A miss
means zero visible overlap.

#tbl(
  columns: (1fr, auto, auto, auto),
  [Change from the comparison method], [Layers], [Visible IoU], [Misses],
  [Use the whole body for interior grips], [756], [43.04% → 44.24%], [20 → 2],
  [Blend estimates and forecast short arcs], [960], [45.20% → 45.86%], [9 → 1],
  [Correct errors using similar silhouettes], [1,152], [44.45% → 47.09%], [0 → 0],
  [Refit and learn a shared similarity measure], [1,152], [45.47% → 47.74%], [6 → 6],
)

The whole-body fallback lost overlap on both oblique views. Correcting
recurring errors cut layers below 10% from 40 to 17 even though both
methods had zero misses. In the last row, refitting with more data alone
reached 46.50%. Learning separate corrections for position, direction
and length reached 47.52%. All six variants missed the same three frames.

Study records in `docs/` include `VISUAL_SELECTOR.md`, `HELD_PALM.md`,
`SPATIAL_PALM.md`, `PALM_PROJECTION.md`, `TEMPORAL_PALM.md`, `ARM_PLACEMENT.md`,
`PALM_CONSENSUS.md`, `PALM_RESIDUAL.md` and `PALM_CONTEXT.md`.

#pagebreak(weak: true)

== Which end of a grip jump is wrong? <timing>

On a reversal, the earlier pause rule trusted a grip that was already
34 pixels off. The next grip was within one pixel of the target.
Propagating the earlier error cost 52.20 IoU points on that frame,
averaged across both designs. We tested three changes in sequence,
freezing predictions before scoring each new set. All three use the
same learned model with separate corrections from @palm.

*Look on both sides.* We measure each step by summing absolute changes
in body alpha. When the outline barely changes but the grip jumps, we
leave both suspect frames out of a local quadratic fit. The closer pose
supplies the anchor and the curve supplies displacement and turn. On
1,008 new layers the bidirectional fit raised IoU from 48.08% to 48.41%
over the pause rule. Layers below 10% fell from 40 to 36, but misses
rose from zero to two. Both came from one gradual slowdown. Several
short steps had lowered the local median enough to hide the first one.

*Estimate pace before the slowdown.* We scaled movement and turn by the
change in silhouette relative to two preceding faster steps, also reading
the sequence backwards for restarts. On 504 new layers this raised IoU
from 49.79% to 50.89% over the bidirectional fit. Misses doubled from
three to six. We recovered one miss and introduced four by propagating
a 32-pixel anchor error backwards across two frames.

*Limit extrapolation.* We now accept a pace correction only if a direct
grip estimate within two frames reaches at least as far in the proposed
direction. Replaying the 504 layers removed all four new misses and
rejected one helpful correction. We used those errors to design the
check. The table gives its first separate test on 48 new seven-frame
clips with two restart paths, one slowdown and a reversal per view.
IoU measures visible overlap. Zero counts are included in the column
below 10%. Grip and angle report mean position and direction errors.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto),
  [Method on 672 layers], [IoU], [Zero], [Below 10%], [Grip], [Angle],
  [Earlier pause rule], [51.26%], [19], [55], [3.34 px], [3.04°],
  [Direct estimate], [51.43%], [17], [55], [3.24 px], [3.14°],
  [Forward fit], [51.33%], [12], [52], [3.07 px], [2.98°],
  [Bidirectional fit], [51.52%], [17], [54], [3.19 px], [3.10°],
  [Add pace estimate], [51.99%], [8], [40], [2.64 px], [2.77°],
  [Bounded pace], [*52.06%*], [*8*], [*39*], [*2.61 px*], [*2.75°*],
)

Relative to the pause rule, bounded pace improved 16 clips and hurt
three. It recovered 11 missed layers, nine to at least 10% IoU, without
introducing a new miss. In total 20 layers reached the 10% threshold
and four dropped below it. The limit on extrapolation changed just one
frame and prevented no complete misses on this test. Most of the gain
came from the pace estimate.

One restart path accounted for six recovered misses. On the other,
mean IoU fell from 43.87% to 43.60%. All eight remaining misses came
from six body frames in the final three steps of gradual slowdowns.
The reviewer flagged five of those frames.

The 2,184 layers share 1,092 distinct body silhouettes and two familiar
designs on one rig. Transfer to hand-drawn art remains untested. Both
methods remain optional. Maximum transform differences between batch
and command exports exceeded the 0.001 tolerance for both bidirectional
(0.001744) and bounded (0.001281) fits. Six of 420 thresholded masks
differed by one pixel each and miss counts agreed. See
`docs/BIDIRECTIONAL_PALM.md` for protocols and frozen benchmarks.

#pagebreak(weak: true)

== Does seeing a restart help? <restart>

We rendered 48 new ten-frame clips and scored only their first seven
frames. A cut after frame seven let us test the same slowdown with
and without three later poses. Each body frame carries two designs.
We independently varied the frames available to the tracker and to
the bounded pace correction from @timing. The correction-only test
held the first seven direct estimates fixed.

#tbl(
  columns: (1fr, auto, auto, auto, auto),
  [Method on 672 layers], [IoU], [Zero], [Below 10%], [Grip error],
  [Bounded pace, seven frames], [48.80%], [6], [47], [2.60 px],
  [Later frames for correction only], [48.59%], [4], [53], [2.70 px],
  [Later frames for tracker only], [48.49%], [7], [52], [2.70 px],
  [Later frames for both stages], [48.38%], [4], [52], [2.68 px],
  [Continue grip alone, seven frames], [49.34%], [2], [31], [2.19 px],
  [Continue grip and full turn, seven frames], [49.30%], [2], [33], [2.19 px],
  [Continue grip and half turn, seven frames], [49.92%], [2], [30], [2.19 px],
)

The restart helped some clips. In the 28 clips with at least one later
pose within four pixels and five degrees of the rig, using the full
sequence gained 0.44 points on average. In the other 20 it cost 1.60
points. This grouping uses labels after scoring. It also depends on the
path and camera.

We tested a second approach on the same seven frames. When the review
score indicates a reliable approach followed by an uncertain fit, we
scale the last reliable grip displacement by cumulative silhouette
change. We carry half the corresponding turn and keep projected length
and shape. The rule stops after three short steps or one large step's
worth of silhouette change. It improved ten body frames and hurt two.
On the final three shared frames alone it raised IoU from 32.86% to
35.49%. Both remaining misses came from one frame where accumulated
change reached 1.06 times the limit. The rule discarded its correction,
leaving a 38-pixel grip error.

== Capping the distance of a correction

We tested keeping the correction at the maximum distance when progress
exceeds one stride. On the clips that inspired this change it recovered
both misses. A separate test used 36 new clips with two gradual
slowdowns and a curved control.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto),
  [Method on 504 layers], [IoU], [Zero], [Below 10%], [Grip], [Angle],
  [Bounded pace], [47.62%], [5], [48], [2.78 px], [3.54°],
  [Discard beyond one stride], [48.39%], [3], [40], [2.45 px], [3.30°],
  [Cap at one stride], [49.79%], [0], [26], [2.13 px], [3.08°],
)

Compared with bounded pace, 23 layers reached at least 10% and one
fell below. All five recovered misses reached at least 10%. On the three
curved body frames where the fit changed, IoU rose from 16.21% to 19.73%
while grip error rose from 5.43 to 15.85 pixels. Two improved mask scores
concealed worse placement. Both studies use one rig and familiar designs.
See `docs/PALM_RESTART.md` for paired results and reproduction commands.

#pagebreak(weak: true)

== Can we see which way the wrist turns? <wristpair>

The curved paths in @restart exposed a problem with extending the last
reliable step. We tested the first slow step as a warning on 72 new clips.
Four paths use quadratic joint interpolation and two use linear controls.
On the four curves, canceling the correction when the first slow step
turned by at least 10° reduced grip error from 2.58 to 2.35 pixels.
Requiring a consistent earlier turn gave 2.22 pixels. Bounded pace alone
still did better at 2.10 pixels.

We learned to correct the remaining grip, angle and length errors after
the capped fit, using 1,842 body frames from six earlier studies.
Current pose and silhouette features raised visible IoU from 46.21%
to 52.21% across all 1,008 layers. Adding the last three changes of
grip and direction plus the change in outline around the hand raised
it to 54.85%. Curved grip error fell to 1.48 pixels. Two curved paths
lost overlap despite better grips. Both reversed the wrist motion
seen on the other curves.

*Matched test.* We rendered three new arm paths with both signs of the
wrist rotation, holding the other joints, body, camera and timing fixed.
The primary outcome was direction error on the two curved paths with
both signs. Each refit adds 504 rows. Broad uses all six paths from
the first test. Repeat uses three curves twice. Paired uses those three
curves and the same motions with the wrist reversed.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto),
  [Second test], [Curved angle], [All angles], [Grip], [IoU], [Below 10%],
  [Cap], [4.63°], [3.82°], [1.98 px], [47.29%], [49],
  [Original history], [4.49°], [3.39°], [1.04 px], [51.15%], [31],
  [Broad], [3.58°], [2.77°], [0.80 px], [54.65%], [4],
  [Repeat], [3.70°], [2.86°], [0.86 px], [53.95%], [8],
  [Paired], [2.55°], [2.15°], [0.75 px], [57.16%], [0],
)

No method missed a layer completely. Paired training reduced direction
error on the harder sign from 5.21° to 2.64°. On the easier sign error
rose from 1.56° to 1.66°. On linear controls IoU fell from 62.49% to
61.72%.

*What the outline hides.* In 32 of 252 matched frame pairs, the
silhouettes were pixel-identical and the correct projected directions
differed by 10.58° on average. A single answer per pair must average
at least 5.29° of error. The paired clip model reached 4.62°. We kept
each current pose fixed and exchanged the last three changes of
direction between the two clips. Error rose to 6.61°. Exchanging only
the grip changes gave 4.66° and exchanging only the outline changes
gave 4.62°. These swaps test what the model uses on short hidden endings.

These are related motions on one rig. Each test uses four body profiles,
three views and two designs per pose. The older flat replay fell from
43.34% with cap to 35.74% with paired training on 32 layers. Both new
methods remain optional. On 504 command exports, 17 exceeded the
0.001 transform tolerance. Twelve thresholded pixels differed across
the two tests. See `docs/PALM_HISTORY.md` for the regression checks
and reproduction commands.

#pagebreak(weak: true)

== Does seeing the wrist emerge help? <lookahead>

The ambiguous frames in @wristpair came at the ends of clips. We moved
the ambiguity into the middle. For each approach, the wrist can reverse
or continue through zero as the arm turns back. In the diagonal view
both exits gave identical silhouettes for the first nine frames. The
correct directions already differed in frames eight and nine. The first
distinguishing image arrived at frame ten.

We ran the paired correction in both playback directions on one shared
track. A small network learns how much to trust each direction for grip,
angle and projected length separately. It uses recent motion, outline
coverage near the grip, review scores and disagreement between fits.
We trained it on the previous 504 body frames, reusing them to form
216 sequences with different return paths.

*Same hidden frames, different amounts of future information.* We cut
each pair just before the silhouettes first differed and restored one
frame at a time. We measured the same 32 pairs of body frames at
every step, with two designs each.

#tbl(
  columns: (1fr, auto, auto, auto),
  [Fusion on 128 layers], [Angle error], [Grip error], [IoU],
  [Shared prefix], [6.63°], [3.34 px], [33.25%],
  [One more frame], [5.99°], [3.48 px], [34.66%],
  [Two more frames], [5.39°], [3.87 px], [35.79%],
  [Three more frames], [4.21°], [4.19 px], [34.89%],
  [Full clip, four more frames], [4.20°], [4.18 px], [34.98%],
)

The target directions differed by 9.47° on average. A single answer
per shared prefix must average at least 4.73° error. The model beat
that bound with three more frames. Full fusion recovered the sign of
the difference in 28 of 32 pairs but predicted only 3.27° separation
on average. Backward correction alone reached 4.22° error.

The grip regression was concentrated on the higher arm path. In a
follow-up on the same frames, keeping the prefix grip and taking the
other components from full fusion reached 38.14% IoU. Locating the
cut required both exits. This diagnostic needs an independent way to
choose the grip before we can use it on a single clip.

#tbl(
  columns: (1fr, auto, auto, auto, auto),
  [All 1,664 layers], [Angle error], [Grip error], [IoU], [Below 10%],
  [Forward], [2.68°], [1.51 px], [52.29%], [10],
  [Backward], [2.77°], [1.41 px], [52.34%], [2],
  [Equal weights], [2.57°], [1.32 px], [52.33%], [0],
  [Learned fusion], [1.94°], [1.32 px], [56.31%], [0],
)

Fusion improved 60 of 64 clips over the forward correction. All methods
had zero complete misses. The study covers two related arm paths on a
single rig. See `docs/PALM_LOOKAHEAD.md` for the older replay, export
check and reproduction commands.

#pagebreak(weak: true)

== Can we correct the grip after lookahead? <gripgate>

The forward and backward fits in @lookahead sometimes put the hand on
the same side of its target. Weighting them differently can only move
the grip along the line segment joining them. We trained a correction
that can also move perpendicular to that line. It uses one clip and
keeps direction, length, width and shear fixed.

We trained on the previous 832 body frames. We then rendered 48 new
clips with longer turns, four new body profiles, two cameras and three
arm paths. Each of the 720 poses carries a sword and an axe in separate
renders. After freezing the fits we found 32 pairs of frames whose
silhouettes still matched despite different target directions. That
gives 64 hidden poses and 128 equipment layers.

#tbl(
  columns: (1fr, auto, auto, auto, auto),
  [Grip method], [Hidden error], [Hidden IoU], [All IoU], [Below 10%],
  [Lookahead], [4.17 px], [39.16%], [52.51%], [10],
  [Forward grip], [3.89 px], [40.65%], [52.14%], [13],
  [Learned blend], [3.58 px], [40.66%], [53.17%], [9],
  [Current frame], [2.85 px], [42.26%], [53.08%], [9],
  [Grip residual], [2.92 px], [42.13%], [53.06%], [9],
  [Geometry], [2.69 px], [43.07%], [53.40%], [6],
)

The last column counts layers across all 1,440 renders. No method
missed a layer completely. Even choosing the closest point on each
segment with access to the true grip left 3.12 pixels of mean hidden
error. Geometry beat that choice on 33 of 64 poses. It uses the fitted
pose, reference marks, outline coverage and motion in both directions.
It omits image crops in the final correction.

*Where it helped.* On the rising path, hidden grip error fell from
5.77 to 2.60 pixels. On the new lower path it fell from 4.61 to 4.23
pixels, with only eight qualifying poses. When we trained on just one
of the two older arm paths, geometry increased hidden error on the
other in both trials. We kept it optional.

*What still limits overlap?* We supplied projected rig measurements
after prediction and rendered the same 128 hidden layers again.

#tbl(
  columns: (1fr, auto),
  [Measurements supplied to the grip residual fit], [Visible IoU],
  [None], [42.13%],
  [Grip alone], [47.17%],
  [Direction alone], [50.68%],
  [Grip and direction], [56.85%],
  [Grip, direction and length], [56.33%],
  [Full relative projection including width and shear], [62.51%],
)

Direction gave the larger gain of the two single changes. Width and
shear also matter even with both endpoints correct. The rig measurements
are diagnostic only. See `docs/PALM_GRIP.md` for the export checks,
limitations and reproduction commands.

#pagebreak(weak: true)

== When both tracks lose the hand <radial>

The grip correction in @gripgate averages 32 silhouette samples around
each candidate at three radii. We preserved individual directions around
the fused grip and separately learned displacement along and across the
predicted equipment axis. We trained on the same 832 body frames and
held direction and shape fixed. On the earlier 128 hidden layers, six
rings reduced grip error from 2.69 to 2.46 pixels. Visible IoU changed
from 43.07% to 43.02%.

*New paths.* We tested two new arm curves with paired wrist exits on
four body profiles and three views. Of 720 body frames, 68 had identical
silhouettes through the current frame and differing directions. The
middle camera contributed 52 and the front 16. The diagonal view
exposed the exit earlier. Each frame has two equipment designs.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto),
  [Correction], [Hidden error], [Hidden IoU], [All IoU], [Below 10%], [Misses],
  [Lookahead], [10.01 px], [23.99%], [38.84%], [293], [11],
  [Geometry], [9.78 px], [25.89%], [39.26%], [291], [11],
  [Local output], [9.73 px], [25.91%], [39.26%], [291], [11],
  [Three rings], [10.14 px], [25.16%], [39.07%], [297], [12],
  [Both], [10.12 px], [25.18%], [39.04%], [300], [12],
  [Six rings, local], [9.99 px], [25.33%], [39.13%], [293], [12],
  [Relative motion], [9.83 px], [24.77%], [39.16%], [285], [10],
  [Adaptive gain], [9.88 px], [24.51%], [39.09%], [291], [11],
)

The last two columns count all 1,440 layers. Relative motion reduced
severe errors on hook but increased them on sweep. The new results
do not justify replacing geometry.

*Hook from the middle camera.* The elbow and wrist projected just
1.96 pixels apart in frame four. Mean grip error rose from 0.55 pixels
in frame three to 6.50 in frame four and 16.70 in frame five. At the
turn in frame eight, even the best blend of the two grips using the
true target missed by 24.48 pixels. Both passes share the initial track.

*All 11 geometry misses* occurred on hook at frames five and twelve.
Even the full equipment masks had zero overlap before visibility.
We supplied rig measurements on these layers alone and rendered again.

#tbl(
  columns: (1fr, auto, auto),
  [Supplied measurement], [Visible IoU], [Misses],
  [Direction], [4.29%], [2],
  [Grip], [14.87%], [0],
  [Grip and direction], [69.01%], [0],
  [Full projected geometry], [77.51%], [0],
)

These are diagnostic results on selected failures. See
`docs/PALM_RADIAL.md` for the holdouts, limitations and reproduction.

#pagebreak(weak: true)

== Can a fitted skeleton locate the grip? <skeleton>

We revisited @radial using only a neutral body silhouette and the ordered
body alpha images of each clip. The solver knows the MakeHuman rig,
neutral stance, closed grasp, joint axes, stride coupling and orthographic
camera model. It estimates the body proportions and camera from the
reference, then rotates the joints to align the projected mesh with each
outline. A sequence pass penalizes changes in angular velocity. We froze
the tracks before using the two neutral artwork marks to attach each
design. We kept the renderer, visibility model and targets fixed.

*Hook and sweep.* The grip-only control gives geometry the sequence
grip. After inspecting the first fits, we also tried restarting wrist roll
at neutral, increasing the acceleration penalty and softly favoring a
relaxed wrist. We call this combination regularized.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto),
  [Method], [IoU], [Grip], [Direction], [Below 10%], [Misses],
  [Geometry], [39.26%], [6.53 px], [3.60°], [291], [11],
  [Independent], [49.46%], [1.89 px], [8.36°], [198], [1],
  [Sequence], [54.27%], [1.14 px], [5.60°], [95], [0],
  [Grip only], [48.86%], [1.14 px], [3.60°], [20], [4],
  [Regularized], [60.19%], [0.77 px], [1.82°], [24], [4],
)

Regularization reduced the 95th percentile of direction error from
25.14° to 6.85° but increased the median from 0.43° to 0.75°. Relative
to geometry, the regularized fit improved all 48 clip averages and 644
of 720 frame averages. The 136 layers with identical prefixes improved
from 25.89% to 50.68% IoU. All 11 original misses rose above 10%.

*Reanimating the body.* We regenerated the fitted bodies in Blender
and aligned their neutral meshes to the interpolated templates. Across
720 frames, sequence and regularized body IoU averaged 99.16% and
99.18%. On the fourth frame of the diagonal reversing hook for body 2,
98.79% body overlap hid a 25.49 pixel grip error. The recovered elbow
bent 34.38° instead of 13.24°. Both weapons missed on both exits.

*Reach, rise and dip.* We repeated the comparison on the 1,440 earlier
layers from @gripgate. Regularized fits improved 43 of 48 clip averages.
All 26 layers below 10% came from the front camera.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto),
  [Method], [IoU], [Grip], [Direction], [Below 10%], [Misses],
  [Geometry], [53.40%], [1.67 px], [2.16°], [6], [0],
  [Independent], [50.89%], [1.43 px], [7.57°], [173], [1],
  [Sequence], [55.22%], [0.79 px], [5.25°], [123], [0],
  [Regularized], [59.46%], [0.52 px], [1.76°], [26], [1],
)

Both comparisons reuse known synthetic benchmarks. These results
support constrained inverse kinematics within one rig family. Transfer
to authored sprites remains open. See `docs/SKELETON.md`.

#pagebreak(weak: true)

== Does searching more elbow bends help? <elbow>

The hook and dip failures in @skeleton needed corrections in opposite
directions. We kept each previous pose and restarted the arm from
five elbow offsets of −24°, −11°, 0°, +11° and +24° with a relaxed
wrist. We refitted the shoulder, elbow and wrist against the silhouette.

*Local selection* chooses the lowest contour cost in each frame.
*Sequence selection* adds speed and acceleration costs and finds the
least expensive path by dynamic programming. Both start from a
full-clip fit. Both finish with the same 16 iterations of joint motion
refinement. A control applies those iterations to the previous solution.

#tbl(
  columns: (1fr, auto, auto, auto, auto),
  [Earlier clips], [Hook, sweep], [Below 10%], [Reach, rise, dip], [Below 10%],
  [Previous skeleton], [60.19%], [24], [59.46%], [26],
  [Refinement only], [59.84%], [19], [58.80%], [29],
  [Local], [62.65%], [0], [62.41%], [0],
  [Sequence], [62.50%], [0], [62.41%], [0],
)

Each set has 1,440 layers. Both searches corrected all five previous
misses. On the reversing hook, sequence selection and refinement
reduced grip error from 25.49 to 0.09 px. The elbow bent 13.53°
against a 13.24° target. The same candidate also won on outline cost
alone. Before final refinement, sequence selection beat local selection
by 0.68 and 0.52 IoU points. Refinement closed that gap.

*Reserved motions.* We froze the search before testing four new
paths on four profiles and two cameras. Wrist roll reaches 23.5°.
The 32 clips contain 480 body frames and 960 weapon layers.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto),
  [Method], [IoU], [Grip], [Direction], [Below 10%], [Misses],
  [Geometry], [33.42%], [5.31 px], [5.78°], [190], [17],
  [Previous skeleton], [55.42%], [4.31 px], [4.48°], [117], [63],
  [Refinement only], [56.69%], [3.78 px], [4.71°], [114], [52],
  [Local], [61.82%], [2.41 px], [2.52°], [51], [13],
  [Sequence], [60.80%], [2.54 px], [3.08°], [78], [14],
)

Sequence selection improved 24 of 32 clip averages over the previous
skeleton. Local selection improved 26. The evidence favors generating
several candidates. The extra path search can hold on to the wrong bend.

*Diagnostic interventions.* Supplying the true grip and direction to
the sequence result raised visible IoU to 71.32%. Even with the exact
projected rig basis, warping the neutral artwork reached only 72.95%.
Using the actual weapon rendering from each pose with the same
visibility model reached 95.69%. The remaining gap includes projection
and resampling errors in the single-image warp.

*Shoulder retry.* All 13 local misses occurred on thrust. One grip
missed by 59.6 px despite elbow and roll errors near one degree. After
inspecting those failures we tried different shoulder angles on frames
with unusually high contour cost. On this exploratory replay IoU rose
to 66.42% with zero misses and one layer below 10%.

*Independent shoulder check.* We kept the retry rule fixed and
rendered lunge and return on four further bodies and two views.
Across 480 layers, retries raised visible IoU from 53.46% to 63.07%,
reduced grip error from 9.87 to 3.33 px and cut misses from 82 to 24.
All remaining misses occurred on the same three frames of the left
camera lunge. After inspecting this interval, we initialized its angles
from the two neighboring successes. This exploratory replay recovered
all 24 misses but raised IoU by just 0.57 points. Five layers remained
below 10%. See `docs/ELBOW.md` for the controls and limitations.

#pagebreak(weak: true)

== How much does thickness matter? <weapon-depth>

The guard, grip and blade turn together but have different thicknesses.
One affine warp applies the same width correction to all three. We froze
the palm motion from @elbow and changed how the weapon is projected.
The visibility model, thresholds and reference images stayed fixed.

*Reconstruction.* Start with a grip and a length mark on one neutral
weapon layer. Scale a sword or axe template from the fitted camera and
a nominal 30 mm handle. Match the projected contours in both directions,
adjusting the dimensions of each part. Rotate the fitted sections with
the moving palm and draw the nearest visible triangle at each sample.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto),
  [Estimated poses], [Layers], [Affine], [Start], [Fitted], [Misses],
  [Elbow sequence], [960], [60.80%], [65.66%], [73.37%], [14 → 19],
  [Shoulder retry], [480], [63.07%], [68.32%], [76.12%], [24 → 24],
  [Six more designs], [1,440], [65.15%], [69.70%], [78.85%], [72 → 72],
)

Values are mean visible mask IoU. Start selects the better of two
unoptimized solids by neutral silhouette overlap. Misses compare
affine with fitted. The last two rows share 240 body frames. The six
designs repeat the same 12 failed hand poses, accounting for 72 misses.

*Where the gains come from.* On the six additional weapons, fitting
dimensions added 9.15 points over template selection. Flattening the
fitted solid at projection gave only 46.62%. Refitting with zero
thickness gave 54.09%. On 312 nearly edge-on layers, the full solid
improved visible IoU from 62.37% to 80.23% over affine. All six design
averages and all 16 clip averages improved.

*Failure cases.* The elbow sequence improved in all 32 clip averages.
One miss recovered and six layers with less than 1.7% overlap went
to zero. With the later shoulder retry on these same four motions,
affine and solid reached 66.42% and 81.06% with zero misses. Layers
below 10% rose from one to three. On the separate lunge and return
motions, bridging the known shoulder gap gave 79.70% on the six designs
with zero misses. That correction was chosen after seeing the gap.

*Diagnostic.* Using Blender's true target grip and axes gave 93.32%
with the fitted solid on the four earlier motions. The exact relative
rig projection gave 72.95% with affine. Providing actual target artwork
to the visibility model gave 95.69%. These checks isolate sources of
error and require information unavailable during ordinary inference.

*Attaching a known mesh.* We removed placement and scale from the
original Blender geometry and supplied the true palm motion. On six
neutral images, four depth rules all gave 96.29% full mask IoU. Once
the weapons rotated, nearby vertices gave 15.50%, dense surface samples
77.01% and the thickest interval through the grip 95.92%. A ray can
cross a sword guard before reaching the handle. Fitting the outline
first raised IoU to 97.57%. Across 960 layers on four other motions,
the revised registration reached 97.88% against 84.48% with dense
samples. Both had zero misses. This diagnostic isolates attachment
accuracy. The quality of neural meshes remains untested. See
`docs/REGISTRATION.md`.

*Limits.* The category priors reflect knowledge of the Blender generator.
The fitter uses precise neutral marks, one image and a compatible rig.
The scores cover silhouettes only. Unseen surface colors are estimated
from nearby opaque pixels. See `docs/DEPTH.md` for the protocol and
per-design results.

#pagebreak(weak: true)

== Can one reference correct a distorted mesh? <proportion-study>

A weapon compressed along the camera axis can still match the original
image exactly. On the first six examples, reducing camera depth to 60%
left neutral IoU at 98.29%. When the weapons turned, full mask IoU fell
from 97.57% to 28.79% with the previous registration.

*Geometric assumption.* The broad face of a blade and its sides often
meet at right angles. Depth compression changes the angle between their
normals. We estimated the depth scale that restores perpendicularity,
aligned the dominant face to the palm plane and fitted length, width and
thickness to the neutral silhouette. The approach requires evidence of
a broad face and relies on a known attachment convention.

*Controlled distortions.* Each row uses the same 2,880 synthetic layers
with true palm motion. Scores measure full silhouettes before occlusion.
The middle column of scores constrains the face orientation and fits
dimensions. The last column also estimates hidden depth compression.

#tbl(
  columns: (1fr, auto, auto, auto),
  [Change to original mesh], [Previous], [Face constraint], [Depth correction],
  [None], [97.88%], [98.07%], [98.07%],
  [Rotate 4°, −6°, 5°], [97.60%], [96.84%], [96.86%],
  [Double thickness], [35.46%], [98.02%], [98.02%],
  [Add 35% width], [38.72%], [98.07%], [98.07%],
  [Camera depth at 60%], [28.35%], [76.03%], [98.07%],
  [Bend tip sideways], [78.02%], [90.48%], [90.48%],
)

*Failure case.* Three rotations of the double crescent axe gave poor
neutral fits. After inspecting those errors we retained the earlier fit
whenever the correction lost more than two points on the neutral image.
This raised the rotation score to 98.05%. A second rotation triggered
no rejections. This exploratory rule cannot detect hidden depth errors.

*Predicted motion and visibility.* We rebuilt all eight designs on an
oblique voxel grid and smoothed their surfaces. We reused the same
estimated shoulder tracks and visibility model for three bodies, two
views and two motions. The table covers 1,440 layers and uses the
correction without the rejection rule.

#tbl(
  columns: (1fr, auto, auto, auto),
  [Method], [Visible IoU], [Below 10%], [Misses],
  [Affine], [64.88%], [73], [72],
  [Rebuilt mesh, previous registration], [72.97%], [73], [72],
  [Existing parametric fit], [78.38%], [73], [72],
  [Rebuilt mesh, corrected proportions], [78.90%], [73], [72],
)

Compared with the parametric fitter, 793 layers improved and 575 lost
overlap. The original geometry guided the rebuilt meshes. Even with
that advantage the gain was only 0.52 points. The existing fitter remains
the default. No neural mesh was evaluated. See `docs/PROPORTIONS.md`.

#pagebreak(weak: true)

== Recovering direction after a missed grip <joint-refit>

The 72 misses in the mesh comparison came from just nine poses. Three
bodies lost the left-view lunge for three frames. Each pose carried
eight weapons. Switching mesh representations preserved the error.

*Starting pose.* The shoulder search accepted retries at frames 5 and 9.
Interpolate the shoulder and elbow angles between them, keep the wrist
angle at each frame and refine the arm. Keep this proposal only when
the clip's outline cost improves. Starting from this path, fit all ten
joint parameters together across time with a decreasing acceleration
penalty. The camera, proportions and bone lengths remain fixed.

*Same equipment and visibility.* We replayed the previous 1,440
layers. The last column isolates the 72 original misses on rebuilt
meshes. The wrist multiplier sets the penalty for changes in wrist
velocity relative to the other joints.

#tbl(
  columns: (1fr, auto, auto, auto),
  [Pass], [Parametric], [Rebuilt], [On the 72],
  [Shoulder retries], [78.38%], [78.90%], [0.00%],
  [Gap correction], [79.48%], [80.00%], [31.06%],
  [Whole body, wrist ×0.2], [86.92%], [87.43%], [88.87%],
  [Whole body, wrist ×20], [87.57%], [88.24%], [87.82%],
)

*Why the two steps matter.* A separate replay of six designs on four
bodies had 12 failed poses. With no interpolation, 24 additional steps
of whole-body fitting missed all 72 of those layers. The gap correction
alone recovered overlap, but the grip still missed by 0.98 px and the
axis endpoint by 14.25 px on average. Subsequent refinement with wrist
multiplier 0.2 reduced those errors to 0.07 px and 0.35 px.

*Does the whole body have to move?* At wrist multiplier 1 the arm
alone reached 88.53% across the six designs. The full refit reached
88.62%. On two new motions with independent wrist timing, the arm
alone reached 88.16% and the full refit reached 87.79%, up from
73.93% before refinement. The large gains came from revisiting the
arm trajectory. Allowing the other joints to move had a smaller,
inconsistent effect.

*Where the method fails.* On older dip, reach and rise clips, the
light wrist penalty introduced 11 layers below 10% IoU. Raising the
multiplier to 20 after inspecting one failure eliminated these cases.
That setting also suppressed real motion on the new far-view circle,
where direction error rose from 0.75° to 8.18°. The new clips used
one synthetic body, two cameras and two weapons. None contained a
qualifying gap. These results leave the gap rule exploratory.
See `docs/JOINT_REFIT.md` for the matched controls and limitations.

#pagebreak(weak: true)

== Does the silhouette show the wrist turning? <adaptive-wrist>

*Controlled rotation.* In the previous rising motion we held six
poses fixed and rotated only the wrist. For frame 7, all nine rotations
from −0.4 to +0.4 radians produced identical body alpha. At the two
extremes the projected sword directions differed by 34.49° and the
full sword masks overlapped at just 10.52% IoU.

*Measuring ambiguity.* At each initial pose, estimate how much wrist
rotation moves the outline. Discount movement that other joints could
also explain. The table compares this remaining sensitivity with the
number of pixels that changed between the two extreme rolls.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto, auto),
  [Rising motion, frame], [5], [6], [7], [8], [9], [10],
  [Changed alpha pixels], [92], [36], [0], [7], [60], [91],
  [Estimated sensitivity], [588.7], [38.4], [0.0], [1.3], [32.2], [464.8],
)

Across 144 saved clips, 676 of the 2,160 frame positions had sensitivity
below 100. Their mean direction error with the middle wrist penalty was
2.24° versus 0.30° elsewhere. The threshold was chosen after inspecting
the rising motion and depends on resolution and sampling.

*New test.* Two new body profiles performed a gradual turn and a sharp
wrist flick with otherwise identical joint motion. Two views, two designs
and 15 frames per clip gave 240 layers. All methods kept the same
body calibration, renderer and visibility model. None missed a layer.

#tbl(
  columns: (1fr, auto, auto, auto, auto),
  [Wrist constraint], [Glide], [Flick], [All], [Direction error],
  [Fixed acceleration penalty], [80.47%], [71.25%], [75.86%], [1.98°],
  [Increase where sensitivity is low], [83.72%], [70.36%], [77.04%], [2.11°],
  [Same total spread evenly], [86.70%], [69.83%], [78.26%], [1.96°],
  [Add local jerk penalty], [84.25%], [71.12%], [77.69%], [1.85°],
)

*Interpretation.* Low sensitivity warns of an unreliable angle.
It cannot distinguish a hidden reversal from a steady turn. In the
primary comparison four clip means improved and four worsened.
A penalty on changes in acceleration preserved more of the flick
and gave the lowest direction error. Differences here depend on
only two motions with shared arm paths. The original default stays
in place. See `docs/ADAPTIVE_WRIST.md` for the controls and replays.

#pagebreak(weak: true)

== Can later frames reveal a hidden wrist turn? <wrist-paths>

*Identical inputs.* In 27 of 48 pairs of synthetic clips, the wrist
started turning in different directions while the body alpha remained
identical. We scored each frame from the first different wrist angle
until the first different mask, excluding that mask. Both exits and two
designs gave 264 layers. Any predictor with only the common reference
and observed prefix must give the same answer for both exits.
Its mean direction error is at least half the separation of the two
true directions, averaging 4.08° across these pairs.

*Delayed choice.* Find an arm reversal from fitted joint angles.
Fit two simple wrist motions using frames with high sensitivity on
both sides of the reversal. A sinusoid with a free offset models
a smooth path. Reflecting time around the arm turn models retracing
the incoming movement. Use the closer fit to fill weak frames between
reliable observations. Decline the update if the fit is poor.

#tbl(
  columns: (1fr, auto, auto, auto),
  [Hidden frames only], [Visible IoU], [Direction error], [Axis endpoint],
  [Previous jerk fit], [53.73%], [2.39°], [5.06 px],
  [Select one wrist path], [52.97%], [2.87°], [5.79 px],
  [Halfway toward neutral roll], [54.90%], [2.18°], [4.57 px],
  [Halfway toward selected path], [61.07%], [1.20°], [2.63 px],
  [Blend with opposite future], [30.91%], [8.77°], [17.58 px],
)

The previous solver already beat the limit for a predictor that sees
only the common prefix. Swapping the later frames made both estimates
worse. We added the blend after investigating the errors of the
selector on these clips. On all hook and sweep frames, mean IoU
improved from 65.17% to 66.46%. On lunge and return with the first
two designs, it fell from 88.24% to 87.71%.

*New motion.* One new body performed the same arm turn with three
different wrist paths. Two views, two weapons and 15 frames gave
180 layers. The original selector improved overlap from 78.29% to
79.00%. The blend reached 79.81%. Continuing wrist turns improved
from 81.34% to 86.40% while immediate reversals fell from 77.18%
to 76.67%. Both delayed turns kept their original estimates.
The blend remains optional. See `docs/WRIST_PATHS.md`.

#pagebreak(weak: true)

== Does a smaller swing make a better wrist path? <wrist-consensus>

*Hypothesis.* A wave can fit the visible wrist well and still make
an exaggerated excursion during occlusion. We compared two changes
to the blend in @wrist-paths. Ridge regression penalizes large offsets
and amplitudes when fitting the smooth and reflected waves. The
cautious rule skips gaps shorter than three frames and halves the
update for smooth choices. The guarded rule combines both changes.
The original path choice controls the weight. All variants start from
the same jerk fit and change only wrist roll.

*New motion.* We chose the rules after exploring older clips, then
fixed them before scoring a new 17-frame arc with two wrist exits.
Two bodies, two cameras and two designs gave 272 layers. We measured
mean visible IoU and projected direction error. The planned comparison
was guarded against blend. The two intermediate rows isolate the changes.

#tbl(
  columns: (1fr, auto, auto, auto, auto),
  [Estimate], [Continues], [Reverses], [All layers], [Direction],
  [Jerk], [86.12%], [77.68%], [81.90%], [0.984°],
  [Blend], [88.97%], [80.17%], [84.57%], [0.701°],
  [Ridge], [88.96%], [82.92%], [85.94%], [0.497°],
  [Cautious], [87.72%], [80.99%], [84.36%], [0.659°],
  [Guarded], [87.71%], [82.34%], [85.02%], [0.556°],
)

Guarded improved 58 layers and lost 29. Ridge alone had the best mean,
with endpoint error falling from 1.455 to 1.058 px. Every method had
zero misses and zero layers below 10%. On the second body's oblique
reversal, ridge improved IoU from 72.60% to 82.49%. On the remaining
seven clips, blend scored 86.28%, ridge 86.43% and guarded 85.72%.
Repeating both renders reproduced the scores. The shared arm motion
limits what we can infer about independent animations.

*Replay.* Over 5,760 earlier layers, mean IoU rose from 76.98% for
blend to 77.06% for ridge and 77.25% for guarded. On the 264 ambiguous
layers those means were 61.07%, 60.86% and 60.80%. On the six clips
previously used to confirm the blend, guarded improved immediate
reversals from 76.67% to 77.33% but continuing turns fell from 86.40%
to 84.55%. The new options remain experimental.

*Failure analysis.* On one hook reversal the smooth wave made half
a cycle with 30.44° amplitude. Penalizing the amplitude selected a
9.75° wave making 1.875 cycles. Strong-frame residuals were 0.816°
and 0.926°, but the two paths predicted +16.23° and −14.60° at a
turn where the true roll was zero. Two frames earlier, longsword
overlap fell from 76.10% for blend to 27.29% for ridge.

The original skeleton fit was within 0.025° at the turn. Its partial
outline fell below the sensitivity cutoff. Including that fitted
observation in a reflected wave improved overlap at the turn from
54.94% to 70.79%, yet the mean over the seven weak frames fell from
60.49% to 55.97%. This is a diagnostic on a selected failure.
See `docs/WRIST_CONSENSUS.md` for the individual controls.

#pagebreak(weak: true)

== Which equipment benefits from geometry? <equipment-followup>

*Garments.* We supplied 16 projected landmarks on the neutral body
and estimated their motion by matching the body outlines in both
directions. Nearby bones carry each garment pixel. The combined
method averages the warped reference and the existing image-only
U-Net output in premultiplied RGBA. The new input is a marked
reference. No target joints enter the fit.

#tbl(
  columns: (1fr, auto, auto, auto, auto),
  [Visible IoU], [Copy], [Skeleton], [U-Net], [Combined],
  [Boots], [53.00%], [69.77%], [73.63%], [75.87%],
  [Hats], [49.26%], [74.35%], [73.13%], [75.03%],
  [Jackets], [68.59%], [77.96%], [81.95%], [82.44%],
  [Pants], [79.45%], [87.63%], [87.95%], [88.92%],
  [All 288 layers], [62.57%], [77.43%], [79.17%], [80.57%],
  [New body and designs, 48 layers], [63.88%], [77.08%], [78.05%], [79.45%],
)

The expanded clothing replay uses two bodies, two cameras and six
poses. The last row uses the U-Net training split. Relative to the
U-Net alone, the combination gained on 199 layers and lost on 89.
Boundary F1 rose from 55.95% to 59.93%. Replacing the fitted garment
with the static reference in the same average scored 67.25% IoU.
Supplying true target joints to the warp raised boot overlap from
69.77% to 78.08%. Foot placement remains a useful research target.

*Pixel-art helmets.* Integer translation by matching the top of the
body reached 100% IoU on 84 LPC walk layers. Static copying already
scored 94.03%. On 72 Mana World layers across four actions, copying
scored 73.75%, matching alpha 76.05% and matching color and alpha
82.99%. We added color after seeing the alpha results. These repeated
drawings assess placement with an aligned reference for each facing.

*Reconstruction on Iris.* TripoSR produced all six meshes. At the same
true weapon poses over 180 layers, full mask IoU was 13.30% for the
initial registration, 20.57% with face alignment and 92.97% for the
parametric model. None of 24 axis rotations improved neutral overlap.
Removing palm-normal thickness while preserving the original projection
raised moving IoU to 57.24%. The original and flat versions both scored
86.15% on the reference. The reference alone concealed the depth error.

*Wrist acceleration.* Penalizing second differences of the fitted wave
raised IoU on the seven-frame hook failure from 30.53% to 56.83% but
lowered it on the 264 ambiguous layers from 60.86% to 58.60%. On 360
new layers, jerk reached 77.39%, the prior blend 76.12%, acceleration
76.11% and a selective update 76.07%. We retained the original options.
See `docs/EQUIPMENT_FOLLOWUP.md` for the protocols and reports.

#pagebreak(weak: true)

== What happens when boots change sides? <boot-fit>

*Location and shape.* On the original 72 boot layers, replacing only
the estimated ankles with the true positions raised projection IoU
from 69.77% to 76.27%. Replacing only the toes gave 70.13%. We trained
a kernel ridge regression on 152 leg examples from the original
training bodies. It corrects knees and ankles from local body outlines
and estimated motion. Mean ankle error fell from 1.145 to 0.556 pixels
at 96 × 96. Correcting joints alone scored 73.51%, projecting the boots
separately scored 73.79% and combining the two scored 77.60%.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto),
  [Visible IoU], [Old blend], [U-Net], [Corrected], [New blend], [Routed],
  [Replay, 72 layers], [75.87%], [73.63%], [77.60%], [79.28%], [77.60%],
  [New poses, 108], [60.28%], [61.26%], [66.91%], [65.60%], [70.04%],
  [Mirror check, 24], [56.23%], [53.39%], [57.71%], [57.62%], [59.63%],
  [Paired steps, 72], [43.40%], [52.79%], [45.78%], [49.74%], [57.86%],
  [Camera test, 192], [59.49%], [52.71%], [57.55%], [59.03%], [57.85%],
)

The blends average the original or corrected projection with the
U-Net. The 108-layer experiment tested the new blend against the old
one. It gained on 79 layers and lost on 29. We then saw an important
difference. When the true ankles kept their horizontal order, the
corrected projection beat the U-Net 73.80% to 61.54%. When they
exchanged sides, it lost 42.79% to 60.26%.

*Switching methods.* We chose the U-Net when either of two estimates,
with and without camera reflection, reversed ankle order or reduced
horizontal spacing to a quarter of its reference value or less. We
used the corrected projection elsewhere. The first three routing
scores are retrospective. We fixed the rule before the last two tests.

On paired steps, it found all 12 crossings in 24 frames with no
false alarms. Relative to the old blend, 67 layers improved and five
worsened. Layers below 10% fell from four to zero. Both had zero
misses. Boundary F1 rose from 33.39% to 42.04%.

*Camera sensitivity.* At 20° and 70° either side of the front, the
same rule found only two of 14 crossings in 64 frames. On the right
at 70° it scored 46.93% against 59.26% for the U-Net. Even supplying
true order to the switch across all four views gives only 59.45%,
essentially equal to the old blend. Keep switching optional. Each
frame contributes three familiar boot designs. All tests are
synthetic. See `docs/BOOT_FIT.md` for the protocols and reports.

#pagebreak(weak: true)

== Does looking ahead keep the feet on the right legs? <leg-track>

We exported a generic neutral MakeHuman leg and mirrored it. Eight
neutral landmarks estimate the orthographic view and adjust the
projected joints. For each leg we rendered 685 bends, retained 48
plus rest and compared the 2,401 paired silhouettes with each bare
body. We kept alternatives for either ankle order. A dynamic program
penalized angular acceleration over the whole clip. The independent
fit used the same candidates without a motion penalty.

#tbl(
  columns: (1fr, auto, auto, auto, auto),
  [Visible IoU], [Old blend], [Fixed order], [Free order], [Tracked],
  [Camera replay, 192 layers], [59.49%], [68.89%], [74.30%], [74.20%],
  [New walk, 288 layers], [51.33%], [56.22%], [61.78%], [62.20%],
)

*Tracking.* The three 3D columns use the same boot projection. On
the new walk, tracking improved 22 layers, hurt 20 and tied 246
relative to independent fitting. It corrected two missed crossings
and one false alarm in 96 body frames. Mean ankle error fell from
1.408 to 0.352 pixels. Error in ankle displacement fell from 1.652
to 0.496 pixels per frame, retaining anatomical labels. On the replay
both methods identified all 14 crossings and ankle error was almost
unchanged. A pair of boots can cover the right pixels even if the
ankles trade identities.

*Revealing the other boot.* In a near side view the reference can
contain far fewer boot pixels than a stride. We let both legs reuse
pixels supported by the corresponding region of the opposite boot.
When ankle spacing is at most the projected foot length, we also
rotate shin and foot separately. The walking views at 84° motivated
this rule. All 144 layers there improved, while the 144 at 42° were
unchanged. Overall walk IoU reached 71.71%.

*Fresh test.* We fixed the transfer rule, then tested a knee lift on
two new bodies at four new angles. Each view has ten frames and
three familiar designs. Using identical tracked joints on 240 layers,
sharing pixels raised IoU from 73.18% to 79.35%. Rotation raised
it to 79.45%. At 88°, the view with the most overlap, the corresponding
scores were 59.69%, 73.99% and 74.01%.

Against the old blend at 71.49%, the final method gained on 212 layers
and lost on 28. Boundary F1 rose from 53.43% to 70.69%. The same
transfer without tracking scored 79.47%. These clips have stationary
hips, fixed cameras and forward and backward bending. They test
synthetic pose transfer with similar left and right boots. See
`docs/LEG_TRACK.md` for the motion measures and limitations.

#pagebreak(weak: true)

== What if the hips move or the character turns? <moving-legs>

The previous leg model could bend the knees and lift a foot but could
barely move it sideways in a front view. We added an aligned neutral
body image. A patch around the waist estimates translation with a
vertical constraint from the crown. After aligning the target to the
neutral hips, we allow the thigh to swing sideways. The temporal
solver chooses a path and a final local search refines the angles.
Every column uses the same overlapping boot transfer.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto),
  [Visible IoU], [Fixed hips], [Translated], [Lateral], [Refined], [True joints],
  [Development, 72 layers], [51.99%], [58.95%], [76.10%], [79.40%], [86.72%],
  [Diagonal travel, 180], [40.72%], [50.51%], [73.97%], [75.49%], [81.45%],
  [Stationary replay, 288], [71.71%], [71.76%], [71.93%], [73.22%], [75.14%],
  [No turn, 48], [68.64%], [73.67%], [76.88%], [77.17%], [78.71%],
  [Same steps with turn, 48], [62.18%], [65.58%], [67.52%], [69.21%], [72.57%],
)

*Diagonal travel.* The new sequence uses two bodies, ten poses and
three views. In the front view the fixed model scored just 6.53%.
Following the hips gave 16.69%. Changing the ranking of individual
leg poses gave 18.04%. Adding lateral motion reached 73.34%, then
refinement reached 75.73%. At 80° the gain from the fixed to the
final version was smaller, from 67.57% to 75.13%.

Across all 180 layers, 171 improved and nine declined. The worst loss
was 12.66 points. Complete misses fell from 38 to zero and layers
below 10% from 45 to zero. Boundary F1 rose from 31.84% to 64.33%.
Mean ankle error fell from 8.635 to 0.727 pixels. On the stationary
replay, ankle error rose slightly from 0.352 to 0.374 pixels.

*Turning.* Adding up to 34° of body rotation to the same steps reduced
IoU by 7.96 points even after refinement. We supplied two additional
neutral views, each with a bare body, landmarks and equipment art.
The best match to the aligned upper body gave 74.69%. The control
without rotation kept its original view throughout.

We tested the same selection rule on a new body turning the opposite
way. Visible IoU rose from 63.99% to 76.02% across 54 layers.
There were 43 gains, two losses and nine ties. These are 18 body
frames from nine poses. All tests use a fixed camera, synthetic
bodies and three familiar boot designs. The effect of changing
reference on flicker remains unmeasured. See `docs/MOVING_LEGS.md`.

#pagebreak(weak: true)

== How far can one boot drawing turn? <boot-turn>

We matched a generic upper body to bare silhouettes at 25 rotations,
penalizing abrupt changes of angular velocity. We rotated the hips
and fitted both legs together. A surface around each foot and shin
approximated the height, thickness and spacing of the boots in the
neutral drawing. Its projected motion told us where to sample that
drawing. Near profile we also extended the closest visible colors
into newly exposed parts of the surface.

#tbl(
  columns: (1fr, auto, auto, auto, auto, auto),
  [Visible IoU], [Moving], [New pose], [Surface], [Blend], [Three views],
  [No turn, 48], [77.17%], [77.17%], [77.17%], [77.17%], [77.17%],
  [Turn, 48], [69.21%], [70.80%], [72.09%], [75.01%], [74.69%],
  [Reverse, 54], [63.99%], [67.70%], [73.97%], [73.46%], [76.02%],
  [Development, 180], [66.66%], [67.62%], [67.52%], [70.71%], [73.47%],
  [Confirmation, 216], [66.36%], [64.86%], [67.49%], [70.67%], [73.16%],
)

*Choosing the blend.* The second column of scores keeps the moving
fitter's warp but changes the pose solver. Surface uses the new poses
and transfers the drawing with the mesh. On 180 layers it improved
IoU by less than a point and increased frame difference error. We
used that clip to choose 60% Surface and 40% Moving in premultiplied
RGBA. Both see the same single reference.

*Fresh turn.* We fixed the blend and reversed the turn on two new
bodies at three camera angles. Twelve steps gave 72 frames with
three familiar designs each. The blend improved 161 layers over
Moving and lost on 55. The worst loss was 30.50 points. Soft IoU
rose from 66.37% to 68.24% and exact boundary F1 from 51.83% to
56.46%. Error in consecutive alpha differences, normalized by
foreground mass, fell from 0.663 to 0.621. Centroid acceleration
error barely changed. Three supplied views still gave better overall
overlap and alpha differences. No artist rated these sequences.

*Which foot?* At left 76° the blend gained 5.96 points even though
the new solver exchanged the feet in four frames. Mean labeled
ankle and toe error in that view rose from 0.85 to 2.74 pixels.
Allowing the evaluator to swap the labels reduced it to 0.68.

We tested choosing the assignment that minimizes projected foot
acceleration across the clip. This fixed the four exchanges but
introduced six others. Requiring agreement with the moving fitter
prevented that failure. On a fresh 96 frames from 12 steps, two
bodies and four cameras, acceleration alone improved 13 frames
and worsened none. Mean error fell from 3.33 to 0.52 pixels.
Requiring agreement gave 1.61 because both fitters made the same
five errors in one profile. These are separate joint diagnostics.
Neither alters the rendered images. See `docs/BOOT_TURN.md`.

#pagebreak(weak: true)

== Does each boot follow the correct leg? <leg-identity>

We colored one boot red and the other blue in Blender before
posing the character. The fitter used bare silhouettes and the
neutral boot alpha. We held the predicted boot outline fixed and
labeled the visible pixels from the closest shins and feet using
the existing skinning weights. Side IoU sums the intersections
across the two anatomical classes and divides by the sum of their
unions per layer. An exchange costs both a miss and a spill.

*Tracking.* At each frame we may exchange both knees, ankles
and toes as a group. We minimize summed squared accelerations
of these joints plus four times squared projected hip separation
on each exchanged frame. On 278 replay frames this reduced labeled
foot error from 1.818 to 0.669 pixels. We chose the penalty on
these replays. On the first 280 new frames foot error fell only
from 2.575 to 2.433 and side IoU fell from 59.83% to 58.69%.

*Failure cases.* At the end of one crossing the solver made a
wrong exchange in the last frame for both bodies. We added an
endpoint check requiring the neighboring frame to agree. On a
different motion with a stop and reversal, a camera at left 88°
produced entirely reversed tracks for both bodies before the
endpoint check. Side IoU was below 1% on both clips. Exchanging
all the labels preserves the acceleration cost exactly.

*Follow-up.* We fixed the methods and tested a longer stride and
a sustained knee lift. Each had 12 poses, two bodies and five views.
The 240 body frames each supplied three familiar boot designs.

#tbl(
  columns: (1fr, auto, auto, auto, auto),
  [Projected error], [Foot, px], [Knee, px], [Foot over 4 px], [Side IoU],
  [Turning solver], [1.205], [0.979], [13], [61.41%],
  [Feet only, acceleration], [0.774], [0.979], [5], [63.11%],
  [Whole legs with hip cost], [0.709], [0.738], [3], [63.67%],
  [With endpoint check], [0.795], [0.755], [5], [63.12%],
)

The endpoint check blocked two useful corrections. With it, eight
frames improved and 232 stayed unchanged. Side IoU rose on 24 layers
and tied on 696. Pair IoU remained 71.48%. We also tried orienting
the tracks by mean hip and knee heights, or by identifying one
left ankle when the projected ankles were farthest apart. Neither
changed the guarded result on these two motions.

*Injected reversals.* We deliberately reversed every lower-leg
label on the stride. Excluding the annotation frame from each clip,
mean foot error was 16.13 pixels. The height cue gave 4.31. One
simulated correct left ankle gave 0.59. Giving the wrong ankle on
the original stride raised error from 0.77 to 16.32. This measures
sensitivity to one label. We have no artist annotations. See
`docs/LEG_IDENTITY.md`.

#pagebreak(weak: true)

== Can lighting identify the nearer leg? <leg-shading>

We tested two decisions separately. A whole track can carry the
wrong anatomical label. Even when both labels are right, the
fitter can assign overlapping pixels to the wrong boot.

*Shading.* In a downward view, the hip lower on the canvas is
usually nearer. We sampled corresponding positions along the
thighs and shins of the bare target, keeping pairs between two
and nine pixels apart. In near profile, if the presumed nearer
leg averaged more than five intensity levels darker, we reversed
both paths before checking their endpoints. We repeated this with
a lower key light on the opposite side and weaker fill and rim
lights. We held alpha and projected geometry fixed.

*Overlap.* We previously gave a pixel to the leg with more than
half the weight from the shins and feet. We let the nearer leg
take priority with a quarter of that weight when the vertical hip
difference reaches 4% of projected hip separation. Each method
uses the same predicted foreground and the same colored target.

#tbl(
  columns: (1fr, auto, auto, auto, auto),
  [Side IoU], [Guarded], [Shading], [Overlap], [Both],
  [Four replays, 1,560 layers], [61.30%], [64.41%], [63.63%], [66.69%],
  [Shadow, 360 layers], [62.61%], [62.61%], [65.38%], [65.38%],
  [Glare, 360 layers], [65.35%], [65.35%], [66.87%], [66.87%],
  [Two new motions, 720], [63.98%], [63.98%], [66.13%], [66.13%],
)

*New motions.* Each had 12 poses, two bodies and five camera
views. We reused three boot designs per frame. Overlap alone
improved 150 layers and worsened 42. The other 528 tied.
Wrong-side pixels fell from 6,569 to 4,268 out of 115,667 shared
foreground pixels. Pair IoU stayed at 69.92%. Shading changed no
tracks under either light. On the four development replays it
fixed both reversals at left 88°, matching the earlier height cue.

*Injected errors.* Exchanging all lower-leg labels on the new
motions raised guarded foot error to 17.87 pixels after excluding
one annotation frame per clip. The hip and knee height cue gave
6.30, shading gave 8.68 and relit shading gave 10.71. One simulated
left ankle gave 0.82. Shading was sensitive to the lights here.

*Largest loss.* All three worst losses came from a single frame
at left 39°. The right toe missed by 5.12 pixels. On the mid boots,
wrong-side pixels rose from 17 to 45. Replacing just that toe with
its true position reduced the count to 29. Replacing its ankle as
well restored 17. This diagnosis used labels after scoring.
See `docs/LEG_SHADING.md` for the offline frame viewer.

#pagebreak(weak: true)

== Which foot poses survive fitting? <foot-refinement>

The right toe failure in @leg-shading came from a leg bent at the
wrong angles. A plausible right leg appeared in the tenth coarse
pair. Choosing one trajectory before fine adjustment discarded it.
Giving the fitted foot another 24° of pitch in either direction
left the toe error at 5.12 pixels. Refining several bends reduced
it to 0.05 pixels. On the mid boots, pair IoU rose from 83.59% to
88.94% and wrong-side pixels fell from 45 to 18.

*Method.* We keep the original yaw and translation and project each
leg directly into the target image. We score unions of the two leg
silhouettes, refine six distinct poses per leg, then three at higher
sampling resolution. Independent chooses the best pair per frame.
Refined keeps 24 pairs and penalizes angular acceleration across the
clip. Both retain the original turn estimate, boot transfer and
guarded anatomical tracking with overlap. Foot error averages both
ankles and both big-toe bases in pixels at 96 × 96.

*Ground control.* In 36 of 48 body poses from the two previous
motions, the lowest bare foot was more than 1 cm above or below the
nominal floor. For two new strides we moved the root vertically
until the lowest bare foot touched the floor. We used two bodies,
five cameras and 12 frames per motion, with three cuts of boots.
Views and designs share poses. Floor penalizes the estimated
height of the lower sole, using no contact labels.

#tbl(
  columns: (1fr, auto, auto, auto, auto),
  [240 frames, 720 layers], [Foot px], [Over 4 px], [Pair IoU], [Side IoU],
  [Original with overlap], [0.859], [3], [71.37%], [67.45%],
  [Wider pitch], [0.802], [3], [71.96%], [68.11%],
  [Local adjustment], [0.762], [3], [72.24%], [68.35%],
  [Independent], [0.589], [1], [73.56%], [69.72%],
  [Refined], [0.593], [1], [73.55%], [69.68%],
  [Refined with floor], [0.593], [1], [73.60%], [69.73%],
)

Both IoUs improved with refinement on all 20 new clips. On one
older Shadow frame, however, swapped feet reduced side IoU from
75.26% to zero. A separate probe found that bending the toes by
25° could change the boots while leaving all tracked joints fixed.
The toe landmark lies on the hinge.

*Follow-up.* After inspecting the remaining large miss we tried
seeding difficult frames from adjacent poses. This reduced the miss
from 4.84 to 0.42 pixels. We then froze the methods for a new hop
with 60 frames. Original and Refined gave 0.742 and 0.468 pixels,
with side IoU of 69.67% and 71.70%. The retry gave 0.455 pixels
and 71.65%. No method had a large miss on the hop. The floor penalty
increased error from 0.418 to 0.475 pixels in 25 airborne frames.
See `docs/FOOT_REFINEMENT.md` for the viewer and limitations.

#pagebreak(weak: true)

== How much does a perfect skeleton buy us? <boot-oracle>

We replayed Hop, Planted, Push and Shadow with the refined fitter
from @foot-refinement. All four reproduced the previous foot error,
pair IoU and side IoU. We used Hop for exploration and then fixed
the new depth blend before testing a bank and reversal on another
body. Bank has 12 poses, five views and the same three cuts of boots.
Views and designs share the same underlying motion.

*Interventions.* The frozen model combines a joint warp at 40% and
a surface transfer at 60%. First we supplied Blender landmarks to
the joint warp and moved the shell vertices with their bone
endpoints. This preserves the fitted orientation around each bone.
Next we also supplied yaw, thigh, knee and foot rotations. Finally
we used the actual posed garment vertices to transfer the same
neutral drawing. These controls use privileged inputs. They measure
how this transfer responds to better pose and geometry.

#tbl(
  columns: (1fr, auto, auto),
  [Visible pair IoU], [Replays, 1,260 layers], [Bank, 180 layers],
  [Frozen fitter], [72.89%], [71.86%],
  [Exact 2D joints], [73.97%], [74.44%],
  [Also supply rig angles], [76.21%], [75.72%],
  [Actual garment motion and joints], [77.28%], [77.15%],
  [New depth blend, estimated pose], [77.22%], [78.24%],
)

*Visibility.* Projecting the actual boot triangles alone reached
83.44% IoU on the replays. Hiding the body in Blender while keeping
the pose fixed raised agreement with this projection to 98.02%.
Of the 32.30 extra pixels per layer in the projection, 31.88 lay
behind the body.

*Practical test.* We put the legs and boot shells in a depth buffer
at three samples per pixel axis. During neutral fitting we also
tested shifting both boots by 2 cm towards the toes or heels. We
averaged the resulting visible coverage with the original predicted
alpha, using no target joints. On the replays, adding an extra shell
without either change scored 70.28%, shift alone scored 72.83%,
depth alone scored 73.30% and both scored 77.22%.

All five Bank views improved on average. Side IoU rose from 65.85%
to 71.35%. Of 180 layers, 148 improved in pair IoU and 32 regressed.
On the replays the main gain came from removing excess foreground.
False positives fell from 31.48 to 20.73 pixels per layer, while
misses changed from 26.85 to 26.03. These boots were made from the
same body family as the generic shell. Results on other art and
texture quality remain open. See `docs/BOOT_ORACLE.md` for the
inspection tool and error breakdown.

#pagebreak(weak: true)

== Which boot shape fits the drawing? <boot-shape>

The boots in @boot-oracle were built from the body surface, much
like the fitted shell. We constructed three new meshes from cross
sections with a thick sole and square toe, an upturned point or a
flared cuff. We used Bank for development and replayed the designs
on Planted. We fixed the rule before scoring a fourth design built
from rigid armor plates on Hop. All motions were previously studied.
The five camera views and multiple designs share the same poses.

*Selection.* Fit the previous shell and a second model with a rounded
shoe and shaft per boot. The shoe follows the foot and the shaft
follows the shin. Adjust ten shared parameters on the neutral drawing.
Compare squared alpha errors after depth testing, adding a penalty
for changes to the solids' initial parameters. Keep the winning model
throughout the clip. Both use the same predicted joints and blend
visible coverage equally with the earlier transfer from @foot-refinement.

#tbl(
  columns: (1fr, auto, auto, auto),
  [Visible pair IoU], [Before depth], [Shell], [Selected],
  [Original boots, 720 layers], [74.19%], [78.45%], [78.45%],
  [Bank, 180 new layers], [80.07%], [73.78%], [84.01%],
  [Planted, 360 new layers], [81.09%], [73.57%], [84.61%],
  [Hop, 60 armor layers], [84.17%], [76.24%], [85.68%],
  [All 600 new layers], [81.09%], [73.90%], [84.54%],
)

*Errors.* The selector chose shells for all 60 original references
and solids for all 50 new ones. On the new designs the shell missed
67.09 visible pixels per layer. The earlier transfer missed 39.26
and the selected fit missed 34.18. Against that transfer, 466 layers
improved and 134 regressed. Side IoU rose from 76.27% to 79.48%.
Fitting solids alone on the original designs scored only 71.52%.

*Controls.* Allowing zero lateral offset raised the shell to 75.42%
on the new designs. Adding five shape adjustments reached 81.96%.
Moving the three new Bank designs outward by 4 cm still favored the
selector, 82.68% against 80.55% before depth. With binary 48 by 48
reference masks, six original choices switched and IoU fell from
74.34% with the shell to 74.06% with selection.

The new meshes and solids share rigid foot and shin attachments.
Shape and deformation changed together. Transfer to flexible boots
and artist drawings remains open. See `docs/BOOT_SHAPE.md`.

#pagebreak(weak: true)

== Does knowing the ankle binding help? <boot-binding>

The shape study in @boot-shape changed both the mesh and the way
it followed the body. We rendered each of the four designs with
three bindings on Bank, Planted and Hop. The rigid construction
attaches the shoe to the foot and the shaft to the shin. The
flexible versions blend the two bone transforms over an 8 cm or
24 cm band for a 40 cm shin. Each triple shares the mesh, pose,
camera and lighting. The 960 triples include repeated views and
poses. The earlier 600 rigid layers are a subset.

*Can we identify the binding?* All 80 neutral alpha images
were identical across bindings. The fitter sees a single
neutral silhouette and bare motion for each triple. We fit the
same rounded solids once and vary only the vertex weights used for
depth coverage. Both the estimated skeleton and the earlier
transfer in the 50/50 blend stay fixed.

#tbl(
  columns: (1fr, auto, auto, auto),
  [Visible pair IoU], [Rigid fit], [Narrow fit], [Broad fit],
  [Rigid targets], [84.662%], [84.696%], [84.695%],
  [Narrow targets], [84.650%], [84.695%], [84.712%],
  [Broad targets], [84.566%], [84.632%], [84.734%],
)

*Value of the label.* Supplying the binding gave 84.697% IoU on 2,880
layers, compared with 84.626% for the rigid fit and 84.714% for
fixed broad flex. On flexible layers 680 improved, 323 regressed
and 917 tied. Of the rigid fit's 51.37 pixel errors per layer,
96.35% were errors against all three targets. Picking the best
candidate with hindsight for each design and camera clip gave
84.746%. Permitting a separate choice per binding gave 84.757%.

*Second reference.* Choose the frame with the most disagreement
among the three predicted masks. Use its rendered target to pick
a binding. On the other 11 frames this scored 84.672%, compared with 84.690% for
fixed broad flex. This tests only selection among three bindings.

*Stress test.* A separate sweep on another body held the rest of
the pose fixed. At zero pitch all three binary silhouettes agreed.
At peak pitch broad flex moved 13.21 pixels per layer relative to
rigid. Across all 432 layers, supplying the binding raised IoU
from 85.08% to 85.16%. Always using narrow flex gave 85.19%.

The pose search starts at zero pitch and can move only 6°, 6°,
9° and 4° through its refinements. All six instances of +45°
stopped at +25°. Retrying saturated feet up to 50° using the bare
silhouette raised rigid IoU to 85.91% on this sweep. Giving just
the true pitch to the depth pass gave 85.49%. On the main motions
the retry changed only three foot estimates out of 480. Mean pitch
error increased from 6.36° to 6.44°. The sweep informed the retry
and fresh motions are needed to validate it.

These synthetic bindings omit material mechanics. See
`docs/BOOT_BINDING.md` for the viewer, controls and limitations.

#pagebreak(weak: true)

== Which part of the boot projection needs work? <boot-projection>

On the 960 rigid layers from @boot-binding we replaced four
estimates in all 16 combinations. The mesh supplies actual
ankle-relative vertices, faces and rigid assignments. Camera
calibration sets orientation and scale for the local boot offsets.
Rotation includes body turn and the two bone orientations per leg.
Placement sets both ankle positions and their relative depth,
translating the estimated occluding legs with them. We froze the
earlier transfer in the equal blend with depth coverage.

#tbl(
  columns: (1fr, auto, auto),
  [Supplied Blender inputs], [Blended pair IoU], [Depth mask alone],
  [None], [84.66%], [83.81%],
  [Camera], [84.82%], [83.82%],
  [Rotation], [84.28%], [82.59%],
  [Ankle placement], [84.92%], [83.72%],
  [Rotation and placement], [86.49%], [85.55%],
  [Neutral mesh], [88.08%], [88.35%],
  [Neutral mesh and camera], [88.85%], [89.41%],
  [All four], [93.66%], [97.28%],
)

*Interactions.* Averaging incremental gains over all 24 replacement
orders attributed 4.91 points to the mesh, 1.90 to ankle placement,
1.50 to rotation and 0.68 to camera calibration. With all four
supplied the largest projected coordinate error was below 0.000011
pixels. Occlusion still used estimated legs.

*Automatic test.* We kept the neutral selector and refined the
rounded solids with three finer passes. Each foot could shift by
0.65 pixels per axis and change pitch by 7°. We scored all 729
pairs against each bare frame, penalizing larger changes. This
raised replay IoU from 84.66% to 85.62%. We fixed the method before
scoring a new lunge, body and riding boot alongside four earlier
designs. All 25 new references selected solids.

On the 300 lunge layers the previous selector gave 83.79%, finer
dimensions alone 83.98%, ankle search alone 85.11% and both 85.38%.
Also adjusting camera settings gave 85.08%. The fixed-camera
version improved 230 layers, lost 65 and tied five. Misses fell
from 37.36 to 34.28 pixels per layer. Five views share 12 poses.
Texture stability and artist drawings remain open. See
`docs/BOOT_PROJECTION.md` for the viewer and full results.

#pagebreak(weak: true)

== Implications for the manuscript

The evidence supports separate claims about representation, motion
reuse, sparse correction, and learned automatic placement. The
representation is an aligned equipment-only RGBA sheet over a
fixed base animation. Same-action reuse worked substantially
better than cross-action reuse on the Mana World chop. Sparse
corrections could improve approved cels, while propagation could
hurt unmarked cels. The learned rankers and corrections did not
beat the same-action donor when validated across held-out actions.

Report the 45.26% automatic chop fit, 59.52% local best-candidate
IoU, and 83.18% wider target-guided search separately. For the
72-frame Blender regression set, distinguish 51.80% best-candidate
unoccluded overlap from 31.15% visible IoU for the validation-selected
automatic axis model. The latter is a 0.48 percentage-point gain
over the existing fitter before rounding. The hybrid reached
31.48% on those same frames, while validation chose the relative
head overall. The shield result is promising within this sample.

The next confirmatory test should reserve fresh bodies, motion
families, and multiple item designs per category before selecting
an axis policy. Use the same candidate budget and renderer to
compare explicit angle hypotheses around the predicted grip, and
measure candidate coverage separately from selection. Keep the
existing chop and Blender frames for regression. The integrated
manuscript is `paper-equipment-fitting.typ`. Reproduction commands
and data requirements are in `docs/PLACEMENT_TRAINING_PLAN.md`.

= What the papers say about the route

== Support for the current direction

Animate Anyone ablates the choice this project also faced. Spatial attention to the
reference beats feature concatenation; CLIP-only features fail to transfer details, partly
because the encoder input is 224 by 224; and ControlNet-style conditioning is unsuitable
for a reference that is not spatially aligned with the target. Sprite Sheet Diffusion
reports the same for its IP-Adapter baseline, which produced only stylistically similar
outputs. This project's own result agrees: the attention-based transfer model beat the
concatenation U-Net by 22% on development and 39% on the reserved test.

== Evidence against a diffusion pipeline now

- *Fidelity.* Sprite Sheet Diffusion, the closest paper, reaches PSNR 18.8 and SSIM 0.655
  on unseen characters. The authors report weak results on props, and a gun disappears
  in one ablation figure. Here the prop is the whole output.
- *Dependence on pretrained weights.* Animate Anyone shows Stable Diffusion weights are
  necessary. Sprite Sheet Diffusion found fine-tuning significantly better than training
  from scratch.
- *Resolution.* LayerDiffuse and ControlNet state that Stable Diffusion encodes 512 by 512
  into a 64 by 64 latent. LaDe compresses by 16. A 64 by 64 frame would become an 8 by 8
  or 4 by 4 latent unless it is upscaled first.
- *No paper does this task.* None outputs an equipment-only RGBA layer conditioned on an
  existing body animation.

#tbl(
  columns: (auto, 1fr),
  [Paper], [Reported scale],
  [Animate Anyone], [5K video clips, 4 A100 GPUs, 768 by 768.],
  [Sprite Sheet Diffusion], [Stage 1 needs more than 30 GB of GPU memory.],
  [LayerDiffuse], [1M transparent image pairs, about 350 A100 hours.],
  [IP-Adapter], [About 10M image-text pairs, 8 V100 GPUs.],
  [LaDe], [11B parameters, 256 H100 GPUs.],
  [ControlNet], [The exception: does not collapse with 1k images on one RTX 3090 Ti.],
)

== Conclusion on the route

For the current benchmark, stay in pixel space with reference attention. For the real
product input, an arbitrary user illustration, the papers do point to a pretrained model:
Stable Diffusion 1.5 with ReferenceNet-style attention, the body as an aligned condition
and LayerDiffuse-style transparency, fine-tuned at an upscaled resolution. That route is
expensive and its fidelity evidence is weak. It should start only after the encoder
round-trip test in the literature review passes.

= Would another network type help?

Medical segmentation networks (the U-Net family, nnU-Net, FasterNet-style backbones) map
one image to a per-pixel label. The baseline is already a U-Net. A better backbone might
sharpen silhouettes slightly, but the observed failures are in transferring a design from
a reference and in having six training families. Speed is not a constraint either: the
model trains in about 40 seconds.

The exception is deformable registration, as in VoxelMorph. The network predicts, for
each target pixel, where to copy from in the reference, plus a visibility mask. With
nearest-neighbour sampling this copies exact reference pixels, so palette and one-pixel
details survive by construction, whereas the current attention model blends colours. Its
limit is that a warp cannot draw parts the reference does not show. This suggestion comes
from general knowledge, not from the ten papers.

= Plan for a large image collection <plan>

The right use depends on what the images are. The plan starts by finding out, then treats
each kind differently.

== Stage 0: inventory before any training

Write an `inventory` command that records, per file: path, SHA-256, size, colour mode,
whether alpha is used, palette size, detected frame grid, source pack and licence. Cluster
near-duplicates and recolours with a perceptual hash. Manually label a random sample of
about 200 files into the four kinds below to estimate proportions. Record rights now,
because the models are meant to serve a public website.

#tbl(
  columns: (auto, 1fr, 1fr),
  [Kind], [What it is], [Use],
  [A], [Layered sprites: body and equipment as separate aligned layers.],
  [Direct supervision. The most valuable kind.],
  [B], [Flat spritesheets: animations with equipment baked in.],
  [Self-supervised pretraining of correspondence. Never evaluation ground truth.],
  [C], [Standalone item art or icons, not fitted to a body.],
  [Reference-side data: synthetic fitting pairs and a small reviewed paired test set.],
  [D], [Everything else, including photographs.],
  [No direct use. Pretrained models already cover this.],
)

== Stage 1: fix the measurement first

Scaling data on top of the current flaws would multiply them.

+ Use the per-run sampler and the reference-duplicate counts now reported by validation.
+ Score the copy baseline using the same reference input as the model.
+ Add the deterministic 2D-warp baseline and the hard-warp model variant.
+ Version the audit scripts that produced the unversioned JSON.

== Stage 2: layered sprites (kind A)

- Import through the existing dataset contract, keeping provenance and credits.
- Group by design family, and additionally by source pack and artist. Split on the
  coarsest grouping available, since shared ancestry is the known weakness today.
- Reserve fresh test sets before training anything, one per axis: unseen designs, unseen
  body, unseen animation, unseen source. Aim for 20 to 30 families per axis so that
  per-family statistics mean something. The current tests have two.
- Code changes needed: `FrameDataset` holds every frame in memory as float32, roughly
  360 KB per target frame, so about 36 GB at 100,000 frames. Store uint8 and build
  inputs lazily. Datasets also assume one frame size; attention cost grows quickly with
  larger frames and must be measured.

== Stage 3: the experiment that tests the data hypothesis

Train the same model on nested subsets of about 6, 25, 100 and 400 families, with fixed
seeds and one fixed validation set. Predeclare how to match training exposure and
check convergence across subset sizes. Plot held-out error against family count.

- If error keeps falling, further data collection is supported for this benchmark.
- If the curve is flat, check convergence and the diversity of the added families.
  Compare architectures under the same protocol to test whether model capacity
  or the input representation explains the plateau.

This turns the main claim of this review into something that can be refuted.

== Stage 4: flat spritesheets (kind B)

Pretrain the correspondence module without labels: given two frames of the same animation,
reconstruct one by copying pixels from the other. This is the same warp the fitting task
needs, learned across many bodies and motions. Then fine-tune on kind A and compare with
and without pretraining on identical seeds and validation data. Automatically decomposed
layers may be tried as extra training signal only; Text2Layer reports that such masks are
unreliable, so they must not enter any test set.

== Stage 5: item art (kind C)

- Build synthetic pairs: place an item on a body with a known transform and occlusion,
  keeping the untouched item as the reference. This trains scale, rotation and placement
  robustness with exact ground truth, for training only.
- Build a small real paired set, 50 to 100 designs, through the existing review workflow
  in `EXTERNAL_REFERENCES.md`. This is the first genuine independent-reference test and
  is used for evaluation only.

== Order and stop conditions

#tbl(
  columns: (auto, 1fr, 1fr),
  [Step], [Work], [Stop or redirect if],
  [0], [Inventory and rights.], [Few kind A images exist: stages 4 and 5 become the main path.],
  [1], [Measurement fixes and warp baseline.], [The deterministic warp already matches the models.],
  [2], [Import kind A, freeze new tests.], [Rights do not permit the intended deployment.],
  [3], [Family-count learning curve.], [The curve is flat: check training exposure and data coverage, then compare architectures.],
  [4], [Pretraining on kind B.], [No gain over the same model without pretraining.],
  [5], [Synthetic and real reference pairs.], [The real paired test fails: reference handling needs a pretrained encoder.],
)

#block(breakable: false)[
= Open questions

*Palm placement.* Will the arm search in @elbow transfer to a second
rig? How robust is @weapon-depth to hand-marked references and unfamiliar
shapes? Measure color fidelity on newly visible surfaces separately
from silhouette overlap.

*Data and representation*

- What the collection actually contains, and in what proportions. Everything after
  stage 0 depends on this.
- Whether the rights attached to the images allow training a publicly served model.
- How well the RGBA codec preserves one-pixel details beyond the small
  footwear sample that passed the reconstruction check at 256 by 256.
]
