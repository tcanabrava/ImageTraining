# Initial CPU pipeline results

Recorded 2026-10-29. These are single-seed engineering smoke tests, not results for
the final research architecture. Both use `configs/train-smoke.json`: 200 updates,
batch size 8, seed 42, width 16, float32, and four CPU threads. The model has
120,548 parameters. Environment: Python 3.14.8, PyTorch 2.14.1, NumPy 2.5.4,
Pillow 13.0.0. CUDA was unavailable locally; no GPU performance is measured.

## Glove: training-set diagnostic

One equipment design, seven non-reference training frames, no validation designs.

| Output | Alpha IoU ↑ | Visible RGB MAE ↓ | Premultiplied MAE ↓ |
| --- | ---: | ---: | ---: |
| Empty overlay | 0.0000 | 0.4846 | 0.01168 |
| Copy reference to every frame | 0.6250 | 0.2459 | 0.00761 |
| Model after 200 steps | 0.9871 | 0.0269 | 0.00601 |

Training loss decreased from 2.5202 to 0.3599. The run completed its training and
evaluation loop in about 27 seconds locally. That is not an Iris runtime estimate.
The exported equipment follows the supplied hand positions in this training example.
The inference command ran using only the base sheet and single reference pair.

Artifacts: `runs/lpc-glove-cpu-smoke/`, `runs/glove-cpu-prediction/`.
Dataset fingerprint:
`c12986bb29715279ad578e37b9b0876677ffe4c6f8ed69c8f514497a76adea35`.

## Footwear: tiny held-out-design check

Three training designs (21 target frames) and two held-out designs (14 frames), all
using the same male character and south-facing walk.

| Output on held-out designs | Alpha IoU ↑ | Visible RGB MAE ↓ | Premultiplied MAE ↓ |
| --- | ---: | ---: | ---: |
| Empty overlay | 0.0000 | 0.3273 | 0.00727 |
| Copy reference to every frame | 0.5934 | 0.2263 | 0.00654 |
| Model after 200 steps | 0.7464 | 0.2038 | 0.00992 |

Final training alpha IoU was 0.9735, substantially above held-out IoU. The model
improves held-out silhouette overlap and visible RGB error relative to copying the
reference, but its whole-frame premultiplied error is worse than both baselines.
These metrics use raw predicted soft alpha; exported pixel-art previews threshold
alpha at 0.5 and are not the exact images underlying the soft-alpha error metric.

Visual inspection confirms important failures: plate boots lose the dark metallic
appearance, and ghillies have stray/missing pixels across frames. This is not
production-quality design preservation. Validation IoU also declined between step
150 and step 200; do not infer that more training alone will fix the model.

The full train/evaluation loop took about 78 seconds on the local CPU, followed by
standalone predictions and GIF/contact-sheet export for all five designs. CPU
timings are noisy and are not a cross-model speed comparison.

Artifacts: `runs/lpc-footwear-cpu-smoke/`, including `previews/` and
`ground-truth-previews/`.
Dataset fingerprint:
`c5325d57aa8f3f0686df1082724c341a803a91f74f93121361dbf95edbf995ea`.

## Verification and next decision

- Twelve automated tests passed, covering dataset leakage/geometry, provenance
  import, alpha-aware loss, gradients, CPU checkpoint-resume equivalence, inference
  without target sheets, and offline pilot artifact generation.
- The Slurm launcher passes `bash -n`. Actual Slurm scheduling, CUDA kernels, and
  V100 compatibility require the user's Iris run.
- Run metadata records development snapshots with `git_dirty: true`; the glove run
  preceded the baseline commit and the footwear run included the then-uncommitted
  pilot wrapper. The completed source is committed separately from ignored run/data
  artifacts. These runs are development measurements, not clean-release benchmarks.

Next: run [the Iris smoke job](../hpc/README.md), then evaluate candidate RGBA
representations and independent-reference conditioning as described in the
[literature review](LITERATURE_REVIEW.md). No independently generated equipment
illustrations, new bodies, behind-torso occlusions, or flexible equipment have yet
been demonstrated.


## Iris GPU benchmark (2026-10-29)

Both pilots now ran successfully on a Tesla V100-SXM2-16GB (compute capability
7.0), Python 3.11.5, PyTorch 2.3.0/CUDA 12.6, NumPy 1.26.2, Pillow 10.2.0.
The 200-step configuration, seed, and dataset fingerprints match the CPU tests.
CPU/GPU results are not numerically identical; package versions also differ.

| Run | Evaluated split | Alpha IoU ↑ | Visible RGB MAE ↓ | Premultiplied MAE ↓ |
| --- | --- | ---: | ---: | ---: |
| Glove `6257007` | Training, 7 frames | 0.9871 | 0.02174 | 0.00612 |
| Footwear `6257117` | Training, 21 frames | 0.9717 | 0.06965 | 0.00844 |
| Footwear `6257117` | Held-out, 14 frames | 0.7020 | 0.19979 | 0.00989 |
| Copy reference | Held-out, 14 frames | 0.5934 | 0.22632 | 0.00654 |
| Empty overlay | Held-out, 14 frames | 0.0000 | 0.32732 | 0.00727 |

Glove train/evaluation time was 2.264 s, with 2.059 s in optimization and 777
training examples/s. Footwear train/evaluation time was 2.631 s, with 2.324 s in
optimization and 688 training examples/s. Each run peaked at 147.1 MiB allocated
and 202 MiB reserved CUDA memory. These timings exclude module setup, GPU
preflight, exports, and queueing; the footwear Slurm job completed in 15 seconds,
exit code 0. Tiny workloads and different software versions make these unsuitable
for a general CPU-versus-GPU speedup claim.

Contact sheets inspected locally against ground truth: glove placement follows the
provided hand positions closely, with fine shading differences. Held-out plate
boots become pale and lose metallic detail. Ghillies lose substantial equipment
pixels, including nearly disappearing feet in some frames. This confirms the
appearance-preservation problem observed on CPU. The raw soft-alpha metrics above
and thresholded preview exports measure different outputs, as explained earlier.
No temporal-quality claim follows from contact-sheet inspection alone.

The glove run used revision `7770fcf`; footwear used `51830bd`. Both record
`git_dirty: true`: inspection found a chmod-only change to `hpc/run.sh` and an
untracked user `run_salloc.sh`, which were preserved. Training source was unchanged.
The first automated batch attempt, `6257111`, failed before training because
`ULHPC_CLUSTER` was absent in the noninteractive submission environment. Revision
`51830bd` supplies the Iris default; retry `6257117` completed successfully.

Full checkpoints and previews are retained on Iris and copied locally under
`runs/iris-6257007/` and `runs/iris-6257117/`. Batch logs are copied under
`logs/iris-benchmark/`. These large artifacts remain Git-ignored. Compact run
metadata, baseline scores, summaries, and learning curves are versioned in
[benchmarks/](benchmarks/). Ten launcher regression tests and ShellCheck passed
for the batch-environment fix, followed by actual successful Slurm execution.

**Next experiment:** measure exported binary-alpha/color errors explicitly and
compare reference-appearance conditioning under the same held-out split before
increasing model size or training duration. Preserve these runs as the baseline.
The RGBA reconstruction gate from the literature review still applies before
selecting any latent generative model. Independent illustrations, unseen bodies,
other animation families, and flexible equipment remain untested.


## Export-aware appearance ablation (Iris job 6257139)

Revision `855ab11`, completed on V100 with exit code 0 in 8 seconds. Reused the
footwear checkpoint from job `6257117`; no retraining or new model selection.
The diagnostic excludes reference frames. Full per-design scores and checkpoint
SHA-256 are in [the report](benchmarks/appearance-6257139/appearance.json).
The matching local CPU diagnostic agreed to displayed precision.

| Output, held-out frames | Binary-alpha IoU ↑ | Export premultiplied MAE ↓ | Target-foreground composite MAE ↓ |
| --- | ---: | ---: | ---: |
| Copy reference | 0.5934 | 0.006544 | 0.22632 |
| Existing model, PNG-equivalent export | 0.7020 | 0.005479 | 0.22202 |
| Model + nearest reference palette | 0.7020 | 0.005189 | 0.20948 |

**Metric clarification:** the earlier 0.00989 model premultiplied error measures
soft alpha before export. With binary alpha and 8-bit rounding, the actual export
beats copy-reference on this metric. This does not remove its visible design and
missing-pixel failures. Future comparisons must state which output they score.
Foreground composite error explicitly penalizes equipment that disappears.

Palette projection improves pooled foreground composite MAE by 5.65%, without
changing geometry. Plate-boots error improves from 0.19044 to 0.17247; ghillies
only from 0.27900 to 0.27625. Ghillies recall is 0.5969: about 40.3% of true
foreground pixels remain missing. Even projected plate-boots foreground error is
worse than copy-reference (0.16797), despite better silhouette overlap.

An oracle using true target geometry and assigning each target color its nearest
reference palette color has zero error on these held-out frames. Thus this small
subset's reference palette contains all necessary target colors. This is a
representation diagnostic using ground truth, not inference performance or proof
that other equipment/animation palettes will be sufficient.

Inverting reference RGB while holding reference alpha, bodies, and coordinates
fixed changes output RGB by 0.1724 for plate boots and 0.0817 for ghillies, averaged
on target-visible pixels. Therefore the network does respond to reference color.
It does not reliably reproduce that transformation: inversion-equivariance errors
are 0.4181 and 0.3778. Inverted references are outside the training distribution;
this probe alone cannot establish whether a particular internal path is ignored.

Decision: keep palette projection as a diagnostic, not the production solution.
Next compare explicit reference-feature transfer against the concatenation
baseline, with the same split, export-aware per-design metrics, and controlled
color augmentation. Evaluate appearance and alpha recall separately. Do not add a
temporal model or select a latent representation based on this palette test.
The trainable RGBA representation gate remains outstanding.

Validation: 24 tests passed, including hidden-RGB exclusion from palettes and
export metric checks; ShellCheck passed for the new Slurm entry point. The GPU
report records the preserved remote chmod/untracked launcher changes as dirty.


## Learned reference transfer: three-seed comparison (Iris job 6257150)

Revision `37ab92e`, V100, Slurm exit code 0, 39 seconds for all six runs and their
exports/diagnostics. Seeds 42, 43, and 44 each trained the original U-Net and the
new reference-transfer model for 200 updates, with identical data, optimizer,
batch size, and loss. Architecture changes initialization and parameter count;
this is not an equal-parameter or equal-runtime comparison. Final checkpoints are
reported without selecting seeds or early-stopping steps on validation.

The experimental model learns target query features and reference-body keys,
attends to visible reference locations, and mixes the original equipment colors.
Alpha and attention weights are independent of reference equipment RGB. Colors
are limited to the reference RGB convex hull (mixtures can introduce intermediate
colors). This is an intentionally constrained project experiment, not a paper
reproduction or a general equipment system.

| Seed | U-Net foreground MAE ↓ | Transfer foreground MAE ↓ | U-Net IoU ↑ | Transfer IoU ↑ |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.22202 | 0.16606 | 0.7020 | 0.7832 |
| 43 | 0.19398 | 0.15644 | 0.8030 | 0.7725 |
| 44 | 0.20525 | 0.16148 | 0.8159 | 0.7789 |
| Mean | 0.20708 | 0.16133 | 0.7736 | 0.7782 |

Scores use PNG-equivalent binary alpha and quantization on the same 14 held-out
frames. Transfer improves pooled foreground composite MAE in each seed, by 22.1%
on the mean. Mean whole-frame premultiplied error improves from 0.005521 to
0.004631, and mean alpha recall from 0.8790 to 0.9340. IoU declines in two seeds,
so this is not uniform geometry improvement. Higher recall can include excessive
coverage; per-design IoU and previews remain essential.

Plate-boots foreground MAE improves in every seed: 0.19044→0.12007,
0.17769→0.11298, 0.19199→0.13297. Ghillies is mixed: 0.27900→0.24902,
0.22337→0.23484, 0.22918→0.21292. The difficult thin details are not solved.
Contact sheets inspected for transfer seeds 42 and 44 show darker plate boots
closer to the reference but softened internal detail. Ghillies become broad,
filled shoe-like shapes rather than faithful straps. These observations do not
establish temporal stability.

The U-Net has 120,548 parameters; transfer has 124,033 (+2.9%). Training/evaluation
loops took 1.995–2.661 seconds for U-Net and 4.186–4.298 seconds for transfer.
Recorded peak allocated memory was 147.1–157.1 MiB and 158.9 MiB respectively.
These sequential runs share a process and allocator; they are not isolated serving
memory benchmarks. Model-loading and preview time are excluded from loop timings.

All runs, checkpoints, and previews are copied locally and retained on Iris in
`runs/compare-6257150/`. Versioned [comparison evidence](benchmarks/compare-6257150/)
contains all seeds, per-design diagnostics, learning curves, environment metadata,
and checkpoint hashes. Remote user chmod/untracked launcher changes remain intact
and are recorded as dirty; experiment source was committed before running.

Validation: 27 tests passed, including finite transfer gradients, color-inversion
behavior, architecture-compatible resume, and inference without ground-truth
sheets for both architectures. The Slurm script passed ShellCheck and the full
six-run GPU experiment completed successfully.

Decision: retain reference transfer as a promising experimental variant; leave
U-Net as the default and preserve both baselines. Next expand training and an
untouched evaluation set with thin/structured equipment and additional animation
views before tuning correspondence or detail losses. Repeated development on
these two validation designs is not an unbiased final generalization test.
Independent item illustrations, behind-torso occlusion, new bodies, and latent
RGBA representation fidelity remain unvalidated.


## Expanded four-view development benchmark (Iris job 6257841)

Dataset/config and split safeguards were committed as `e74ea59` before execution.
The earlier commit attempt was delayed by an approval-service usage limit; the
retry succeeded without changing the approval mechanism. All six GPU runs then
completed successfully on Iris in 4 minutes 20 seconds, Slurm exit code 0.

The expanded data has 168 training targets and 56 validation targets across
north/west/south/east views. The development fingerprint is
`2daacc0965ecb1236368b1cc988a08e73f79ebfc866ef9bfff1336b76aa1f75e`.
Training adds sandals and revised boots/shoes. Each direction has its own aligned
reference; all directions occur in training. This is neither unseen-view nor
independent-illustration testing. The 56 reserved slippers/tabi test frames were
not used for training, model evaluation, or checkpoint selection.

Both architectures trained for a predeclared 1,600 updates, batch size 8, seeds
42/43/44. This scales updates eightfold with the eightfold training-frame increase.
It does not isolate the effect of new data versus longer optimization; compare
architectures within this experiment, not scores against the earlier dataset.

| Seed | U-Net foreground MAE ↓ | Transfer foreground MAE ↓ | U-Net IoU ↑ | Transfer IoU ↑ |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.16850 | 0.13358 | 0.7277 | 0.7775 |
| 43 | 0.17142 | 0.12470 | 0.7391 | 0.7912 |
| 44 | 0.15700 | 0.12946 | 0.7544 | 0.7698 |
| Mean | 0.16564 | 0.12925 | 0.7404 | 0.7795 |

All scores use final-checkpoint, PNG-equivalent outputs. Transfer lowers pooled
foreground composite error by 22.0% on the mean and improves silhouette IoU in all
three seeds. Mean alpha recall is 0.8940 versus 0.9179; mean whole-frame
premultiplied MAE is 0.004807 versus 0.003331. Three seeds and two validation
families are insufficient for a broad generalization claim.

Direction breakdown below averages foreground MAE equally over the two validation
designs and three seeds, unlike the pixel-weighted pooled scores above:

| View | U-Net | Transfer |
| --- | ---: | ---: |
| North | 0.15880 | 0.08591 |
| West | 0.16637 | 0.12767 |
| South | 0.19629 | 0.19117 |
| East | 0.16783 | 0.12781 |

The small south-view gain is a remaining weakness hidden by the pooled mean.
Equally averaged across views/seeds, ghillies improve from 0.20333 to 0.16617 and
plate boots from 0.14132 to 0.10011. Contact sheets inspected for transfer seed 42:
west ghillies preserve some straps but still misplace/fill pixels; north plate
boots show extra or misplaced shapes in several frames. Metrics are encouraging,
not pixel-perfect fidelity or evidence of temporal consistency.

Training/evaluation loops took 17.76–19.40 seconds for U-Net and 39.99–42.13 seconds
for transfer. Sequential-process allocated CUDA peaks were at most 155.2 MiB and
157.0 MiB; these are not isolated serving benchmarks. Full artifacts are retained
on Iris and copied locally under `runs/compare-6257841/`; all six checkpoint
hashes match the saved diagnostic reports. Compact evidence is versioned in
[compare-6257841/](benchmarks/compare-6257841/), with all seeds and per-design scores.

Validation: 29 tests passed before submission, including multi-view family split
checks and refusal to run comparisons on manifests containing reserved tests.
Source assets retain pinned hashes and credits. Exact equipment-file duplicates
across splits were checked and none found. Selected data previews were inspected;
this is not an exhaustive occlusion or ancestry audit. User remote launcher edits
remain preserved and recorded as dirty in run metadata.

Next: freeze the two candidate models and the evaluation protocol before scoring
reserved slippers/tabi designs. Report all three seeds without choosing the best
one, and include per-design/view failures. Do not tune on that test result; new
model iterations will require a new untouched evaluation set.


## Frozen reserved-design test (Iris job 6257931)

The [protocol](HELDOUT_PROTOCOL.md) and exact checkpoint/dataset hashes were
committed as `d62dd34` before evaluation. All six final checkpoints from job
6257841 were scored without retraining, seed selection, palette snapping, or
threshold changes. Iris completed inference and export in 17 seconds, exit code 0.
There are 56 scored frames: slippers and tabi socks, four views, with one aligned
reference per design/view excluded from scoring. Same body and walk as development.

| Seed | U-Net foreground MAE ↓ | Transfer foreground MAE ↓ | U-Net IoU ↑ | Transfer IoU ↑ |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.18508 | 0.11146 | 0.6755 | 0.7259 |
| 43 | 0.20006 | 0.10986 | 0.6977 | 0.7311 |
| 44 | 0.17303 | 0.11896 | 0.7036 | 0.7191 |
| Mean | 0.18606 | 0.11343 | 0.6923 | 0.7254 |

These are actual PNG export scores (binary alpha, 8-bit color). Mean foreground
composite MAE decreases by 39.0% and IoU improves in every seed. Mean alpha recall
is 0.8324 versus 0.8469; mean whole-frame premultiplied MAE is 0.004994 versus
0.002898. Copy-reference scores foreground MAE 0.17663, IoU 0.4020, and
premultiplied MAE 0.005443: U-Net's mean foreground score is worse than this simple
baseline, while transfer improves it. Do not substitute whole-frame error for
small-equipment detail quality.

Per-family means below weight each view and seed equally (not the pooled pixel
weighting above):

| Family | U-Net foreground MAE | Transfer foreground MAE | U-Net IoU | Transfer IoU |
| --- | ---: | ---: | ---: | ---: |
| Slippers | 0.21244 | 0.21005 | 0.4495 | 0.4950 |
| Tabi socks | 0.16780 | 0.05760 | 0.8701 | 0.8779 |

The appearance gain is overwhelmingly on tabi socks; slippers remain weak.
Equal-design/seed foreground means by direction are north 0.14604→0.08932,
west 0.20931→0.16613, south 0.19451→0.12428, east 0.21063→0.15557.
These are descriptive breakdowns on just two new families, not confidence bounds.

As predeclared, seed 42 previews from both architectures were inspected against
ground truth: south slippers and west tabi socks. Transfer retains the tabi brown
color where U-Net drifts to dark gray, but shape/detail mismatches persist. Slippers
show misplaced or missing pixels and incorrect coverage, despite the aggregate
improvement. Contact sheets do not establish temporal consistency or production
quality. No independent drawings, new bodies, new movement families, or broader
equipment categories have been tested.

All predictions, input exports, previews, reports, and logs are retained on Iris
and copied locally under `runs/heldout-6257931/` and `logs/heldout-6257931.*`.
Versioned [evidence](benchmarks/heldout-6257931/) includes the full scores, frozen
protocol, and per-candidate environment records. The copied protocol hash matches
the precommitted file, and local source checkpoints still match their frozen hashes.
Remote user launcher edits remain preserved and recorded as dirty in inference
metadata. The freeze identifies exact weights independently of working-tree status.

Validation: 32 tests pass, including frozen hash/fingerprint rejection, disjoint
family validation, reference exclusion, and inference leaving checkpoints unchanged.
The Slurm script passed ShellCheck; all six GPU evaluations completed.

Decision: explicit reference color transfer is supported as a useful constrained
mechanism on these two test families, with a serious remaining geometry limitation.
Keep it experimental. Slippers/tabi are now a consumed test set and must not be
claimed as untouched evidence for any future changes informed by these results.
Next define a new benchmark with independently prepared references and broader
attachment/occlusion cases before tuning or extending the model toward the product.


## Reference registration stress (Iris job 6257989)

Protocol and implementation committed as `fc53f7a` before evaluation. All six
expanded-footwear checkpoints remained frozen. This experiment used only the
eight existing development validation samples (56 scored frames); no consumed
test families were rescored. Iris completed all 24 candidate/condition evaluations
in 29 seconds, exit code 0. Full [protocol](REFERENCE_STRESS.md) and
[per-seed/design evidence](benchmarks/reference-stress-6257989/reference-stress.json)
are versioned.

| Condition | U-Net IoU ↑ | Transfer IoU ↑ | U-Net foreground MAE ↓ | Transfer foreground MAE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Aligned control | 0.7404 | 0.7795 | 0.16564 | 0.12925 |
| Body and item shifted together | 0.6602 | 0.6855 | 0.17593 | 0.13853 |
| Item shifted, original body | 0.5203 | 0.4646 | 0.23293 | 0.19860 |
| Centered item, transparent body | 0.1744 | 0.1931 | 0.21162 | 0.22646 |

Means include all three seeds. The aligned condition matches every previous
expanded-development metric within 1e-6, validating the control path. All 32
transformed reference pairs preserve equipment pixels without clipping/rescaling.
Each transformed reference and its body input are saved as separate PNGs with
source hash and explicit `independently_drawn: false` provenance.

The pair-shift result exposes sensitivity to absolute reference coordinates even
when mutual body/equipment alignment is preserved. Shifting only the item causes
larger failures; centering it and removing the reference body is catastrophic.
The last two conditions deliberately violate the trained aligned-input contract.
They establish the current contract's limitation, not the performance of a model
trained for independent references. The centered condition changes two factors at
once and cannot isolate their individual causal effects.

Foreground error alone understates the spurious overlay problem: transfer's
whole-frame premultiplied MAE rises from 0.003331 (aligned) to 0.020821 (centered
without body); U-Net rises from 0.004807 to 0.032959. Transfer seed-42 south plate
boot contact sheets show right-shifted fragments with item-only translation and
large unwanted torso overlays when the reference is centered without a body.
Source body pixels are not regenerated, but false opaque equipment still hides
them in the composite. Thus preserving source pixels is not sufficient to ensure
usable visual output.

No new drawings or independently prepared designs were evaluated. This is a
registration stress test derived exclusively from the original reference frames,
not independent-reference capability. Transformed inputs, predictions, previews,
reports and logs are retained on Iris and locally under
`runs/reference-stress-6257989/` and `logs/reference-stress-6257989.*`.

Validation: 34 tests pass; transform checks cover visible-color preservation,
source immutability, centered placement, and clipping/empty-reference rejection.
All actual development reference transforms also passed the no-clipping check.
The Slurm entry point passed ShellCheck and completed successfully on GPU.

Decision: do not expose the current fitting model as accepting arbitrary standalone
art. Next define a training input contract with canonical item references and
explicit attachment information, then test registration augmentation and removal
of the reference-body dependency separately on development data. Independently
authored paired references and new held-out families are still required afterward;
broader equipment and occlusion remain separate research gates.


## Canonical references and attachment regions (Iris job 6258458)

Implementation and [protocol](CANONICAL_REFERENCE.md) committed as `e89b2f0` before
training. Six new models were trained on the expanded development set only:
canonical reference transfer, with `none` or `feet` attachment regions, seeds
42/43/44, 1,600 updates, batch 8. No consumed test-set evaluation occurred.
Iris completed the job in 5 minutes 33 seconds, exit code 0.

Canonical input centers the visible item bounding box and supplies no reference
body. The reference still contains paired equipment from one original pose/view;
this is not an independently drawn item. The optional foot region is a broad
rectangle computed from the lower third of target-body alpha bounds. It is both
an input and an output alpha restriction. A pretraining coverage audit found all
development target pixels inside the fixed region; the rule was not tuned on
those targets. That coverage does not establish suitability for new equipment.

| Seed | No-region foreground MAE ↓ | Foot-region foreground MAE ↓ | No-region IoU ↑ | Foot-region IoU ↑ |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.12369 | 0.12835 | 0.7560 | 0.7664 |
| 43 | 0.12806 | 0.12407 | 0.7624 | 0.7565 |
| 44 | 0.12116 | 0.12365 | 0.7682 | 0.7554 |
| Mean | 0.12430 | 0.12535 | 0.7622 | 0.7595 |

Scores use final PNG-equivalent outputs on the same 56 validation targets. Mean
recall is 0.9476 (none) versus 0.9418 (feet); whole-frame premultiplied error is
0.003761 versus 0.003529. The region reduces whole-frame error but does not improve
the primary foreground score or IoU consistently. There is no evidence here to
prefer it as the default on quality grounds.

For context, frozen aligned-reference transfer scored foreground MAE 0.12925,
IoU 0.7795 on this development set. Canonical training therefore reaches similar
foreground error without a reference body, with lower silhouette overlap. The old
aligned model's centered/no-body stress score was IoU 0.1931. Recovery to ~0.76
requires the new training contract; it is not evidence that the old model became
robust. Canonicalization, key features, and training inputs change together, so the
comparison does not isolate one causal architectural improvement.

Seed-42 plate-boots-south and ghillies-west contact sheets were inspected for both
variants. There are no large torso overlays in those examples, but boot detail is
smoothed and ghillies remain overly filled/dark with missing strap structure.
Independent art, single-shoe references, scale/rotation changes, other equipment
categories, occlusion, and new bodies remain untested.

Standalone CPU inference with each seed-42 variant succeeded with the reference
body file absent. Shifting the item eight pixels produced byte-identical equipment
PNGs after centering. This translation invariance is built into preprocessing and
is not a learned generalization claim. Outputs are in
`runs/canonical-standalone-check/`. Canonical checkpoints use the explicit
`canonical-footwear-rgba-v1` contract; old checkpoints retain their aligned contract.

Training/evaluation loops took 40.59–43.41 seconds; peak allocated CUDA memory was
158.0 MiB in the shared sequential process. Six checkpoint hashes were verified
against their diagnostic reports after copying locally. All artifacts are retained
on Iris and locally in `runs/canonical-6258458/`, with Slurm logs in `logs/`.
Versioned [evidence](benchmarks/canonical-6258458/) retains all seeds and metrics.

Validation: 37 tests passed, including canonical centering, attachment gating,
resume/inference for the new architecture, and complete pilot export without a
reference-body file. The Slurm script passed ShellCheck and all GPU runs completed.

Decision: retain canonical/no-region as a viable experimental input contract;
retain the region variant as a measured ablation, not a demonstrated quality gain.
Next test shape/scale and independently prepared references under this contract,
with new evaluation families before making further generalization claims. Do not
reuse the consumed slippers/tabi test set to validate these new models.


## External-reference infrastructure and first authoring trial

The separately authored input path, review dossiers, hash/fingerprint validation,
and explicit canonical-only handling are implemented in `6cda2f2`. Forty-one tests
pass, including a complete synthetic-fixture pilot using an external reference,
absence of a reference-body file, pending-review rejection, modified-image rejection,
and target-frame-copy detection. These are software tests, not learned quality on
independent artwork. Legacy frame-derived datasets retain their existing fingerprints.

The unscored lace-cuff authoring trial imports a new credited target asset at the
existing pinned LPC revision. A separately generated text-only candidate was made
with built-in image_gen and saved locally. The prompt was informed by target
inspection; no image was supplied to the generator. Its design is not a sufficient
match: large ornate scalloped cuffs versus the tiny narrow target bands. Its native
1536×1024 size also differs from the 64×64 model contract. The candidate was rejected;
no real pair was accepted, and no HPC training or model evaluation ran on it.

The [exact prompt](REFERENCE_CANDIDATE_PROMPT.txt),
[review/hash](benchmarks/reference-authoring-trial.json), and
[workflow](EXTERNAL_REFERENCES.md) record the outcome. Target assets, candidate image,
and pending dossier are local under `data/reference-authoring-*`; they remain outside
Git. This failed pairing is evidence that category-matching text generation alone
cannot supply reliable same-design supervision. Design-first reference/layer authoring
and fresh family splits remain necessary before claiming an independent-reference benchmark.

## Qwen-Image-2.1 RGBA codec gate

This experiment isolates the pretrained codec before adapting the generator.
It uses the first and last eligible nonempty equipment target for each sample in
the four-view development validation split. All three conditions use the same
16 frames from plate boots and ghillies. The reserved split is excluded.

The frozen codec encodes each tile with hidden RGB cleared and decodes the
posterior mode. Compare native 64×64 against nearest-neighbor enlargement to
128×128 and 256×256. Larger reconstructions return to 64×64 by alpha-aware box
resampling. The gate requires pooled binary-alpha IoU of at least 0.95,
exact-position one-pixel boundary F1 of at least 0.90, and binary-export
target-foreground composite MAE of at most 12/255. The report also includes
soft-alpha and premultiplied color errors and per-sample scores.

Use the [official VAE files](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/d26bb61231c349cf6b7896fa83353113880e1ba3/vae)
with the project's training dependencies and Diffusers 0.42.1. Only the VAE
files are needed. Download them once and use the local copy for the benchmark.

```sh
hf download Qwen/Qwen-Image-2.1 vae/config.json vae/diffusion_pytorch_model.safetensors \
  --revision d26bb61231c349cf6b7896fa83353113880e1ba3 --local-dir data/qwen-image-2.1
PYTHONPATH=src python -m equipment_fitter.rgba_roundtrip \
  --manifest data/lpc-footwear-expanded/development.json --vae data/qwen-image-2.1/vae \
  --output runs/qwen21-rgba-roundtrip --device cpu
```

The report records the codec file hashes, package versions, latent dimensions,
and per-sample results. The contact sheets show the original followed by the
three working resolutions.

| Working resolution | Latent grid | Alpha IoU ↑ | Boundary F1 ↑ | Foreground composite MAE ↓ | Pooled gate |
|---|---:|---:|---:|---:|---|
| 64×64 | 4×4 | 0.9538 | 0.9298 | 0.0830 | Fail |
| 128×128 | 8×8 | 0.9840 | 0.9682 | 0.0339 | Pass |
| 256×256 | 16×16 | 1.0000 | 1.0000 | 0.0097 | Pass |

The 128×128 condition passed in aggregate but missed individual thresholds
on ghillies in the south and east views. At 256×256 all eight samples recovered
the exact binary alpha geometry and each met the foreground error threshold.
Foreground color still changed slightly. Use 256×256 as the starting resolution
for an adapter experiment. The result measures codec reconstruction on two
development families. It establishes neither generation nor fitting quality.

The FP32 run took 158 seconds for reconstruction, scoring, and previews on CPU
with four threads. See the [benchmark JSON](benchmarks/qwen21-rgba-roundtrip.json)
and local previews under `runs/qwen21-rgba-roundtrip-2026-12-08/`.

### Qwen editing data and one-update smoke

The exporter produced 164 training and 55 validation pairs. It stores the
target body and centered standalone equipment reference in that order as
`edit_image`, and the fitted equipment-only layer as `image`. Every tile is
256×256 RGBA and uses nearest-neighbor enlargement from the source. Training and
validation metadata are separate. The export carries the source fingerprint,
provenance declarations, and credits. All references in this pilot are frame-derived.

The actual DiffSynth-Studio dataset operator loaded all 219 rows with both
conditioning images and the RGBA target intact. The pinned Qwen processor uses
a minimum conditioning area of 65,536 pixels, which matches 256×256.

```sh
PYTHONPATH=src python -m equipment_fitter.qwen_edit_data \
  --manifest data/lpc-footwear-expanded/development.json --output data/qwen21-footwear-edit-256
```

The one-update launcher uses the first training pair, a rank-8 DiT LoRA,
gradient checkpointing, and a single supervised update. It verifies a finite
loss and a checkpoint containing only finite LoRA tensors with an updated
output projection. It uses a local copy of the same official model revision
as the codec gate and keeps model loading offline. The training runtime and
flags come from the [pinned DiffSynth-Studio example](https://github.com/modelscope/DiffSynth-Studio/blob/040ba98b3769726bb0df9f6ad253b901b9362af8/examples/qwen_image_21/model_training/lora/Qwen-Image-2.1.sh).

On a BF16-capable CUDA node, use an environment with that trainer and its
dependencies installed. Point `--model` at the local Hugging Face snapshot with
`transformer/`, `text_encoder/`, `vae/`, and `processor/` files from revision
`d26bb61231c349cf6b7896fa83353113880e1ba3`. Use `--cpu-offload` if needed to
fit model weights in GPU memory.

```sh
PYTHONPATH=src python -m equipment_fitter.qwen_lora_smoke \
  --dataset data/qwen21-footwear-edit-256 --model /path/to/qwen-image-2.1 \
  --trainer /path/to/DiffSynth-Studio --output runs/qwen21-lora-smoke
```

The launcher also accepts `--device cpu` for Aion. It runs the pinned trainer
in FP32, measures elapsed time and peak resident memory for the training
process, and applies the same one-update checkpoint checks. The elapsed time
includes loading the model. A separate Aion preflight (job `16634494`)
passed FP32 attention, backward propagation, and an adapter-weight update
on a small synthetic layer. It does not estimate full Qwen training time.

Aion job `16640813` completed one verified rank-8 FP32 LoRA update on
`aion-0354` with 64 Slurm CPUs. The training loop took 76.50 seconds for one
iteration and the training process took 129.82 seconds including model loading.
Peak resident memory was 70.75 GiB. The loss was 0.00883655, and the launcher
verified 448 finite adapter tensors and nonzero updated LoRA weights.
The SHA-256 of `step-1.safetensors` is
`cb5b2536436f9a6f7d826e9e771fa554d047b1b8c00d4203f0d4941510ba80eb`.
This was a one-pair execution check. Fitting quality remains unmeasured.

### Full Aion epoch and paired validation

Aion job `16641132` completed all 164 FP32 rank-8 LoRA updates in 2 hours
47 minutes. Evaluation jobs `16644870` and `16644871` scored 55 development
targets with seed 42 and 12 Qwen denoising steps. The score file is
`eval-16644870/comparison.json` in the same Aion scratch directory as the
training run. The fitter used the existing seed-42 canonical checkpoint
without an attachment region.

| Model | Alpha IoU ↑ | Boundary F1 ↑ | Foreground composite MAE ↓ |
|---|---:|---:|---:|
| Frozen Qwen | 0.0089 | 0.0257 | 0.2880 |
| Qwen + LoRA | 0.6794 | 0.6512 | 0.1565 |
| Canonical fitter | 0.7537 | 0.6760 | 0.1244 |

The adapter reduced foreground error by 45.6% relative to frozen Qwen.
The canonical fitter performed best on the frame-derived development set.
Independent single-icon references remain a separate evaluation condition.

### Transfer from gloves to wristwear

The glove checkpoints trained on five poses of one metal glove design.
Without retraining, we tested them on LPC cuffs and lace wristwear using
the same body and south-facing walk with a frame-derived reference for each
item. The scored set contained six cuff frames and seven lace frames after
reference and reference-identical target exclusions.

Copying the reference achieved mask IoU of 0.5321 on cuffs and 0.4333 on
lace. The aligned fitter reached 0.3680 and 0.3860, and the centered fitter
reached 0.2391 and 0.2990. On lace, the centered fitter reduced foreground
error from 0.4252 to 0.3031 despite the lower mask overlap. In the reviewed
preview frame, generated wristwear covered more of the hands than the
narrow target bands. The same-design glove result therefore leaves
cross-design transfer unresolved.

Both fitters exported transparent equipment-only PNGs. The base matched the
glove pilot base byte-for-byte, and compositing the separate files reproduced
the saved previews. See the [scores](benchmarks/lpc-wrist-unseen-probe.json)
and `configs/lpc-wrist-probe.json` for the pinned LPC selection.

### Transfer to a held-out LPC helmet

The canonical transfer fitter trained on the barbuta and flattop and used
the greathelm as a held-out design. All three are credited to bluecarrot16
in the same LPC asset pack. The experiment used one body, four walk
directions, and an aligned, frame-derived helmet reference per direction.
After excluding the reference and frames identical to it, 16 target frames
remained: two each for north and south and six each for east and west.

An integer translation baseline shifted the reference by the clean body's
head displacement. It estimated the head position from the top of the
visible silhouette and the horizontal midpoint of its top 16 rows. The
translation reproduced every target's visible pixels and placement. The
separate RGBA sheets also reproduced the target composites over the
byte-identical base PNGs for all four directions. This measures placement
of a rigid sprite from view-specific references on one walking body.

| Method | Alpha IoU ↑ | Boundary F1 ↑ | Foreground composite MAE ↓ |
|---|---:|---:|---:|
| Canonical fitter, 400 steps | 0.8974 | 0.4974 | 0.1480 |
| Copy the reference | 0.9116 | 0.5537 | 0.1217 |
| Translate with the head | 1.0000 | 1.0000 | 0.0000 |

See the [scores](benchmarks/lpc-helmet-probe.json) and
`configs/lpc-helmet-probe.json` for the pinned LPC selection.

### One helmet reference direction

We froze the 400-step checkpoint and reused one aligned greathelm frame
across all four directions. We repeated this with each reference direction.
The table pools targets from the other three directions and gives the
canonical fitter's matched-reference control on those same frames.

| Reference | Frames | Canonical IoU | Matched canonical IoU | Copy IoU | Head translation IoU |
|---|---:|---:|---:|---:|---:|
| North | 14 | 0.9198 | 0.8947 | 0.9093 | 0.9228 |
| West | 10 | 0.8957 | 0.9112 | 0.8637 | 0.9444 |
| South | 14 | 0.9002 | 0.8897 | 0.8662 | 0.8563 |
| East | 10 | 0.8851 | 0.8981 | 0.8629 | 0.9435 |

Using one direction raised canonical mask IoU for two references and
lowered it for two. The fitter beat copying in all four cases. Head
translation retained the highest mask IoU with north, west, and east
references, while the fitter led with a south reference. These are repeated
comparisons on one design and walk cycle. The references came from aligned
animation frames. See the [per-direction scores](benchmarks/lpc-helmet-single-direction.json).

### Reusing one predicted helmet sprite per direction

We ran three folds with the same 400-step CPU training setup, holding
out the greathelm, barbuta, and flattop in turn. For each of the four
source reference directions, we took the canonical fitter's equipment
prediction at the first pose of each of the other three directions and
translated that tile with the head for the remaining poses. The
frame-by-frame comparison used the same checkpoints, references, and
scored frames. The head anchor used the same silhouette rule as above.

With the correct authored view supplied, head translation reproduced
all 48 scored RGBA target tiles exactly across the three designs.
All designs share the same LPC artist, body, and walk cycle.

| Method | Mean mask IoU ↑ | Mean foreground composite MAE ↓ |
|---|---:|---:|
| One predicted sprite per direction | 0.7866 | 0.1688 |
| Frame-by-frame canonical fitter | 0.7842 | 0.1682 |
| Translate the supplied sprite with the head | 0.7960 | 0.1595 |
| Copy the supplied sprite | 0.7653 | 0.1767 |

Each mean weights the 12 design and source-direction combinations
equally. Those comparisons reuse target poses. Sprite reuse improved
mask IoU in seven combinations and foreground error in six. Its gains
on the greathelm did not repeat consistently on the other designs.
Translation of the supplied sprite led on both aggregate metrics.
See the [fold and direction scores](benchmarks/lpc-helmet-reuse.json).

### Mirroring an opposite-facing helmet reference

For east-to-west and west-to-east transfer, we horizontally flipped the
aligned reference equipment and its reference body, then used the same
head anchor to place the flipped equipment in each target frame. We
scored the same six frames per direction and design as before.

| Method | Mean mask IoU ↑ | Mean boundary F1 ↑ | Mean foreground composite MAE ↓ |
|---|---:|---:|---:|
| Mirror, then translate with the head | 0.9114 | 0.6556 | 0.0753 |
| Translate with the head | 0.8278 | 0.6352 | 0.1311 |
| One predicted sprite per direction | 0.7809 | 0.3851 | 0.1710 |
| Frame-by-frame canonical fitter | 0.7696 | 0.3467 | 0.1732 |
| Copy the reference | 0.7488 | 0.1981 | 0.1918 |

The means weight the six design and direction comparisons equally.
Mirroring improved IoU over translation alone in all six, with exact
RGBA matches on all 12 greathelm frames. The barbuta and flattop scored
0.8458 and 0.8884 IoU, respectively, in both directions. The three
helmets share one LPC artist, body, and walk. This experiment covers
opposite side views. See the [scores](benchmarks/lpc-helmet-mirror.json).

### Calibrating mirrored helmet placement

We searched integer offsets from −2 to +2 pixels on each axis after
mirroring and head translation. For each held-out design and direction,
we chose the offset that minimized mean foreground composite MAE on the
other two designs. Calibration increased mean mask IoU from 0.9114 to
0.9265 and increased foreground error from 0.0753 to 0.0780. It fixed
the barbuta, shifted the previously exact greathelm out of alignment,
and kept the flattop unchanged.

A diagnostic that selected offsets using the target frames recovered
all 36 scored RGBA tiles exactly. The barbuta and flattop each needed
one pixel left in both transfer directions. The greathelm needed no
shift. The diagnostic isolates the remaining error to placement on
these sprites. The correct offset remains unknown at inference time.
See the [fold scores](benchmarks/lpc-helmet-mirror-offset.json).

### Helmet translation on posed MakeHuman renders

We used the neutral helmet render as the reference for each rig and
camera view. We scored three other poses in each view for 18 paired
targets across the Default and Game Engine rigs. Both rigs used the
same MakeHuman body and procedural helmet.

| Method | Mean mask IoU ↑ | Mean foreground composite MAE ↓ |
|---|---:|---:|
| Copy the neutral helmet | 0.6626 | 0.1656 |
| Translate with the silhouette head anchor | 0.7866 | 0.0929 |
| Align to the target helmet mask | 0.8514 | 0.0684 |

Target-mask alignment searches integer translations to maximize mask
intersection. It uses the ground truth for diagnosis only. On the
look-down pose, mean IoU reached 0.5946 with the silhouette anchor and
0.7167 with target-mask alignment. This pose rotates the helmet in 3D,
which changes the projected shape and visible surfaces.
See the [scores](benchmarks/mpfb-head-translation.json) and
[render and review instructions](MPFB-PILOT.md).

### Training on separately rendered MakeHuman clothes

We authored boots, pants, a jacket, and a hat with MakeClothes and
bound them to one MPFB body. Each camera and pose produced an unclothed
base and one transparent render per garment. The 96 × 96 pilot used
28 training poses and 10 held-out poses at two matching camera angles.
The neutral reference for each garment and camera was excluded from
supervised targets. The same designs, colors, body, and rig were used
throughout. Several renders show clipping at the garment edges.

We trained the existing aligned U-Net for 400 steps on CPU. For comparison,
we copied the neutral reference and copied the garment from the training
pose whose clean body silhouette most closely matched the target.

| Garment | Copy neutral IoU ↑ | Closest training pose IoU ↑ | Trained fitter IoU ↑ |
|---|---:|---:|---:|
| Boots | 0.4026 | 0.6144 | 0.6406 |
| Pants | 0.7211 | 0.8621 | 0.8217 |
| Jacket | 0.7069 | 0.7789 | 0.8601 |
| Hat | 0.5175 | 0.5540 | 0.7498 |
| Macro mean | 0.5870 | 0.7024 | 0.7680 |

The table averages the two camera-view scores for each garment across
80 evaluated layers. Mean soft foreground composite MAE was 0.1539 for
copying, 0.1292 for the closest training pose, and 0.0680 for the fitter.
The predicted previews have softer boundaries than the rendered garments.
See the [scores](benchmarks/mpfb-clothes-heldout-poses.json) and
[reproduction instructions](MPFB-CLOTHES-PILOT.md).

### Garment clearance after posing

We moved the clearance for boots, pants, and jacket to a modifier that
runs after skinning. The hat, cameras, bodies, poses, and 400-step
training schedule were unchanged. We evaluated both the original and
retrained weights using the same updated reference and target renders.

| Garment | Original weights IoU ↑ | Retrained weights IoU ↑ |
|---|---:|---:|
| Boots | 0.6413 | 0.7300 |
| Pants | 0.8187 | 0.8470 |
| Jacket | 0.8564 | 0.8731 |
| Hat | 0.7498 | 0.7525 |
| Macro mean | 0.7665 | 0.8006 |

Mean soft foreground error rose from 0.0681 to 0.0715. The revised
targets retain some clipping.
See the [same-target scores](benchmarks/mpfb-clothes-clearance.json).

### More garment designs, body shapes, and poses

We expanded MakeClothes to 12 related garment designs, three body shapes,
and distinct bend, stride, and reach poses. Two bodies, eight designs,
and 18 poses supplied 576 training layers. Six different poses were
scored at both camera angles with known or held-out designs on a known
or held-out body. Each reference was a neutral render of the requested
garment on the target body under the same camera.

| Target body and design | Copy neutral IoU ↑ | Four-design fitter IoU ↑ | Expanded fitter IoU ↑ |
|---|---:|---:|---:|
| Known body, known design | 0.6005 | 0.7499 | 0.7989 |
| Known body, new design | 0.6251 | 0.7260 | 0.8018 |
| New body, known design | 0.5949 | 0.7174 | 0.7838 |
| New body, new design | 0.6204 | 0.7057 | 0.7793 |

Both fitters used the same 400-step model configuration. On the new body
with new designs, boundary F1 increased from 0.3463 to 0.4973 and
foreground error fell from 0.1672 to 0.1184. Dataset expansion changed
styles, bodies, and pose coverage together. Their individual effects
remain unresolved. See the [same-target scores](benchmarks/mpfb-clothes-expanded.json).

### Projected joint conditioning

We appended heatmaps for 16 Blender-projected body joints to the existing
reference and body inputs. Both fitters used the expanded training split,
the same 400-step schedule, and the same held-out renders.

| Target body and design | Image-only IoU ↑ | Joint-conditioned IoU ↑ | Image-only boundary F1 ↑ | Joint-conditioned boundary F1 ↑ |
|---|---:|---:|---:|---:|
| Known body, known design | 0.7989 | 0.8016 | 0.5867 | 0.6165 |
| Known body, new design | 0.8018 | 0.7833 | 0.5279 | 0.4753 |
| New body, known design | 0.7838 | 0.7728 | 0.5791 | 0.5833 |
| New body, new design | 0.7793 | 0.7593 | 0.4973 | 0.4520 |

The joint model reduced foreground error on the two known-design groups.
The image-only model retained better mask overlap and boundary F1 on both
new-design groups. The experiment uses one seed and exact projected joints.
See the [joint-conditioned scores](benchmarks/mpfb-clothes-joints.json).

### Explicit alpha edge loss

We added a loss that matches local alpha transitions in the prediction
and target. We used the image-only architecture because it led on both
held-out-design groups. The training data, seed, width, and 400-step
schedule matched the expanded model without the added loss.

| Target body and design | Image-only IoU ↑ | Edge loss IoU ↑ | Image-only boundary F1 ↑ | Edge loss boundary F1 ↑ |
|---|---:|---:|---:|---:|
| Known body, known design | 0.7989 | 0.8149 | 0.5867 | 0.6475 |
| Known body, new design | 0.8018 | 0.7928 | 0.5279 | 0.5099 |
| New body, known design | 0.7838 | 0.7809 | 0.5791 | 0.5855 |
| New body, new design | 0.7793 | 0.7619 | 0.4973 | 0.4613 |

Foreground error increased in all four groups. With this loss weight
and seed, the expanded image-only model without the added loss is the
strongest choice for unseen clothing designs.
See the [same-target scores](benchmarks/mpfb-clothes-boundaries.json).

### Rigid equipment on the MakeHuman rig

We authored three stylized designs each for helmets, shields, and swords.
The props followed the head, left forearm, or right wrist. Rendering each
prop separately with a body holdout supplied pose-specific occlusion.
An aligned U-Net trained on 216 layers from six designs and 18 poses.
Each held-out design was scored on six different poses in two views of
the same body. The reference was the neutral layer from the matching view.

| Held-out design | Copy neutral IoU ↑ | Shift by projected attachment IoU ↑ | Learned fitter IoU ↑ |
|---|---:|---:|---:|
| Flared helmet | 0.4395 | 0.6534 | 0.5875 |
| Kite shield | 0.1425 | 0.4963 | 0.3518 |
| Crystal sword | 0.0327 | 0.1603 | 0.1143 |

Shifting by the exact Blender attachment point led for all three
held-out designs. The sword remained difficult because the wrist
changes its angle and the projected blade length varies. In the reviewed
stride frame, the translated sword reached the hand and retained the
neutral blade angle, while the fitted result blurred the blade.
See the [scores](benchmarks/mpfb-props-pilot.json) and
[render and review instructions](MPFB-PROPS-PILOT.md).

### Grip-centered rotation for swords

We used Blender to project the grip, guard, and blade tip for the
existing prop poses. We warped the neutral sprite around its grip
using the reference and destination projections. Target equipment
pixels were used only to score the predictions.

| Method | Held-out sword mask IoU ↑ | Visible blade angle error ↓ | Visible blade reach error ↓ |
|---|---:|---:|---:|
| Shift to the grip | 0.1603 | 23.2° | 1.45 px |
| Shift and rotate around the grip | 0.7081 | 0.75° | 1.38 px |
| Also scale along the blade | 0.7527 | 0.62° | 0.23 px |
| Learned fitter | 0.1143 | 46.7° | 9.35 px |

The held-out crystal sword was evaluated on 12 images. Angle and reach
use the visible tip estimated from the farthest mask pixels from the
projected grip. With rotation and scaling, the nearest visible sword
pixel averaged 1.44 pixels from the grip. Finger occlusion can leave
the exact grip pixel transparent. The same warp reached mask IoU of
0.7735 and 0.7417 on the two known swords. These results use exact
projected prop geometry on one synthetic rig.
See the [scores](benchmarks/mpfb-sword-warp.json).

### Estimating a sword grip from a 2D base frame

We trained a small silhouette-to-grip and blade-vector regressor for each
camera using 18 training poses and the straight sword's projected labels.
We evaluated the held-out crystal sword in 12 pose-and-view combinations.
A reference-calibrated silhouette rule selected the outermost points in
the expected arm-height band. Blender coordinates stood in for manual
marks and a supplied blade angle.

| Method | Mean frame IoU ↑ | Mean grip error ↓ |
|---|---:|---:|
| Marked grip, supplied angle, reference length | 0.7079 | 0 px |
| Silhouette grip, supplied angle, reference length | 0.3954 | 2.98 px |
| Learned grip, supplied angle, reference length | 0.2506 | 4.26 px |
| Learned grip, angle, and length | 0.1335 | 4.26 px |

Exact grip, angle, and length reached 0.7586 with equal weighting per
frame. The earlier sword-warp comparison pooled pixels within each view.
The silhouette rule exceeded this small learned estimator. A grip error
of roughly three pixels substantially reduced overlap for the thin sword
on a 96 × 96 frame. See the [scores](benchmarks/mpfb-sword-grip.json).

### Manual sword attachment on a second body and swing

We rendered six swing frames at 96 × 96 on a taller, broader
MakeHuman body, using the existing crystal sword from a different
camera angle. Grip positions were manually marked on the clean base
images before inspecting the targets. The supplied blade vectors were
marked along the blade in the rendered swing. The same neutral sprite
and warp were used in each comparison.

| Grip and blade guides | Mean frame IoU ↑ | Mean grip error ↓ |
|---|---:|---:|
| Exact grip, exact blade | 0.5705 | 0 px |
| Exact grip, manually marked blade | 0.5195 | 0 px |
| Manually marked grip, exact blade | 0.3032 | 2.78 px |
| Manually marked grip and blade | 0.3089 | 2.78 px |
| Silhouette grip, manually marked blade | 0.0159 | 14.46 px |

Two frames with the sword hand across the torso had zero overlap
using both manual marks. With exact guides, the sprite still differs
in blade width and occlusion from the rendered target. The test
changes body, motion, and camera together.
See the [scores](benchmarks/mpfb-sword-swing.json).

### Matching sword thickness and body occlusion

We used the same six swing frames to compare length-only warping with
two width estimates. A planar affine warp used a projected blade-face
basis. The thickness-aware warp estimated the blade's extent across
its projected axis using its width and thickness, then scaled the
reference across that axis. For the visibility variants, we used an
unoccluded neutral sprite and masked pixels where the posed body's
depth was in front of an approximate blade plane.

| Rig-guided method | Mean frame IoU ↑ | Mean foreground error ↓ |
|---|---:|---:|
| Rotation and length | 0.5705 | 0.2148 |
| Planar width | 0.5353 | 0.1454 |
| Rotation, length, and visibility | 0.5821 | 0.2125 |
| Match projected thickness and width | 0.7075 | 0.1413 |
| Match projected thickness and width, with visibility | 0.7309 | 0.1390 |

With the original manual grip and exact blade geometry, matching width
and thickness increased mean IoU from 0.3032 to 0.3573. On 12 earlier
crystal sword frames, using the same visible reference layer for both
methods, the thickness-aware warp increased mean frame IoU from 0.7586
to 0.8288 without depth masking. Both checks use exact Blender
projections and one sword design.
See the [scores](benchmarks/mpfb-sword-visibility.json).

### Interpolating sparse sword grip marks

We rendered three frames between each of the six earlier swing poses.
The original six paired base and equipment renders had identical RGBA pixels.
For every method the blade angle, length, and width were supplied by
Blender. We reused four manual grip marks and estimated the grip on
15 new frames and the two earlier torso-crossing poses. The four marks
were selected after visually reviewing the original swing, so the
crossing comparison is exploratory.

| Grip source | In-between frame IoU ↑ | Mean grip error ↓ |
|---|---:|---:|
| Per-frame silhouette rule | 0.0028 | 15.37 px |
| Linear interpolation of four manual marks | 0.2059 | 3.05 px |
| Cubic interpolation of four manual marks | 0.3168 | 1.92 px |
| Cubic interpolation of four exact marks | 0.3759 | 1.55 px |
| Cubic interpolation of six exact marks | 0.6150 | 0.54 px |
| Exact grip every frame | 0.7364 | 0 px |

On the two torso-crossing keyframes, cubic interpolation from the four
manual marks reached 0.2776 IoU, compared with 0.0035 for the previous
individual marks using the same blade warp. The six-anchor diagnostic
includes a mark at each crossing pose and is scored only on the new
in-between frames. The test uses one synthetic body and motion.
See the [scores](benchmarks/mpfb-sword-keyframes.json).

### Placing extra grip marks near the hand crossing

Starting from the same four anchor frames, we compared adding two
marks around the torso crossing with adding two marks away from it.
We scored the same 13 frames for every layout by excluding the union
of marked frames. The blade guides were fixed. Exact marks came from
the rig. Noise trials applied independent uniform offsets within
a disk to each mark, shared across layouts, with 24 draws per radius.

| Maximum simulated mark error | Four marks IoU ↑ | Six marks away from crossing IoU ↑ | Six marks near crossing IoU ↑ |
|---|---:|---:|---:|
| 0 px | 0.3608 | 0.4436 | 0.6378 |
| 0.5 px | 0.3596 | 0.4310 | 0.6168 |
| 1 px | 0.3496 | 0.3987 | 0.5827 |
| 2 px | 0.3104 | 0.3308 | 0.4843 |

With exact marks, the two extra crossing anchors reduced mean grip
error to 0.50 pixels versus 1.53 pixels for extra anchors away from
the crossing. The crossing interval itself reached 0.6731 IoU with
nearby anchors and 0.3176 with anchors elsewhere. The locations were
chosen after viewing this one synthetic swing.
See the [scores](benchmarks/mpfb-sword-anchor-density.json).

### Repeating the grip mark comparison on two new motions

We reused the predefined middle- and outer-phase anchor locations
on backhand and overhead motions. The two motions share a second
MakeHuman body and a camera that differ from the original swing.
We used the same crystal sword and 13 unmarked frames per motion.
For clarity, the middle-phase labels refer to the pose plan in both
motions, including the overhead action.

| Motion and maximum simulated mark error | Four marks IoU ↑ | Six with outer marks IoU ↑ | Six with middle marks IoU ↑ |
|---|---:|---:|---:|
| Backhand, exact | 0.3589 | 0.3771 | 0.5226 |
| Backhand, up to 1 px | 0.3330 | 0.3493 | 0.4898 |
| Overhead, exact | 0.3223 | 0.3405 | 0.6139 |
| Overhead, up to 1 px | 0.3027 | 0.3083 | 0.5824 |

With exact keyframe marks, middle placement reduced mean grip error
from 4.04 to 1.03 pixels on the backhand and from 5.69 to 1.00 pixels
on the overhead motion. The extra marks were placed at the planned
start and middle poses before rendering. These tests use simulated
grip marks and exact projected blade guides.
See the [scores](benchmarks/mpfb-sword-anchor-replication.json).

### Learned refinement of a geometrically placed sword

We trained a small U-Net for 400 CPU steps on 72 rendered layers of
the straight and short swords. The model took a 56 × 56 crop around
the starting grip and predicted a bounded displacement and a visibility
mask. Output colors were sampled from the starting sword. Training
included exact placements and perturbations of up to 2.5 pixels,
10 degrees, and 12 percent in blade length.

We evaluated the held-out crystal sword in 63 frames spanning three
unseen swings, two held-out body profiles, and different cameras.
Each method received the same starting layer for every frame and
perturbation condition.

| Starting placement | Geometry IoU ↑ | Refined IoU ↑ | Geometry blade angle error ↓ | Refined blade angle error ↓ |
|---|---:|---:|---:|---:|
| Exact guides | 0.7625 | 0.6332 | 0.84° | 1.85° |
| Up to 1 px, 4°, 5% length error | 0.5872 | 0.5341 | 2.57° | 2.67° |
| Up to 2 px, 8°, 10% length error | 0.4297 | 0.3965 | 4.90° | 5.54° |

Foreground error also increased in every condition. Applying the learned
displacements alone reproduced most of the decline, while applying
only the learned visibility left mask IoU within 0.001 of geometry
alone. The experiment used one training seed and simulated guide errors.
See the [scores](benchmarks/mpfb-sword-refiner.json).

### Learned whole-sword correction

We trained a small model to predict one grip shift, rotation, and
projected length adjustment for the whole sword. Training used the
same 72 rendered layers and 400 steps as the local refiner. We verified
that the starting geometry scores matched the previous run on every
evaluated frame. The correction warps the neutral sword once using the
updated guides.

| Starting placement | Geometry IoU ↑ | Full correction IoU ↑ | Half correction IoU ↑ | Grip-only correction IoU ↑ |
|---|---:|---:|---:|---:|
| Exact guides | 0.7625 | 0.5416 | 0.6701 | 0.5350 |
| Up to 1 px, 4°, 5% length error | 0.5872 | 0.4858 | 0.5515 | 0.4845 |
| Up to 2 px, 8°, 10% length error | 0.4297 | 0.4217 | 0.4277 | 0.4201 |

The full correction moved already exact grips by 0.86 pixels on
average. With moderate perturbations, the half correction reduced
mean grip error from 1.23 to 1.16 pixels and foreground error from
0.2669 to 0.2633. The full correction improved the overhead motion
from 0.4882 to 0.5282 IoU in that condition, while both other motions
lost overlap. This was one seed with simulated guide errors and exact
Blender supervision. See the [scores](benchmarks/mpfb-sword-transform.json).

### Finding the grip with a learned heatmap

We rendered 192 clean frames on three new body profiles with randomized
arm, torso, and wrist poses and cameras. Blender provided grip labels.
A small U-Net learned a grip heatmap from a 40 × 40 crop centered on a
noisy grip estimate. We evaluated 13 unmarked frames from each of
three held-out swings, with exact blade guides. The starting estimate
was cubic interpolation through either four or six rig-derived keyframe
marks perturbed by up to one pixel.

| Mark layout | Interpolation IoU ↑ | Heatmap IoU ↑ | Half correction IoU ↑ | Exact grip IoU ↑ |
|---|---:|---:|---:|---:|
| Four marks | 0.3756 | 0.2574 | 0.3005 | 0.7675 |
| Six marks | 0.5952 | 0.3316 | 0.4420 | 0.7675 |

Starting grip error averaged 3.82 and 0.87 pixels, respectively.
The heatmap raised it to 4.48 and 2.09 pixels. A target-informed
diagnostic found that the heatmap improved mean IoU from 0.1729 to
0.2960 on ten cases with starting errors between three and nine
pixels. For the 39 cases with less than one pixel of error, it
reduced overlap from 0.6830 to 0.3554. These counts include the same
test frames with two different starting estimates. The diagnostic
uses the exact grip to group errors after prediction.
See the [scores](benchmarks/mpfb-grip-heatmap.json).

### Confidence checks for applying grip corrections

We froze the grip heatmap and calibrated a gate on 128 additional
renders from two body profiles. One body fit the rule, and the other
selected its threshold. The gate predicted grip-error reduction from
heatmap spread, peak, probability near the prior, proposed displacement,
and distance to the body outline. It penalized moving an initially
accurate grip. The comparison reused the same 78 cases as the heatmap
experiment and verified identical interpolation and heatmap scores.

| Method | Mean mask IoU ↑ | Mean grip error ↓ | Applied corrections |
|---|---:|---:|---:|
| Interpolation | 0.4854 | 2.34 px | 0 |
| Always apply heatmap | 0.2945 | 3.28 px | 78 |
| Learned confidence gate | 0.3816 | 2.90 px | 45 |
| Require movement toward nearby visible body | 0.4877 | 2.31 px | 3 |

The learned gate improved overlap in 14 of its 45 accepted cases and
worsened it in 29. The outline rule improved one case and worsened one.
A target-informed choice between interpolation and the heatmap would
reach 0.5463 IoU. Calibration used independent synthetic grip offsets
while the test used trajectory interpolation errors.
See the [scores](benchmarks/mpfb-grip-gate.json).

### Calibrating confidence on errors from motion

We generated six new calibration clips on two body profiles and
evaluated the same confidence features with the same frozen heatmap.
Calibration used cubic interpolation through four or six noisy grip
marks, with the two bodies used separately for fitting and threshold
selection. The original 78 evaluation cases and starting scores
matched the previous confidence experiment frame by frame.

| Gate calibration | Mean mask IoU ↑ | Mean grip error ↓ | Applied corrections |
|---|---:|---:|---:|
| Interpolation alone | 0.4854 | 2.34 px | 0 |
| Independent offsets | 0.3816 | 2.90 px | 45 |
| Interpolated motion | 0.4877 | 2.23 px | 19 |
| Simple outline rule | 0.4877 | 2.31 px | 3 |

The motion-calibrated gate improved 11 accepted cases and worsened
seven. It raised six-mark overlap from 0.5952 to 0.6025 and lowered
four-mark overlap from 0.3756 to 0.3728. Calibrating on trajectory
errors recovered the earlier degradation. The overall difference
relative to using interpolation alone was 0.0023 IoU on these
reused synthetic test cases.
See the [scores](benchmarks/mpfb-grip-trajectory-gate.json).

### Frozen confidence gates on two fresh swings

We froze the heatmap, confidence weights, and thresholds before
rendering a diagonal swing and a return cut. The two motions each
used a distinct body profile and camera. Each contributed the same
13 unmarked frames to both keyframe layouts, totaling 52 cases.
All methods received the same simulated marks and exact blade guides.

| Method | Mean mask IoU ↑ | Mean grip error ↓ |
|---|---:|---:|
| Interpolation | 0.4108 | 2.21 px |
| Always apply heatmap | 0.2677 | 2.96 px |
| Gate calibrated on random offsets | 0.3587 | 2.43 px |
| Simple outline rule | 0.4102 | 1.97 px |
| Gate calibrated on motion | 0.4570 | 1.89 px |
| Exact grip | 0.7111 | 0 px |

The motion-calibrated gate changed 11 cases. It improved eight and
worsened one. Its gains were 0.0041 IoU on the diagonal motion and
0.0881 on the return cut. With six marks, it improved mean IoU
from 0.5244 to 0.5783. The same 26 frames appear in the four- and
six-mark conditions. This is a fresh synthetic test with one sword
design and simulated grip marks.
See the [scores](benchmarks/mpfb-grip-gate-fresh.json).

### Visually marked grips on the same two motions

We marked the grip by eye on six clean keyframes per clip, before
reading their exact grip coordinates for this comparison. The clips
had already been inspected for the simulated-mark experiment.
Each method retained the same 52 evaluation cases and exact blade
guides. The 12 visual marks had a median error of 0.98 pixels and a
mean error of 2.40 pixels. Three marks were over five pixels off.

| Method | Mean mask IoU ↑ | Mean grip error ↓ | Applied corrections |
|---|---:|---:|---:|
| Interpolation | 0.2575 | 3.72 px | 0 |
| Always apply heatmap | 0.2211 | 4.09 px | 52 |
| Gate calibrated on random offsets | 0.3167 | 3.47 px | 21 |
| Gate calibrated on motion | 0.3148 | 3.35 px | 11 |
| Simple outline rule | 0.3065 | 3.31 px | 6 |
| Exact grip | 0.7111 | 0 px | — |

The motion-calibrated gate improved eight accepted cases and tied
interpolation in the other three. Both learned gates improved on
interpolation with these marks. Compared with the simulated-mark test,
the random-offset gate accepted more useful corrections. The
evaluation uses one annotator, two synthetic clips, and exact blade
guides. See the [scores](benchmarks/mpfb-grip-gate-manual.json).
