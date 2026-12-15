# Training to improve equipment placement

The current workflow fits equipment onto a supplied animation as its own RGBA sheet. The original character is the reference for the fit and the base layer for review. The highest priority is placement on unmarked frames. On The Mana World chop, propagating a correction from one approved frame lowered overlap on the other frames. On the Blender weapon benchmark, supplying the projected weapon axis improved fitting more than supplying the grip alone.

## Experiments for the current data

| Priority | Training experiment | Comparison and test data |
|---|---|---|
| 1 | Freeze the current grip predictor and refine the weapon axis head. Compare endpoint supervision with a grip-relative objective for direction and projected length. The point-guided correspondence work in [MangaNinja](https://arxiv.org/abs/2501.08332) motivates explicit controls over the geometry that governs fitting. | Same starting checkpoint, seed, optimizer steps, and augmentations. Score 192 reserved Blender weapon layers and six authored LPC axe cels. The single LPC clip is a transfer check, with its own results. |
| 2 | Train a model to combine the visual marks with a frozen image-based guide predictor. Compare a framewise model with one that also sees the neighboring estimates. Use noisy simulated grip and tip marks on complete Blender clips. This adapts the trajectory supervision in [AnimeRun](https://arxiv.org/abs/2211.05709) and [CoTracker3](https://arxiv.org/abs/2410.11831) to equipment placement. | Equal mark budget and renderer for both models. Fit on five synthetic clips, select on three clips from a separate body, and score 30 unmarked frames from two further clips with the previously recorded visual marks. Compare against interpolation, the frozen image-based fit, and its three-frame average. |
| 3 | Train a visibility predictor on isolated equipment. Compare with the same model trained on a mixture of isolated and partially pre-cut layers. [LayerInbetween](https://researchportal.hkust.edu.hk/en/publications/layerinbetween-occlusion-aware-stroke-correspondence-and-inbetwee/) treats visibility explicitly during animation. Here the experiment tests preserving cutouts that an artist already drew. | Keep placement fixed. Select checkpoints and alpha thresholds using the same paired Blender validation cases. Score the final visible layers on reserved Blender cases and on the authored LPC axe and two armor examples. Include placement without an extra alpha mask to measure whether masking helps. |

Use unmarked-frame visible IoU as the primary fitting measure. Inspect grip and endpoint errors for the weapon runs and track how many held-out frames improve or worsen. Use the same body frame and geometry when comparing masks. Report synthetic and authored results at their respective native sizes without pooling them.

## Larger training runs after these comparisons

1. **Expand correspondence data.** Render body-only clips with projected grips and axes, multiple source drawings, depth, and visible equipment as separate labels. Match authored LPC and Mana World examples wherever the original layers are available. Reserve whole bodies, designs, motion families, and an asset collection before training. Use the independent asset collection to test whether synthetic pixelization and authored training reduce the style gap.
2. **Learn reference selection and part-specific warping.** Use paired source and target features to select an equipment drawing suited to the pose. For deformable equipment, train bounded part warps before estimating visibility. Hold the placement guides fixed in the first comparison so changes in shape and appearance can be measured. [DACoN](https://arxiv.org/abs/2509.14685) uses multiple references and combines semantic and high-resolution features. [GP-VTON](https://arxiv.org/abs/2303.13756) learns local warps for garment parts.
3. **Test a layer-generation model on the remaining failures.** Where reference selection and bounded warps cannot represent a change of view, train an RGBA output conditioned on the approved equipment and fixed clean frames. Compare it with the best geometric fit under the same guides and reference budget. Measure visible overlap, item appearance, frame-to-frame stability, and preservation of the untouched base layer. [LayerAnimate](https://arxiv.org/abs/2501.08295) motivates separate control for each animation layer.

## Results of the local CPU pilots

| Axis model | Blender sword | Blender axe | LPC axe, direct | LPC axe, source-anchored |
|---|---:|---:|---:|---:|
| Starting hand-conditioned identity checkpoint | 17.90% | 13.96% | 44.15% | 59.65% |
| Endpoint fine-tuning, two-seed mean | 17.66% | 14.24% | 44.85% | 61.59% |
| Direction and length fine-tuning, two-seed mean | 17.53% | 14.36% | 45.89% | 61.78% |

Both fine-tuned variants improved the Blender axe mean slightly while the sword mean fell. An earlier unconditioned checkpoint still leads this series on the synthetic weapon test at 22.29% for swords and 20.21% for axes. On the authored LPC axe, the source-anchored direction-and-length runs scored 62.46% and 61.09%. The existing placement fitter scored 61.20%, so the improvement over the existing fitter is small and varies by seed. The source-anchored variant still requires a marked reference frame.

| Six-mark guide method | Inside sweep | High cross | Pooled |
|---|---:|---:|---:|
| Interpolated visual marks | 12.29% | 24.85% | 18.57% |
| Frozen per-frame guide predictor | 33.09% | 41.12% | 37.11% |
| Existing three-frame smoothing | 35.80% | 46.26% | 41.03% |
| Trained framewise fusion, three-seed mean | 43.35% | 39.14% | 41.24% |
| Trained temporal fusion, three-seed mean | 42.80% | 39.10% | 40.95% |

Fusion improved the inside sweep relative to smoothing and reduced IoU on the high cross. The neighboring predictions did not improve the average over the framewise model. These two evaluation clips share the crystal sword used for the frozen prediction model, and the fusion training uses simulated marks. A larger run needs more motion families, equipment designs, and actual user annotations.

| Visibility method with the same placement | Blender, 384 layers | LPC axe | LPC legion armor | LPC plate armor |
|---|---:|---:|---:|---:|
| Placement with no additional masking | 39.70% | 61.20% | 96.92% | 94.92% |
| Original visibility checkpoint | 40.67% | 61.20% | 82.20% | 81.66% |
| Isolated-only training | 39.93% | 61.20% | 96.92% | 94.92% |
| Mixed pre-cut training | 39.79% | 60.98% | 96.92% | 94.92% |

Both new visibility checkpoints selected a zero cutoff for armor on paired validation, preserving the already cut LPC layers. The gain over the original checkpoint came from preserving the placement, and the pre-cut augmentation did not outperform the matched isolated-only control. The original checkpoint still scored higher on the Blender mean with its longer training budget.

On the means across seeds, no training recipe improved both held-out Blender motions or both weapon categories. The next larger placement experiment is to hold out entire authored motion families and compare training with authored correspondences against an otherwise identical synthetic-only model. Treat visibility as a separate stage and evaluate both isolated and pre-cut input before selecting a policy. Detailed seeds, metrics, and evaluation scope are in [the benchmark record](benchmarks/placement-training-plan.json).

## Reproduce the pilots

From the repository root, with the rendered data and checkpoints documented in [training](TRAINING.md), run the paired axis experiments in Bash or Zsh.

```sh
export PYTHONPATH=src
trial_dir=runs/placement-training-replay
initial=runs/equipment-campaign/handed-identity-42/weapon-guides.pt
baseline=runs/mpfb-equipment-fitting-full/equipment-fit.pt
for objective in endpoint direction-length; do
  for seed in 42 43; do
    result="$trial_dir/axis-$objective-$seed"
    python scripts/train_mpfb_weapon_guides.py --axis-initialize "$initial" \
      --handed --identity-mix 0.15 --pixel-mix 0.35 --axis-loss "$objective" \
      --seed "$seed" --steps 320 --batch-size 12 --threads 3 --output "$result"
    python scripts/train_mpfb_weapon_guides.py --checkpoint "$result/weapon-guides.pt" \
      --baseline "$baseline" --threads 2 --output "$result"
    python scripts/measure_lpc_equipment_fitting.py --checkpoint "$baseline" \
      --weapon-checkpoint "$result/weapon-guides.pt" --output "$result/lpc"
  done
done
```

Train and score the two fusion models with three seeds each.

```sh
PYTHONPATH=src python scripts/train_sparse_sword_fusion.py \
  --output runs/placement-training-replay/sparse-fusion
```

Train each visibility condition and score both with the placement checkpoint fixed.

```sh
export PYTHONPATH=src
pilot=runs/placement-training-replay
for index in 0 1; do
  python scripts/run_equipment_campaign.py --config configs/placement-visibility-pilot.json \
    --index "$index" --threads 2 --artifacts "$pilot"
done
python scripts/run_equipment_campaign.py --config configs/placement-visibility-pilot.json \
  --evaluate --threads 3 --artifacts "$pilot" --output "$pilot/visibility-evaluation"
```

## Authored correspondence follow-up

The [pinned Mana World selection](../configs/mana-world-authored-training.json)
uses the XML animation sequences to pair the clean body, standing equipment
reference, and rendered equipment layer. It contains 223 training
correspondences across six gear designs and 80 validation correspondences
across two other designs. The training correspondences contain 72 unique
clean body frames from one body template. The importer keeps attribution
and checks hashes, timing, empty cels, and reused body artwork. It excludes
the chop action and all three items from the locked chop protocol. It also
checks the clean body cels for exact duplicates of the reserved chop.

The first model ranks rigid placements from the clean character and the
candidate equipment alpha. Training perturbs the fitted static reference
around known poses. One condition scores these candidates against the
authored equipment silhouette. The paired control scores them against a
rigid reconstruction of the standing artwork aligned to that silhouette.
Both conditions use the same authored bodies and pose registrations.
This tests the role of authored shapes in training the ranker.

Validation uses a separate gear design and a track from a training item in
the same action. It selects a checkpoint and a confidence margin for
changing the starting fit. For the chop test, both models use the same
saved donor track and the same 175 candidates per frame. The fitted
equipment is exported before scoring the reserved target. Searching the
same candidates against the target is a separate diagnostic.

| Placement policy | Validation designs, familiar actions | Reserved chop cels |
|---|---:|---:|
| Starting transferred motion | 28.18% | 45.26% |
| Ranker trained against authored masks | 29.15% | 30.89% |
| Ranker trained against rigidly fitted references | 30.15% | 35.60% |
| Best candidate chosen using the scored silhouette | 45.36% | 59.52% |

Each ranker trained for 500 CPU updates and selected step 200. The
authored ranker changed seven of the 16 reserved frames, with one
improvement and four regressions. The rigid-label control changed four
frames, with three regressions and zero improvements. The fixed grid
contained better placements than the transferred motion, but the
learned ranking did not carry over to the unseen action. The validation
set changes equipment designs and shares body poses with training, so its
small improvements do not establish action transfer. The [benchmark
record](benchmarks/mana-world-authored-ranker.json) includes the corpus
split, model hashes, and scores per cel.

```sh
export PYTHONPATH=src
python scripts/prepare_mana_world_correspondences.py --fetch
python scripts/train_authored_pose_ranker.py --supervision authored
python scripts/train_authored_pose_ranker.py --supervision rigid \
  --output runs/mana-world-rigid-ranker
```

## Validation on held-out actions

The follow-up validates on three entire actions, scoring equipment
designs kept out of training. Each fold removes the validation action
and every action that shares exact clean body frames with it. For
example, regular attack and sword stab share body cels in this corpus.
A separate item's track supplies the validation starting pose from the
same action, mirroring the chop benchmark. That track's action is also
excluded from the fold model's training. The final model refits to all
223 training correspondences after selecting its settings.

The two matched rankers use the same inputs, candidate placements,
architecture, and seeds. Each training pair contains a randomly
perturbed starting pose and a nearby candidate. The absolute objective
fits each placement's visible IoU. The relative objective fits the
candidate's change in visible IoU from the starting pose. Both are
judged by the equipment layer selected from the same 175 candidates.

One selection policy maximizes average validation IoU with equal weight
per action and seed. The other also requires each validation action's
two-seed mean to match or exceed motion transfer. A confidence margin
of 1 preserves the starting fit in every frame. The experiment freezes
both policies before using the chop test.

| Starting track and candidate coverage | Validation cels | Starting IoU | Best candidate using the target |
|---|---:|---:|---:|
| Regular attack | 16 | 28.85% | 41.08% |
| Two-handed attack | 16 | 50.17% | 52.78% |
| Walk | 48 | 20.63% | 44.32% |
| Equal-weight validation action mean | 80 | 33.22% | 46.06% |
| Reserved longsword and axe chop | 16 | 45.26% | 59.52% |

Neither training objective improved any validation action at the tested
settings when averaged over the two seeds. At zero acceptance margin,
the best checkpoint for the absolute objective scored 4.09% on the
equal-weight validation action mean. The relative objective scored
3.87%. Both calibration policies selected step 100 and a margin of 1,
reproducing the starting track on all 16 reserved chop cels. The
[benchmark record](benchmarks/mana-world-action-held-out.json)
contains the validation traces, checkpoint hashes, and per-cel scores.

The corpus still uses one body template. The fold models had only 80
to 207 frames to train on, and each fold received an authored donor
track for the validation action. To test whether the ranker can learn
to correct the errors it sees at inference, a follow-up can train on
pairs centered on actual transfers between designs and supervise grip
and equipment axis explicitly.

```sh
PYTHONPATH=src python scripts/train_action_held_out_ranker.py
```

## Training on errors from real equipment transfers

A matched linear regression estimates two grip shifts and one angle
adjustment from body coverage near the proposed grip, the starting
pose, and geometry of the donor and target standing artwork. For
supervision, it fits the correction that gives the best overlap in
the 175-candidate grid. These are silhouette-derived labels.

The transfer condition starts from the same frame and direction of
another equipment design. The jitter condition uses the same
correspondences and donor geometry, with a random displacement and
rotation added to the target item's fitted pose. A second design
with a matching frame was available for only 175 training frames,
143 walk and 32 regular attack. Depending on the reserved validation
action, the model trained on 32, 143, or 175 of those frames.

Both conditions tune the regression penalty and the fraction of the
predicted correction used. The output snaps to the existing proposal
grid, which includes the original transfer. As in the previous test,
one policy maximizes the validation action mean. The other also requires
that each validation action match or exceed its starting IoU.

| Training condition | Best full-correction validation mean | Selected validation mean | Selected reserved chop |
|---|---:|---:|---:|
| Random jitter | 9.06% | 33.22% | 45.26% |
| Actual transfer | 14.91% | 33.22% | 45.26% |

Real errors improved the full-correction mean by 5.86 percentage
points. Both validation policies still selected zero correction.
The transfer fit is deterministic. The jitter row averages two seeds.

| Target-guided diagnostic | Longsword | Axe | Pooled |
|---|---:|---:|---:|
| Starting track | 61.58% | 28.93% | 45.26% |
| Shift only | 65.28% | 41.15% | 53.21% |
| Rotate only | 61.58% | 47.00% | 54.29% |
| Shift and rotate together | 65.28% | 53.75% | 59.52% |
| Wider rigid search from the original benchmark | 84.28% | 82.07% | 83.18% |

The local grid allows shifts of at most eight pixels per axis and
turns of at most 60 degrees. Within it, shifts account for the
longsword gain and turning gives the axe more improvement than
shifting alone. The earlier, wider search used the same reference
art and a different search range and resolution. Its stronger score
shows that proposal coverage and selection both limit this test.
See the [benchmark record](benchmarks/mana-world-transfer-correction.json)
for the candidate-search details and validation settings.

```sh
PYTHONPATH=src python scripts/train_transfer_pose_correction.py
```

## Compare proposal coverage and selection separately

The first experiment uses the Mana World authored corpus and the locked
chop regression test. It gives each method 175 poses per frame and
holds the standing art, transfer pose, and renderer fixed. The local
grid covers up to eight pixels per axis and 60 degrees. The wide grid
covers up to 24 pixels and 120 degrees using fewer steps per unit
distance. The attachment method distributes that budget across the
donor grip and several separated torso-height contour points on the
clean image. These contour points are heuristics. The proposal stage
saves its complete bank before loading any validation target, then
selects the family by the average of three validation actions. It
reports best-candidate IoU and the fraction of frames with a candidate
at 50% or 70% overlap.

The second experiment reads the bank by checksum and keeps the selected
family fixed. It compares geometry scoring against a regularized
pairwise linear ranker. Its features describe the proposed grip's
distance from an attachment point, deviation from the donor pose,
and visible overlap with the clean body. The ranker learns from pairs
on the same frame whose target IoUs differ by at least five percentage
points. Its training includes close alternatives, strongly misplaced
candidates, and the donor pose when it qualifies as a worse candidate.
Training uses only same-action transfers from other designs. Each
validation fold removes the whole action and other actions that reuse
exact clean body cels. The acceptance margin is selected on validation
with a requirement to preserve or improve all three action means.

Run the stages from the repository root after preparing the two Mana
World datasets documented above.

```sh
export PYTHONPATH=src
python scripts/measure_placement_proposals.py
python scripts/train_placement_selector.py --prepare-only
```

The second command trains and saves the calibrated policies without
scoring the reserved chop. To run the regression test, use the same
commands with `--score-chop` on the first and without `--prepare-only`
on the second. Inspect
`runs/mana-world-placement-stages/{geometry,pairwise}/<case>/equipment.png`
over the existing `runs/mana-world-chop-transfer/<case>/base.png`, or
open the exported composite. Paths in braces denote the two selectors.

| Proposal family | Validation action mean best IoU | Reserved chop best IoU |
|---|---:|---:|
| Current local grid | 46.06% | 59.52% |
| Wider grid at the same candidate count | 41.59% | 55.72% |
| Clean-body contour attachment points | 45.93% | 58.18% |

Validation selected the local grid. Both selection methods kept the
original track on all 16 reserved frames, scoring 45.26% mean visible
IoU with a 14.26 percentage point gap to the best candidate in each
list. See the [pilot record](benchmarks/mana-world-placement-stages.json)
and the [paper library](../papers/README.md#placement-proposals-and-candidate-selection).

The pilot uses one body template. For an independent follow-up, use the
projected attachment annotations in the Blender renders as a separate
diagnostic condition and compare them with landmarks predicted from
clean frames. Keep the 175-candidate budget and reserve whole body
templates, motion families, and equipment designs. Score provided rig
landmarks and automatic landmarks separately. Validate both proposal
coverage and the selected fit on more than one equipment category.

## Train attachment heatmaps from Blender landmarks

The [attachment configuration](../configs/blender-attachment-shortlists.json)
assigns distinct base designs to training, validation, and test. The
model predicts spatial heatmaps for the projected mount and the end
of the primary attachment axis. It sees the clean target and neutral
reference frames, two projected source points, and the equipment
category. Training covers swords, axes, and shields with a horizontal
reflection augmentation. The checkpoint uses mean validation landmark
error. The reserved standalone variation renders supply two additional
body profiles, six posed states, and a distinct held item per category.

The scorer compares 175 poses per frame. The old local grid, wide
grid, and contour method all start from the existing frozen Blender
placement checkpoint. The learned bank keeps 35 candidates around
that starting guide and puts up to 140 around heatmap estimates and
secondary peaks. All four use the same neutral artwork, projected
affine renderer, and starting guide for width and shear. The legacy
checkpoint has seen proportion variants based on the test prototypes.
Those prototypes are excluded from training the new heatmaps.

Best-candidate overlap is scored against the Blender layer before
occlusion, which isolates proposed geometry. A separate top estimate
uses the same frozen visibility model as the starting placement and
reports visible IoU. The scorer exports the full proposal banks
before opening the Blender targets and saves equipment-only PNGs for
review.

```sh
export PYTHONPATH=src
python scripts/train_attachment_shortlists.py
python scripts/measure_attachment_shortlists.py
```

Two CPU runs used 9,216 training examples from eight body profiles
and 144 validation examples from two others. The reserved test
contains 72 frames across two additional bodies and three distinct
equipment designs. The best starting-grid comparison and the direct
visible placement are shown separately below.

| Category | Best local candidate | Best learned candidate | Starting visible fit | Direct learned visible fit |
|---|---:|---:|---:|---:|
| Sword | 35.34% | 38.29% | 9.92% | 10.39% |
| Axe | 36.64% | 35.19% | 11.23% | 7.00% |
| Shield | 79.87% | 80.30% | 70.84% | 64.51% |
| All 72 frames | 50.62% | 51.26% | 30.66% | 27.30% |

The wide and contour banks reached 40.27% and 46.10% on
best-candidate overlap. Providing the exact projected mount and
primary axis reached 66.07% with the same renderer. The modest mean
gain in candidate coverage was consistent across the two seeds.
It came primarily from the sword. The results are in the
[benchmark record](benchmarks/blender-attachment-shortlists.json).

### Fit the axis relative to the predicted grip

The follow-up freezes the grip heatmap, the original endpoint
heatmap, and the shared image features. A new head samples those
features at the predicted grip and uses pooled context to predict
an axis vector relative to the source reference. The loss combines
coordinate error, direction error, and projected length error. Both
seeds trained for 320 updates on the original split. Checkpoints
were selected on validation landmark error, then evaluated using
the same 72 test frames and the same 175-candidate policy.

```sh
export PYTHONPATH=src
python scripts/train_attachment_shortlists.py --steps 320 \
  --axis-initialize runs/blender-attachment-shortlists \
  --output runs/blender-attachment-relative-axis
python scripts/measure_attachment_shortlists.py \
  --output runs/blender-attachment-relative-axis
```

| Category | Direct visible IoU, original heatmaps | Direct visible IoU, relative axis | Best candidate IoU, original | Best candidate IoU, relative axis |
|---|---:|---:|---:|---:|
| Sword | 10.39% | 11.90% | 38.29% | 37.32% |
| Axe | 7.00% | 11.13% | 35.19% | 36.13% |
| Shield | 64.51% | 70.41% | 80.30% | 81.95% |
| All 72 frames | 27.30% | 31.15% | 51.26% | 51.80% |

Both relative-axis runs beat the legacy starting fit of 30.66%
when applied directly. The mean projected length error fell from
30.84 to 15.62 pixels, while the mean angle error rose from 14.08°
to 19.61°. Grip error and the starting candidate grid were unchanged.
The [benchmark](benchmarks/blender-attachment-relative-axis.json)
records both seeds and verifies the frozen parameters.

### Select direction and length independently

The four combinations use direction and length from either the
original heatmaps or the relative-axis model. Both models supply
the same grip. The four combinations and the starting fit use the
same reference artwork, affine renderer, and visibility model.
This tests the direct placement decision. It does not expand or
rescore the 175-candidate shortlist.

Select one combination for all equipment by visible IoU on the 144
validation frames. Also evaluate a policy that selects a combination
for each category on its own 48 validation frames. The script freezes
both decisions before evaluating the 72 reserved frames and saves
equipment-only PNGs for the category-specific policy.

```sh
PYTHONPATH=src python scripts/measure_attachment_axis_components.py
```

| Direction and length | Validation visible IoU | Reserved visible IoU |
|---|---:|---:|
| Starting fit | 35.31% | 30.66% |
| Heatmap direction and length | 30.86% | 27.30% |
| Relative direction and length, selected globally | 31.79% | 31.15% |
| Heatmap direction and relative length | 31.73% | 31.48% |
| Relative direction and heatmap length | 30.74% | 26.92% |
| Validation-selected combination per category | 32.32% | 30.24% |

Validation selected the heatmap-direction hybrid for shields. It
improved held-out shield IoU from 70.41% with the relative head
to 72.21%. The category policy lost accuracy on the axe, for which
it selected the original heatmaps. Its pooled score fell below
the starting fit. Each category had one validation design.
The [benchmark](benchmarks/blender-attachment-axis-components.json)
includes the per-frame scores across both seeds.
