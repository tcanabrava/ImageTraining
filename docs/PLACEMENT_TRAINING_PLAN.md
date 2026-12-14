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
