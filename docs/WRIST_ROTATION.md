# Learning wrist rotation from matched poses

**Adding a relative rotation loss to the 80 × 80 crop model raised mean visible palm IoU from 18.30% to 20.51% on new clips.** Both saw the same training images in the same order. Their mean absolute error in the angle turned by the wrist fell from 31.08° to 24.50°. The 40 × 40 paired model had fewer complete misses. The large difference between seeds and a loss in quarter-view overlap against the previous peak warrant keeping production inference unchanged.

## Comparison

The new set contains two body profiles, two cameras, five motions and four phases. The three wrist sweeps use low, across-body and high arm positions. Advance and recovery move the arm as well. Each of the 80 clean frames appears with the same two palm designs and two model seeds, giving 160 equipment frames and 320 observations. The same motions repeat across views and bodies. This measures transfer to new poses and profiles within the existing Blender setup. It does not test unseen artwork. No shields enter these results.

| Model | New IoU | Turn error | Zero overlap out of 320 | Earlier clips IoU | Earlier turn error |
|---|---:|---:|---:|---:|---:|
| Previous peak | 18.55% | 36.56° | 27 | 16.65% | 45.14° |
| Original 40 | 18.77% | 35.00° | 21 | 16.42% | 31.24° |
| Extra 40 | 18.93% | 33.38° | 15 | 17.80% | 28.13° |
| Paired 40 | 19.95% | 30.02° | **12** | 17.52% | 32.80° |
| Original 80 | 19.26% | 32.89° | 21 | 18.06% | 38.95° |
| Extra 80 | 18.30% | 31.08° | 31 | 17.00% | 38.62° |
| Paired 80 | **20.51%** | **24.50°** | 22 | **19.19%** | **26.51°** |

Original uses the previous shared Cartesian training data. Extra replaces eight rows of each batch with four pairs of matched frames, using only the ordinary geometric objective. Paired adds the relative rotation loss on exactly those rows. The number gives samples per side of the crop. Previous peak is the older per-item predictor. The last two columns replay the already inspected [anatomical supervision clips](PALM_ANATOMY.md) on 192 observations. Their single fixed-arm motion originally prompted this experiment.

Turn error measures the absolute circular difference between predicted and true **changes** in the image-plane angle from first to last frame. It excludes the moving-arm clips. The 48 measured turns on the new set share only 12 distinct body, camera and arm combinations. Mean per-frame direction error across all motions was 12.84° for Paired 80. A consistent angular bias can cancel in the change metric while still hurting overlap. The signed projected turn also varies with camera orientation, so averaging signed rotations can conceal errors.

## Where the gain comes from

* At 80 samples, changing the training examples alone reduced new IoU by 0.96 points. Adding the pair loss recovered 2.21 points relative to Extra 80. Its gain over the same examples was positive for both seeds and all five motions. The same loss at 40 samples gained 1.02 points on the new set but lost 0.28 on the earlier clips.
* Doubling resolution with the pair loss lowered turn error from 30.02° to 24.50°. IoU gained only 0.56 points and complete misses rose from 12 to 22. In the high sweep both models scored 8.95% while Paired 80 missed eight observations versus three for Paired 40.
* Against the previous peak, Paired 80 improved front view from 15.31% to 20.77% and declined in quarter view from 21.79% to 20.25%. Quarter-view turn error improved from 48.64° to 33.59°, still more than twice the front-view error of 15.41°.
* The low sweep shows the clearest response. Paired 80 reduced turn error from 41.18° to 28.63° relative to Extra 80. On the across-body sweep the error rose from 15.10° to 15.59°. Mean transverse grip error there was 13.2 px for Paired 80 versus 4.3 px for the previous peak.

| New visible IoU | Previous peak | Extra 80 | Paired 40 | Paired 80 |
|---|---:|---:|---:|---:|
| Low sweep | 21.11% | 21.46% | 30.18% | 27.43% |
| Across-body sweep | 25.47% | 19.90% | 20.95% | 21.61% |
| High sweep | 4.82% | 6.14% | 8.95% | 8.95% |
| Advance | 28.85% | 26.80% | 22.70% | 27.07% |
| Recovery | 12.50% | 17.20% | 16.97% | 17.47% |

## Why the seeds disagree

After scoring, I [exchanged the final grip positions](../scripts/check_wrist.py) between the Paired 80 runs, retaining direction and length together. These are exploratory combinations on the same images. No target determines the grip choice.

| New clips, axis source | Own grip | Other seed's grip | Same seed's previous peak grip | Initial center error | Refined grip error |
|---|---:|---:|---:|---:|---:|
| Seed 42 | 24.13% | 18.31% | 24.25% | 12.80 px | 8.59 px |
| Seed 43 | 16.88% | 22.01% | 20.12% | 18.44 px | 15.23 px |

The overlap advantage follows the grip when the axes are held fixed. The seed gap is already present in the frozen encoder's crop centers, and both refiners reduce their own mean center error. On the earlier clips, replacing seed 43's grip with seed 42's also improved IoU from 14.47% to 19.19%. Both stages use the same seed in each run, so this cannot isolate the effect of encoder initialization from refiner training.

Using the previous peak grip with the paired axis averaged 22.19% on the new set, but increased complete misses from 22 to 26. It improved across-body overlap from 21.61% to 27.98% and lowered high-sweep overlap from 8.95% to 6.78%. A useful next experiment is to cross encoder and refiner seeds during training and perturb training crop centers by measured localization errors. Keep the paired loss and track transverse grip error and complete misses on new profiles.

The [crop center experiment](CROP_CENTERS.md) crosses the seeds and tests displaced crops on new motions.

## Protocol and checks

The [configuration](../configs/blender-wrist.json) fixes the motions, data mixture, seeds and 800 updates. The [generator](../scripts/render_wrist.py) samples eight arm configurations for each of eight training bodies and three views. It renders three wrist twists for each, yielding 576 clean images and 1,152 labeled design rows. All three distinct phase pairs per design are eligible. The [loader](../scripts/wrist_features.py) checks that the projected shoulder, elbow and wrist remain fixed and keeps design, camera and profile together.

Each [training run](../scripts/train_wrist.py) draws 32 rows per step. The two augmented conditions share all samples and initial weights. For each pair, the dot and signed cross products of the unit axes encode cosine and sine of the turn. The extra term averages one minus the cosine of the turn error, scaled by 0.4. Short projected axes receive less weight. There is no paired input at inference.

Both crops use the same predicted center and 20% canvas width sampled directly from the native body image. Changing the grid also changes how much of the hand each convolution covers. The 40-sample original reproduces both earlier step-800 shared checkpoints exactly. We use a fixed training budget throughout, so scores can differ from earlier validation-selected checkpoints.

The [evaluator](../scripts/measure_wrist.py) freezes all predictions before joining test masks. It renders each selected placement at native resolution and reads the saved alpha pixels back for scoring. Repeating the new-set evaluation reproduced the complete metrics and prediction hash. The replay also checked every previous peak IoU against its recorded value.

## Reproduction

Start with the [palm feature packs and models](PALM_PLACEMENT.md#reproduction), [anatomy clips](PALM_ANATOMY.md#reproduction) for the replay and the [MPFB source cache](MPFB-PILOT.md). Run from the repository root.

```sh
profile=$(mktemp -d)
mkdir -p "$profile/extensions/user_default"
ln -s "$PWD/data/cache/mpfb/mpfb2-2.0.18/src/mpfb" "$profile/extensions/user_default/mpfb"
export BLENDER_USER_RESOURCES="$profile" ALSOFT_DRIVERS=null
blender -b -noaudio -t 4 --factory-startup --python-exit-code 1 \
    --python scripts/render_wrist.py -- 0 1 2 3 4 5 6 7
blender -b -noaudio -t 4 --factory-startup --python-exit-code 1 \
    --python scripts/render_wrist.py -- --fresh
export PYTHONPATH=src
for seed in 42 43; do
  python3 scripts/wrist_features.py "$seed" || exit 1
  for side in 40 80; do
    python3 scripts/train_wrist.py "$seed" "$side" || exit 1
  done
done
python3 scripts/measure_wrist.py
python3 scripts/measure_wrist.py --replay
python3 scripts/check_wrist.py
python3 -m pytest -q
```

[New clips](benchmarks/blender-wrist.json) · [Earlier clips](benchmarks/blender-wrist-replay.json) · [Grip exchanges](benchmarks/blender-wrist-exchange.json)

Local checkpoints, predictions, per-frame measurements and review PNGs are under `runs/blender-wrist/`.
