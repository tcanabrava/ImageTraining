# Does anatomical supervision help palm placement?

**The previous strongest peak retained the highest mean visible IoU on new motion clips.** The [earlier grip and axis combination](PALM_PLACEMENT.md) reduced complete misses but lost 0.40 percentage points of overlap. Auxiliary landmark supervision reduced angular error by 0.71° relative to the matched shared model while losing 0.55 points of IoU. Keep the existing inference path.

## Fresh motion test

The [protocol](../configs/blender-anatomy.json) fixed two new body profiles, two cameras, three motions and four phases each before evaluation. Each of the 48 character images appears with two equipment designs and two model seeds, giving 96 equipment frames and 192 observations. The same motions repeat across cameras and bodies. The images use the existing Blender rendering style and the same two regression designs. These data test pose and profile transfer within that setting. They do not measure performance on new artwork. All results below are palm-only. Earlier overall scores included shields.

| Method | Visible IoU | Grip error | Transverse grip error | Direction error | Zero overlap |
|---|---:|---:|---:|---:|---:|
| Previous peak | 16.65% | 10.45 px | 7.94 px | 20.79° | 14 |
| Previous grip and shared axis | 16.24% | 10.45 px | 7.94 px | 17.82° | 9 |
| Shared Cartesian | 16.28% | 11.51 px | 8.77 px | 17.82° | 17 |
| Shared with anatomical supervision | 15.73% | 11.86 px | 9.22 px | 17.11° | 17 |

| Palm IoU | Advance | Recovery | Wrist twist | Seed 42 | Seed 43 |
|---|---:|---:|---:|---:|---:|
| Previous peak | 26.03% | 7.41% | 16.50% | 16.95% | 16.35% |
| Previous grip and shared axis | 22.07% | 8.62% | 18.03% | 18.53% | 13.95% |
| Shared Cartesian | 21.80% | 9.79% | 17.24% | 19.08% | 13.48% |
| Shared with anatomical supervision | 20.96% | 9.28% | 16.95% | 17.03% | 14.44% |

All 14 baseline misses occurred during recovery. The hybrid improved that motion and wrist twist, but its loss on advance outweighed both gains. The auxiliary head brought recovery direction error down from 30.86° to 28.10° relative to the shared model. Grip error remained 21.10 px. The changes in mean IoU also vary in sign across seeds. The earlier exploratory gain from pairing two models did not hold across these clips.

## The wrist-only control

The twist clip keeps shoulder, elbow and wrist positions fixed while the wrist rotates. The line from the little finger knuckle to the index knuckle follows the projected equipment direction within 0.00041° across all 96 fresh frames. This gives us a way to check the model's response independently of the equipment length or visibility renderer.

The [diagnostic](../scripts/check_palm_twist.py) compares signed first-to-last rotation in image coordinates. Negative is counterclockwise. Each view has just two distinct character sequences. The rows below the predictions are post-hoc controls on the anatomical model.

| Signal | Front | Quarter |
|---|---:|---:|
| Rig direction | −50.08° | −59.83° |
| Previous peak | −15.02° | −4.62° |
| Shared Cartesian | −27.87° | −6.42° |
| Anatomical model | −25.83° | −8.95° |
| Direction from predicted knuckles | −28.09° | −8.74° |
| Reuse first local crop, update encoder features and center | +2.80° | +1.29° |
| Reuse first features, parent and center, update crop | −28.11° | −9.99° |
| Sample each new image at first center, update other inputs | −12.69° | −13.20° |

The model responds to changes in the local crop. Freezing the crop nearly erased its response. A fixed sampling window helped quarter view slightly but worsened front view. These interventions can put inputs out of alignment. They diagnose sensitivity and do not establish that one input alone is sufficient.

The clean image does contain a local signal. With a fixed 40 × 40 **native-pixel** window centered at the mean true grip, the first and last quarter-view body masks differ at 176 and 204 pixels at alpha ≥128. The network samples a wider 115.2 px window into 40 × 40. A mean 14.12 px projected knuckle span during twist occupies only about five samples. The anatomical model's knuckle direction itself barely turns in quarter view, so routing that estimate directly into the renderer would still leave substantial error.

A useful next control is to render several wrist twists per fixed training arm, deliberately varying only that factor. Train a matched pairwise rotation loss and compare two crop scales at identical sampling centers. Reserve additional arm configurations and camera angles first. This test can distinguish inadequate training variation from lost local image detail.

The [wrist rotation follow-up](WRIST_ROTATION.md) measures these effects separately on new arm poses and cameras.

## Training and verification

The [Blender exporter](../scripts/render_palm_anatomy.py) replays the original camera and pose generation for each training body. Reprojecting one attached design reproduced the saved grip and primary vector exactly on all 3,072 poses. Both designs for each pose receive the same seven right-side landmarks, consisting of the shoulder, elbow, wrist and four knuckles.

The [auxiliary head](../scripts/train_palm_anatomy.py) is a linear projection of the 128 shared hidden features. It predicts 2D offsets from the strongest peak. The additional training term is 0.3 times the sum of 20 times smooth L1 landmark loss and 40 times smooth L1 loss on the index-to-little-finger difference vector. There is no landmark input at inference. The shared Cartesian control uses the same initial placement weights, frozen encoder, geometric objective, 800 updates, batch size 32, and sample order. The original validation palm IoU selected step 600 for seed 42 and 400 for seed 43 in both conditions. Validation IoU averaged 22.55% with auxiliary supervision and 24.91% without.

The [evaluator](../scripts/measure_palm_anatomy.py) saves all predictions before joining fresh masks. Native visible scores are computed after reading back 768 exported overlays. A second evaluation reproduced every aggregate and subgroup score. The visibility model and secondary axes are unchanged and retain the prior study's prototype exposure.

## Reproduction

Use the [palm experiment](PALM_PLACEMENT.md#reproduction) packs and checkpoints and the [MPFB pilot](MPFB-PILOT.md) source cache. Run from the repository root.

```sh
profile=$(mktemp -d)
mkdir -p "$profile/extensions/user_default"
ln -s "$PWD/data/cache/mpfb/mpfb2-2.0.18/src/mpfb" "$profile/extensions/user_default/mpfb"
export BLENDER_USER_RESOURCES="$profile" ALSOFT_DRIVERS=null
blender -b -noaudio -t 4 --factory-startup --python-exit-code 1 \
    --python scripts/render_palm_anatomy.py -- 0 1 2 3 4 5 6 7
blender -b -noaudio -t 4 --factory-startup --python-exit-code 1 \
    --python scripts/render_palm_anatomy.py -- --fresh
export PYTHONPATH=src
python3 scripts/train_palm_anatomy.py 42
python3 scripts/train_palm_anatomy.py 43
python3 scripts/measure_palm_anatomy.py
python3 scripts/check_palm_twist.py
python3 -m pytest -q
```

[Fresh motion results](benchmarks/blender-anatomy.json) · [Twist controls](benchmarks/blender-anatomy-twist.json)

Local labels, images, checkpoints, frozen decisions and review layers are in `runs/blender-anatomy/`.
