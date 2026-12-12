# MakeHuman clothing pose pilot

The Blender script authors and validates a pair of boots, pants, a jacket,
and a hat using MPFB's MakeClothes matching service. It writes the
MakeHuman clothing bindings and Wavefront meshes, loads them back onto the
rigged body, and checks that every garment has an armature modifier. The
garment meshes are simple shells derived from the MakeHuman body and its
clothing helper geometry.

Use the MPFB v2.0.18 isolated Blender profile described in the
[pose pilot](MPFB-PILOT.md). From the repository root, render and train with
the following commands after setting up the profile.

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 4 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_clothes.py
PYTHONPATH=src python scripts/train_mpfb_clothes.py
```

The render produces one neutral reference, 28 training poses, and 10
evaluation poses. Each has two orthographic views. Each view has an
unclothed base and four 96 × 96 RGBA garment layers. A body holdout masks
occluded garment pixels from each layer.

The fitter takes the target body, neutral body, and one neutral garment
layer from the same camera. Its training manifest contains only the 28
training poses and neutral references. The 10 evaluation poses use the
same body, garment designs, and cameras. This measures transfer to new
poses for known garments.

The model checkpoint, authored MakeClothes files, and Blender scene are
under `runs/mpfb-clothes-pilot/`. The evaluation ZIP in
`holdout-evaluation/layer-review.zip` contains the original base, predicted
equipment, neutral reference, target equipment, and verified composite
for every evaluated garment layer.

## Clearance after posing

Set `MPFB_CLOTHES_RUN=runs/mpfb-clothes-clean` and `MPFB_CLOTHES_CLEAN=1`
for both commands to repeat the pilot with the boots, pants, and jacket
matched to their source surfaces before adding clearance. A Blender
Displace modifier adds clearance after the armature deformation. The hat
keeps its existing fit. The camera, joint angles, seed, model, and
training schedule are shared with the original pilot.

To evaluate the original weights on the cleaned renders, run the following
in the project Python environment.

```sh
MPFB_CLOTHES_RUN=runs/mpfb-clothes-clean PYTHONPATH=src \
    python scripts/train_mpfb_clothes.py \
    --checkpoint runs/mpfb-clothes-pilot/training/last.pt \
    --evaluation original-weights
```

## Expanded clothing benchmark

The expanded render adds two garment variations per category, two
additional body shapes, and poses with deeper leg bends and arm reaches.
Training uses eight designs, two body shapes, and 18 poses. Evaluation
uses six distinct poses with four combinations of body and design
familiarity. The third body shape and the four held-out designs are
omitted from training. The fitter receives one neutral reference for the
requested design on the target body in the same camera view.

Run these commands from the repository root with the isolated MPFB
profile. The MakeClothes base-mesh cross-reference cache reduces asset
authoring time and is optional.

```sh
ALSOFT_DRIVERS=null BLENDER_USER_RESOURCES="$profile" blender -b -noaudio -t 8 \
    --factory-startup --python-exit-code 1 --python scripts/render_mpfb_clothes_expanded.py
PYTHONPATH=src python scripts/train_mpfb_clothes_expanded.py
```

The authored meshes and renders are in `runs/mpfb-clothes-expanded/`.
The comparison and review ZIP cover all six held-out poses for every
evaluated garment, camera, and body.

## Fitting with projected joints

The expanded renderer records the projected head, neck, shoulders,
elbows, wrists, hips, knees, ankles, and toe joints in the target image.
The joint-conditioned fitter adds a heatmap for each of the 16 joints
to the existing aligned body and reference inputs.

```sh
PYTHONPATH=src python scripts/train_mpfb_clothes_expanded.py \
    --name joints --config configs/train-mpfb-clothes-joints.json
```

For inference, each target frame's layout entry must include a `joints`
object with the same names as the generated `joints.json` files. Its
values are normalized image coordinates with the origin at top left.
This pilot uses joints projected from Blender. Other 2D assets would
need compatible joint annotations or estimates.

## Training with an explicit edge loss

The boundary experiment uses the expanded dataset and the image-only
fitter. Its additional loss matches the local alpha transitions in the
predicted and target layers. The weight is 0.5. The original alpha,
color, and premultiplied losses remain part of the objective.

```sh
PYTHONPATH=src python scripts/train_mpfb_clothes_expanded.py \
    --name boundaries --config configs/train-mpfb-clothes-boundaries.json
```
