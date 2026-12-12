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
