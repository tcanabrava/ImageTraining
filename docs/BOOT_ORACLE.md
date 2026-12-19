# How much does a perfect skeleton buy us?

On a new [bank and reversal](../configs/blender-turn-bank.json), the
[refined fitter](FOOT_REFINEMENT.md) reached **71.86% visible pair IoU**.
Supplying the projected Blender joints raised it to **74.44%**.
A different renderer using estimated poses reached **78.24%**.
This makes boot shape and visibility worth improving even when the joints
are accurate. The diagnostic substitutions below measure this particular
transfer method. They give no upper bound for other renderers.

## Controlled comparison

We held the fitter at `e47fcd5` with `--refine-feet --leg-occlusion`.
It combines 40% of a moving joint warp with 60% of a surface transfer.
The two branches normally estimate different leg poses. Changing the
exported joint coordinates alone leaves the equipment pixels unchanged.

Each clip contains 12 frames from a fixed camera, one neutral body with
landmarks, one aligned reference per boot design and bare body targets
at 96 × 96. We removed side colors from the input art. The four replays
are Hop, Planted, Push and Shadow, with 35 body and camera combinations.
The scorer checks their foot error and both IoUs against the previous
[report](benchmarks/foot-refinement.json). We used Hop for exploration.
We fixed the new depth method before rendering Bank, which adds one
body, five views and 180 layers. Views repeat the same poses. Each
design repeats the motion. There are five distinct motion sequences.

| Inputs and transfer | Replays, 1,260 layers | Bank, 180 layers |
|---|---:|---:|
| Frozen 40/60 blend | 72.89% | 71.86% |
| Exact joints in the 40% warp alone | 73.72% | 73.26% |
| Exact 2D joints in both branches | 73.97% | 74.44% |
| Also supply rig angles and yaw | 76.21% | 75.72% |
| Exact joint warp and actual Blender garment motion | 77.28% | 77.15% |
| **New depth blend, estimated pose** | **77.22%** | **78.24%** |

The middle four rows use privileged target data only in the scorer.

- **2D joints.** Replace the positions in the joint warp. On the
  surface, distribute the error at the hip, knee, ankle and big-toe
  base along each bone, using each vertex's rest position and skinning
  weights. This corrects the attachment positions while retaining the
  fitted orientation around the bones. In Shadow this actually reduced
  pair IoU from 69.88% to 69.73%.
- **Rig.** Also replace yaw, thigh bend, lateral bend, knee and foot
  pitch with the scripted values, then anchor the projections as above.
  The generic leg still has no separate toe curl. With only the hips
  aligned, the largest joint residual before correction was 0.38 px
  or less across the five motions.
- **Garment.** Export corresponding vertices from the evaluated Blender
  boots at rest and in the target pose. Feed their projected motion
  through the same inverse warp of the neutral image. Even this warp
  has to handle unseen surfaces and displacements at boundaries.
  It gets no target boot colors or alpha.

## Where the pixels went

We repeated every Blender pose with the body hidden. We required
identical projected landmarks in the two renders. The boots can still
occlude one another. We also rasterized the actual garment triangles
alone on a 3× grid. On the replays this projection reached **98.02%**
IoU against the isolated boots but only **83.44%** against the visible
boots. Of 32.30 extra pixels per layer, 31.88 lay on boot regions hidden
by the body. Edge sampling explains part of the remaining disagreement.

The fitted model has additional errors. We split its foreground
mistakes into pixels inside the isolated boot but absent from the
visible target, and pixels outside both. A miss is a visible target
pixel absent from the prediction.

| Average pixels per layer | Hidden by body | Outside boot | Missed |
|---|---:|---:|---:|
| Replays, frozen | 12.83 | 18.64 | 26.85 |
| Replays, depth blend | 7.03 | 13.69 | 26.03 |
| Bank, frozen | 12.62 | 17.69 | 25.66 |
| Bank, depth blend | 7.26 | 12.76 | 21.86 |

The main replay gain was removing excess pixels. Missing visible
pixels are now the largest category. IoU here uses a threshold of
128 on byte alpha and is averaged over layers.

## A practical change

The original shell fit could adjust shaft height, thickness and lateral
spacing. Its silhouette included areas that should disappear inside or
behind a leg. Testing depth with that same shell alone scored just
66.40% on the replays. A better fit for the neutral view was necessary.

The [new pass](../scripts/boot_visibility.py) fits both shells against
the neutral image with the legs present in the depth buffer. It tries
a shared shift of −2, 0 or +2 cm along the heel-to-toe axis, in addition
to the existing 72 combinations. It projects the chosen geometry with
the estimated pose. At each of nine subpixel samples, the nearest
triangle determines whether boot or bare leg is visible. The final
alpha averages that coverage and the frozen prediction. Existing RGB
is preserved wherever possible. Newly covered pixels borrow the nearest
available color. We scored silhouettes and side ownership only.

To separate these choices we reran the same 50/50 blend with each
combination. The controls use the same subpixel grid and objective,
including when the legs are omitted. This breakdown is retrospective.
The full method was fixed before Bank.

| Extra shell in the blend | Replays | Bank |
|---|---:|---:|
| Neither leg depth nor longitudinal shift | 70.28% | 71.40% |
| Longitudinal shift only | 72.83% | 72.89% |
| Leg depth only | 73.30% | 74.14% |
| Both | 77.22% | 78.24% |

The two changes worked best together. Simply averaging in a second
silhouette hurt the frozen baseline. The new blend improved mean pair
IoU on all 35 replay clips and all five Bank views. It improved 148
Bank layers and hurt 32. The worst single layer across all studies
lost 20.34 points at `shadow/traveler/left-89/arc-02/boots-ankle`.
Even there foot error was only 0.41 px. Side IoU rose from 68.97%
to 73.20% on the replays and from 65.85% to 71.35% on Bank. The
underlying leg tracks stayed fixed. Side errors at crossings remain.

| Visible pair IoU | Frozen | Depth blend |
|---|---:|---:|
| Hop | 76.28% | 78.58% |
| Planted | 74.31% | 78.50% |
| Push | 72.79% | 76.98% |
| Shadow | 69.88% | 75.51% |
| Bank | 71.86% | 78.24% |

These boots were authored from the MakeHuman body surface. Its geometry
is unusually favorable to a shell model. The same three cuts occur in
every motion. This evidence does not establish transfer to different
illustration styles, asymmetric boots, or artist-drawn characters.
The [follow-up study](BOOT_SHAPE.md) measures missed pixels on four
new designs and tests fitting a separate shoe and shaft to the drawing.

## Run it

Use the [one-view setup](BOOT_TURN.md). `--boot-depth` includes
`--refine-feet` and uses the full blended transfer. It is slower and
cannot be combined with `--surface-only`. The no-turn fallback and
the default fitter are unchanged.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/project_boot_turn.py --boot-depth --leg-occlusion \
  --source neutral/base.png --joints neutral/joints.json \
  --art neutral/boots.png --output tracked poses/*.png
python3 -B scripts/score_boot_oracle.py
python3 -B -m pytest -q
```

The [evaluator](../scripts/score_boot_oracle.py) needs the expanded
clothing cache, Blender with MPFB and a C++ compiler. It uses temporary
space for one motion at a time. The [JSON report](benchmarks/boot-oracle.json)
calls the frozen fit `base`, exact anchors `anchored`, the rig control
`rig`, the actual garment transfer `mesh` and the new blend `hybrid`.
`mesh_mask` directly rasterizes the exported triangles. `isolated` is
the second Blender render.

Open `runs/boot-oracle/review.html` locally. Select **bank** and
**Best gain** to see a 32.19-point improvement, or **shadow** and
**Worst loss** to inspect the profile failure. Purple marks predicted
pixels present only when the body is hidden.
