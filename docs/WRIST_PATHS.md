# Choosing a wrist path after the hand reappears

On 264 layers where earlier body masks could not distinguish two possible
turns, averaging a new wrist path with the [jerk fit](ADAPTIVE_WRIST.md)
raised visible IoU from **53.73% to 61.07%**. The new path alone reached
52.97%. This is an exploratory result on known clips. On six new clips
the blend gained 1.51 percentage points overall, with a small loss on
immediate reversals. Keep the existing fit available.

## A test of lookahead

The two older motion studies contain 48 pairs. In each pair the wrist
starts to follow different paths after frame 7, counting from zero.
For 27 pairs the two ordered body alpha sequences remained byte-identical
for at least one more frame before diverging. The comparison uses every
frame from index 8 through the last identical mask, with both exits
and both designs. That gives 132 frame positions and 264 weapon layers.
Pairs and frame indices enter evaluation only. The solver processes
one clip at a time without motion names, counterpart clips or rig labels.

For a predictor given only the shared prefix and same reference, the
two answers must be identical. By the triangle inequality their mean
absolute direction error is at least half the separation of the two
true directions. Averaging this bound over the sample gives **4.08°**.
Both full-clip fits beat that limit. The previous solver already used
future evidence.

To test this directly, use the other clip's fitted guide for the
identical prefix. Only the later body masks differ. This is equivalent
to supplying the opposite ending to the offline fit. This control
measures dependence on the ending. It does not estimate performance
with no future frames.

| Hidden layers only | Visible IoU | Direction error | Grip error | Axis endpoint error |
| --- | ---: | ---: | ---: | ---: |
| Jerk baseline | 53.73% | 2.39° | 0.63 px | 5.06 px |
| Always take the smooth path | 49.00% | 3.71° | 0.72 px | 7.42 px |
| Always take the reflected path | 43.19% | 6.76° | 0.91 px | 13.43 px |
| Choose by visible fit | 52.97% | 2.87° | 0.68 px | 5.79 px |
| Halfway toward neutral roll | 54.90% | 2.18° | 0.63 px | 4.57 px |
| Blend only on predicted reversals | 57.78% | 1.69° | 0.62 px | 3.66 px |
| Blend with the selected path | 61.07% | 1.20° | 0.61 px | 2.63 px |
| Jerk with opposite ending | 30.79% | 8.93° | 0.95 px | 17.88 px |
| Blend with opposite ending | 30.91% | 8.77° | 0.95 px | 17.58 px |

The [replay report](benchmarks/blender-wrist-paths.json) splits these
results into 128 dip, reach and rise layers and 136 hook and sweep
layers. Use those counts to weight the means. On the first group the
blend improved 78 layers, lost 46 and tied four. On the second it
improved 98 and lost 38. The largest gain was on hidden hook and
sweep reversals, from 46.85% to 64.21%.

## What the two paths represent

1. Start with the jerk track. Search for a reversal in the three
   shoulder and elbow angles. Compare motion over two frames on either
   side. Require at least 5° of joint motion on each side and a cosine
   below −0.8 between the two motion vectors. Use the strongest turn.
2. Keep the previous sensitivity cutoff of 100. Require at least three
   strong observations before and three after the turn. Use their
   estimated wrist angles, plus the turn itself if sufficiently visible.
3. Fit two simple models of wrist roll. Fit a constant, sine and cosine
   by least squares over 61 frequencies from half a cycle to two cycles
   over the clip. One uses signed time relative to the arm turn. The
   other uses absolute time, so the wrist retraces its incoming motion.
   Reject paths outside the joint limits. Pick the smaller root mean
   squared error on strong frames. Keep the original estimate if either
   family lacks a valid fit or the winning error exceeds 2°.
4. Only revise wrist roll on weak frames between strong observations.
   Reproject the palm with all other joints, body shape and camera held
   fixed. The original selector uses the chosen roll directly. The
   blend averages it with the original roll. Neither path uses the
   target weapon mask.

The reflected path assumes symmetric timing. The smooth path can
turn at other times. Both can misrepresent irregular motion. After
the initial selector lost to the jerk baseline on dip, reach and rise,
I inspected roll errors on the older clips and added the equal-weight
blend. The neutral control tests whether simply shrinking roll toward
zero accounts for the gain. The blend and its controls were in place
before seeing the new clips' scores.

## Whole clips

| Replay group | Layers | Jerk | Selected path | Blend | Blend below 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dip, reach and rise | 1,440 | 65.08% | 64.44% | 66.75% | 0 |
| Hook and sweep | 1,440 | 65.17% | 63.20% | 66.46% | 0 |
| Elbow study | 960 | 85.35% | 85.64% | 85.64% | 6 |
| Lunge and return, first two designs | 480 | 88.24% | 87.25% | 87.71% | 0 |
| Lunge and return, six added designs | 1,440 | 88.69% | 88.02% | 88.37% | 0 |

All baseline means and error counts reproduced the prior jerk results.
The first two groups use affine projection. The others use parametric
solids. The last two share poses. All five groups retained zero misses
with the blend. The first two lunge and return designs had 24 losses
and no improvements. On hook and sweep, 294 layers improved and 294
worsened. The largest loss was 39.12 points on the tapered longsword
in `fresh-0/middle/hookreverse-7`.

## New off-center wrist turn

The [new clip configuration](../configs/blender-wrist-paths.json) uses
one additional MakeHuman profile, two cameras, two designs and three
wrist paths sharing one arm motion. At the arm reversal the wrist is
0.06 radians from neutral. Two paths diverge immediately and a third
turns later. The initial comparison was the selector versus jerk.

| Motion | Layers | Jerk | Selected path | Blend |
| --- | ---: | ---: | ---: | ---: |
| Wrist continues | 60 | 81.34% | 83.52% | 86.40% |
| Wrist reverses immediately | 60 | 77.18% | 77.12% | 76.67% |
| Wrist turns later | 60 | 76.36% | 76.36% | 76.36% |
| All | 180 | 78.29% | 79.00% | 79.81% |

The [confirmation report](benchmarks/blender-wrist-paths-confirm.json)
shows that the selector chose different paths for the same immediate
reversal seen from the two views. It declined both delayed cases.
Across all layers the blend improved 26, lost 14 and left 140 unchanged.
Mean direction error fell from 1.28° to 1.14°. Neither method had a
layer below 10%. Repeating the fit on the same temporary renders
reproduced the prediction hash and scores. The motion family, synthetic
body and precise neutral marks limit generalization. These are not
independent measurements of 180 new character motions.

## Use and reproduce

Start with the [single-clip example](JOINT_REFIT.md#use-the-refit)
using `--method jerk`. Then run the following with a new output file.

```sh
python3 -B scripts/refine_wrist_paths.py --track /tmp/refit-track.json --output /tmp/refit-paths.json
```

Pass the new track and `--method blend` to `scripts/project_weapon.py`.
The original estimates remain available. The new track also exposes
`paths` and `reverse_only`. A null decision means no update. Otherwise
the recorded choice is 0 for smooth and 1 for reflected.

Prepare the [adaptive wrist experiments](ADAPTIVE_WRIST.md#running-it).
The confirmation requires Blender, cached MPFB and a RAM-backed
`/tmp`. The two reports are the only persistent benchmark outputs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python3 -B scripts/probe_wrist_paths.py
python3 -B scripts/confirm_wrist_paths.py
python3 -B -m pytest -q
```
