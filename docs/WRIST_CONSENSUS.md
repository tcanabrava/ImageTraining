# When the visible wrist admits several paths

Penalizing large swings improved mean visible IoU from **84.57% to
85.94%** on eight new synthetic clips. One oblique reversal accounted
for 90% of the gain. Excluding it leaves a gain of just 0.15 points.
On the earlier 264 layers with identical body prefixes, IoU fell from
61.07% to 60.86%. Keep the [previous blend](WRIST_PATHS.md) available.
The penalty can replace one large swing with several smaller, faster
oscillations, with serious errors in the hidden frames.

## What changed

The earlier selector fitted a smooth wave and another wave reflected
about the arm reversal. It chose the smaller residual on frames where
the wrist was easy to see. These experiments retain its eligibility
checks, including the 2° maximum error, the minimum of three strong
observations on either side and the wrist joint limits. An ineligible
clip keeps the original `jerk` estimate. No variant changes the other
nine joint angles, camera, shape, reference marks or visibility model.

- **Blend** moves halfway from the jerk estimate to the selected roll
  in every weak gap bounded by strong frames.
- **Ridge** refits both families on the same strong frames. For each of
  61 frequencies per family it minimizes the sum of squared residuals
  plus `(1.5/12)² offset² + (1.5/20)² (sine² + cosine²)`. This penalizes
  amplitude independently of phase. Use the lowest penalized cost
  among legal paths, falling back to the original selection if needed.
  Move halfway toward that path.
- **Cautious** uses the original fit. Keep gaps of one or two weak
  frames unchanged. For longer gaps move a quarter of the distance
  for a smooth choice and halfway for a reflected choice.
- **Guarded** combines the penalty with the cautious mixing rule.
  The original choice still sets the weight. The track's `decision`
  describes that original test, including all eligible weak frames.

The weights are heuristics. During exploration I compared roll errors
against known generator angles on the older clips. Averaging waves
with partial observations helped hooks and sweeps but hurt dips,
reaches and rises. Short gaps accounted for all changes on lunges
and returns. These observations informed the rules. Only fitted body
tracks enter the predictor. The equipment targets enter after the
predictions are frozen.

## New arc, fixed rules

The [configuration](../configs/blender-wrist-consensus.json) specifies
two body profiles, two cameras, two exits after frame 8, 17 frames
and two designs. The 272 layers share one underlying arm motion.
Each direction error measures the projected weapon axis, which can
differ from anatomical wrist roll. The planned comparison was guarded
against blend. Ridge and cautious isolate the two changes.

| Fit | All layers | Continuing | Reversing | Direction error | Grip error | Endpoint error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jerk | 81.90% | 86.12% | 77.68% | 0.984° | 0.172 px | 2.052 px |
| Blend | 84.57% | 88.97% | 80.17% | 0.701° | 0.168 px | 1.455 px |
| Ridge | 85.94% | 88.96% | 82.92% | 0.497° | 0.161 px | 1.058 px |
| Cautious | 84.36% | 87.72% | 80.99% | 0.659° | 0.162 px | 1.404 px |
| Guarded | 85.02% | 87.71% | 82.34% | 0.556° | 0.159 px | 1.205 px |

In the [new test](benchmarks/blender-wrist-consensus-confirm.json)
guarded gained 0.46 percentage points over blend, improving 58 layers
and losing 29. Its largest loss was 18.59 points. Ridge improved 54,
lost 29 and tied 189. Its largest loss was 0.50 points. All methods
had zero misses and zero layers below 10%. The best mean came from
an ablation. That ranking needs another independent test.

### How much did one clip matter?

Each clip contributes 34 layers. On the second body's oblique reversal
(`fresh-1/angle/arcreverse`) ridge reduced direction error from 2.26°
to 0.77°. The original smooth and reflected fits differed by only 0.19°
in strong-frame error. Removing this clip after seeing the results is
a sensitivity check. All eight clips count toward the main result.

| Sample | Jerk | Blend | Ridge | Guarded |
| --- | ---: | ---: | ---: | ---: |
| Second body, oblique reversal | 78.34% | 72.60% | 82.49% | 80.18% |
| Other seven clips | 82.41% | 86.28% | 86.43% | 85.72% |

The combined rule lost 0.56 points on those seven clips. A repeat
render of both the eight new clips and the six earlier ones reproduced
their manifests, prediction hashes and aggregate scores. The per-clip
results from the repeats also reproduce the pooled means.

## Replay

The [older studies](benchmarks/blender-wrist-consensus.json) reproduced
the previous jerk and blend scores exactly. The first two studies use
affine projection. The others use solids. The two lunge rows share
body tracks. Means weight each layer equally, which gives those tracks
more weight. The hidden subset is already included in the first two rows.

| Group | Layers | Jerk | Blend | Ridge | Cautious | Guarded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dip, reach, rise | 1,440 | 65.08% | 66.75% | 66.80% | 66.93% | 66.97% |
| Hook, sweep | 1,440 | 65.17% | 66.46% | 66.76% | 66.65% | 66.98% |
| Elbow study | 960 | 85.35% | 85.64% | 85.63% | 85.39% | 85.39% |
| Lunge, return, two designs | 480 | 88.24% | 87.71% | 87.71% | 88.24% | 88.24% |
| Lunge, return, six more designs | 1,440 | 88.69% | 88.37% | 88.37% | 88.69% | 88.69% |
| All five groups | 5,760 | 76.31% | 76.98% | 77.06% | 77.15% | 77.25% |
| Hidden subset | 264 | 53.73% | 61.07% | 60.86% | 60.44% | 60.80% |

Guarded improved 728 layers and lost 532 against blend. Mean direction
error went from 0.567° to 0.516° and endpoint error from 1.162 to
1.070 px. All variants retained six layers below 10% and zero misses.
Skipping short gaps undid the lunge and return regression, but on one
feint the same rule threw away an improvement from 40.83% to 80.00%.

On the [six earlier clips](benchmarks/blender-wrist-consensus-repeat.json)
guarded recovered the immediate reversals at the expense of continuing
turns. Those clips were already known before this study.

| Motion | Layers | Jerk | Blend | Ridge | Cautious | Guarded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Continuing | 60 | 81.34% | 86.40% | 86.36% | 84.58% | 84.55% |
| Immediate reversal | 60 | 77.18% | 76.67% | 76.63% | 77.16% | 77.33% |
| Delayed reversal | 60 | 76.36% | 76.36% | 76.36% | 76.36% | 76.36% |
| All | 180 | 78.29% | 79.81% | 79.78% | 79.37% | 79.41% |

## A seven-frame failure

The [frame audit](benchmarks/blender-wrist-gap.json) selects the worst
guarded loss against blend in the hook and sweep study. At frame 5 in
`fresh-0/middle/hookreverse`, longsword IoU dropped from 76.10% to
31.68%. Ridge alone scored 27.29%. Its projected direction error was
5.61° against 0.21° for blend.

Both fits chose a smooth wave. The unpenalized one made half a cycle
over the clip with a 30.44° amplitude. The penalized one made 1.875
cycles with a 9.75° amplitude. Their errors on strong observations were
0.816° and 0.926°. At frame 7 their predicted rolls were +16.23° and
−14.60° before mixing. The true roll was zero. The jerk fit was
already within 0.025° there. Its sensitivity of 58.2 fell below the
cutoff of 100, so neither wave used that measurement.

I tested two changes independently on this case. Force either wave
family, then either include the fitted turn as a strong observation
or keep the original cutoff. Each row moves halfway from jerk toward
that wave. These are retrospective diagnostics on one selected failure.

| Wave | Include turn | Turn IoU | Mean IoU, frames 4–10 | Mean direction error |
| --- | --- | ---: | ---: | ---: |
| Smooth | No | 31.60% | 58.65% | 1.67° |
| Smooth | Yes | 51.15% | 48.84% | 2.17° |
| Reflected | No | 54.94% | 60.49% | 1.12° |
| Reflected | Yes | 70.79% | 55.97% | 1.38° |

Adding the turn improved that frame for both families and hurt both
seven-frame means. A useful next test would penalize angular acceleration
over the entire gap. An amplitude penalty alone leaves the frequency
free to rise. Any such change needs testing on rapid turns as well.

## Use and reproduce

Follow the [wrist path instructions](WRIST_PATHS.md#use-and-reproduce).
The same refinement command now also writes `ridge`, `cautious` and
`guarded`. Select one with `--method` in `scripts/project_weapon.py`.
The original fits remain available.

Use the same [cached studies](ADAPTIVE_WRIST.md#running-it), Blender,
MPFB and RAM-backed `/tmp`. The two confirmation runs remove their
temporary profiles and images automatically. Only JSON reports persist.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python3 -B scripts/score_wrist_consensus.py
python3 -B scripts/inspect_wrist_gap.py
python3 -B scripts/confirm_wrist_consensus.py --replay
python3 -B scripts/confirm_wrist_consensus.py
python3 -B -m pytest -q
```

Append `--verify-repeat` to a confirmation command to check a rerun
against its existing report, including predictions, manifest and scores.
