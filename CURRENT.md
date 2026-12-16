# How the current palm fitter works

The [clip fitter](scripts/fit_temporal_palm.py) places an RGBA equipment layer in
the character’s right hand. It processes one uninterrupted clip in playback
order. The character pixels, poses and frame order stay unchanged.

The default method is **`track`** for both shaded (`studio`) and flat (`flat`)
sprites. Flat sprites also support a full-body fallback, a learned blend and
short motion forecasts.

## Shared passes

1. **Define the attachment.** The clean neutral body, unoccluded artwork and
   clean animation frames share a square canvas. Two marks on the neutral
   artwork define the grip and an endpoint. Their difference gives the
   reference direction and projected length.

2. **Locate the palm.** A model compares the neutral and current bodies to
   find the hand. A [spatial model](scripts/train_dense_palm.py) combines
   whole-body context with a detailed crop. It places the grip at the
   probability-weighted center of a heatmap and uses the same probabilities
   to gather features for predicting direction.

3. **Refine the pose.** The [local model](scripts/refine_palm.py) reads the
   palm at the predicted angle and at offsets of ±0.16 radians. It combines
   the three estimates in canvas coordinates to correct the grip, screen
   direction and 3D orientation. Flat mode preserves alpha and replaces
   shading with constant gray for this pass. Studio mode keeps the shading.

4. **Track through the clip.** Two independently trained copies of the models
   produce a pair of estimates per frame. Where they agree, the
   [tracker](scripts/temporal_palm.py) takes their midpoint. Where they
   disagree, it considers both estimates and their midpoint. Dynamic
   programming favors a path with small changes in velocity and rotation.
   Clips shorter than three frames use the midpoint throughout.

5. **Project the artwork.** Comparing the estimated palm orientation in the
   neutral and current frames gives the change in projected length, shear
   and signed width. These join the grip and screen direction in a single
   2D transform. This lets the artwork shorten as it turns away from the
   viewer.

## Choosing a pose on flat sprites

When the hand crosses the torso, its outline can disappear. The
[full-body models](scripts/arm_fit.py) use the neutral and current silhouettes
to estimate the pose from the rest of the body. One also learns shoulder,
elbow and wrist locations during training. Each model produces a direct
estimate and a locally refined estimate. Together with the tracked pose,
that gives five candidates.

| Method | Which pose reaches the renderer |
|---|---|
| `track` | The tracked pose from the shared passes. |
| `interior` | The direct arm model estimate if the tracked grip lies well inside the silhouette. Otherwise the tracked pose. |
| `consensus` | The same interior rule, with a learned review score from all five candidates. |
| `joint` | A learned blend of the five candidates, using the same weights for grip and orientation. |
| `routed` | The joint blend except where a motion forecast corrects the interior estimate. There it uses the complete corrected pose. |

**Interior test.** Center a disk on the predicted grip with a radius of 2.2%
of the canvas width. Every pixel whose center lies inside the disk must have
alpha of at least 128. This measures distance from the outline. It cannot
tell which body part is in front.

**Joint blend.** The [weighting model](scripts/palm_consensus.py) checks body
alpha around each grip, projected shape, disagreement between candidates and
changes in motion. It averages unit directions separately from lengths so
angle disagreement does not shrink the artwork.

**Motion forecast.** After four frames of agreement along a curve, a sudden
divergence in grip estimates can trigger a forecast for up to two frames.
The fitter checks speed, direction and distance before moving the grip
toward the forecast. It also extends the recent turn when the angles are
consistent.

## Review and export

The learned reviewer prioritizes frames for inspection in `consensus`,
`joint` and `routed`. It estimates difficulty for the interior rule. Its
score never changes the pose. The tracker flags large disagreements between
the two model copies. The interior method also flags every substitution.

Identical silhouettes can hide a wrist turn. Optional corrections can pin
a stationary grip or interpolate the shorter turn between two supplied
screen angles. The fitter applies these corrections before rendering.

The [renderer](scripts/fit_local_palm.py) warps the neutral artwork once per
frame. A [visibility model](scripts/mpfb_equipment_learning.py) reduces alpha
where the body hides the layer. The output is one aligned, equipment-only
PNG per frame and a `placements.json` file with transforms and review flags.
