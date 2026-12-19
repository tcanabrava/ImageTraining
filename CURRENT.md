# How equipment fitting works

We fit a transparent equipment layer to each pose of an existing character.
The key question is **what moves together?** A hat follows one point on the
head. Boots can move apart or overlap. A jacket changes shape as the arms
bend. A rigid tool turns around a grip.

Grip Studio supports headwear, grips and rigid motion profiles. The
`infer` command fits garments and footwear using a compatible trained
model. Separate scripts handle geometric shoe placement, multi-part
equipment and automatic palm tracking.

## 1. Establish the reference

Start with clean character frames on a common canvas. For a spritesheet,
the layout identifies each frame’s cell and duration. Use artwork drawn
for the character’s facing.

- **Marked artwork** gives us a point on the item and its matching point
  on the body. A second pair of points also gives direction and length.
- **Aligned artwork** shows how an item fits one pose. The clean reference
  body and its equipment layer occupy exactly the same frame coordinates.
- **Standalone footwear** supplies the appearance of the boots. The fitter
  must find their destination from the target body alone.

## 2. Find where the item belongs and fit its shape

### Hats and helmets

In [Grip Studio](docs/GRIP-EDITOR.md#fit-and-reuse-a-headwear-placement),
mark where the hat sits on one clear frame. The [head locator](scripts/headwear_fit.py)
looks near that mark. It finds the top occupied row and the horizontal
midpoint of a narrow band of silhouette just below the top. An optional
trained locator estimates head motion from image crops.

We add the **change** in head position to the artist’s mark. If the brim
sits four pixels below the crown, it keeps that offset as the head bobs.
Additional marks constrain the search. The editor interpolates marked
rotations around the attachment point. Once reviewed, the track works
for other hats on the same animation and facing.

The optional [pixel-art helmet tracker](scripts/project_garment.py)
uses an aligned standing helmet as its reference. It searches for the
top band of the body in the target frame, matching color and opacity
and favoring small displacements. It translates the original drawing
by whole pixels.

### Boots and shoes

During a walk, one foot can lift while the other stays planted. We have
three ways to handle footwear, depending on the reference.

- **Aligned boots** use the garment method below. The model predicts both
  boots together in each pose, so their spacing and visible shapes can change.
  The optional [boot projector](docs/BOOT_FIT.md) assigns each reference
  pixel to one leg and moves each boot separately. It can correct the fitted
  knees and ankles from small patches of the bare body outlines. In
  `--boot-fit route` mode it checks the ankle positions twice, including
  a check with the camera direction normalized. If either estimate
  reverses the ankles' horizontal order or brings them within a quarter
  of their original horizontal separation, it uses the aligned U-Net
  layer. Otherwise it uses the corrected projection alone.
  For a fixed camera and stationary hips, the optional
  [3D leg fitter](docs/LEG_TRACK.md) estimates the view from the neutral
  landmarks and projects a generic MakeHuman leg at different bends.
  It scores the combined outline of both legs against the bare body,
  allowing the ankles to exchange sides. In `--mode tracked`, it also
  uses later frames to penalize abrupt changes in angular velocity.
  For a matching pair of boots, `--overlap` lets both legs use a pixel
  when the corresponding spot on the other boot is visible. Near a
  side view, it rotates the shin and foot separately around the ankle.
  The [moving fitter](docs/MOVING_LEGS.md) also takes the neutral bare
  body. It follows the waist with a vertical cue from the crown, aligns
  each target to the neutral hips and searches sideways thigh rotations
  as well as forward bends. It refines the joint angles, then moves
  the fitted legs back into the target frame. For turns, an optional
  selector compares the aligned upper-body outline to several neutral
  views and uses the closest one with its own landmarks and artwork.
  With one drawing, the optional [turn fitter](docs/BOOT_TURN.md)
  matches the upper body to rotated silhouettes of a generic body
  across the clip. It turns the hips and fits both legs in that view.
  The optional [foot refinement](docs/FOOT_REFINEMENT.md) pass
  keeps several bends per leg through two rounds of fine adjustment.
  It projects them directly onto the target pixel grid, scores the
  combined leg silhouettes and chooses a sequence of poses that
  balances outline fit against changes in angular velocity.
  It fits a thin surface around each foot and shin to the neutral
  artwork, then moves the drawing's pixels with the surface. Near a
  side view it extends nearby colors into newly exposed areas.
  It mixes this result with the moving fitter in premultiplied RGBA
  at 60% and 40% respectively. If the estimated turn stays within
  8° of neutral throughout, it uses the moving fitter alone.
  The experimental [boot depth pass](docs/BOOT_ORACLE.md) includes
  foot refinement. It fits the boot shells against the neutral
  outline with the legs in the depth buffer and tests three offsets
  along the foot. For each pose it averages the visible shell coverage
  with the existing alpha. It extends nearby colors into new pixels.
  The experimental [boot shape option](docs/BOOT_SHAPE.md) also fits
  two rounded solids per boot. The shoe follows the foot and the shaft
  follows the shin. It compares both models against the neutral drawing,
  penalizing large changes to the solids' starting dimensions. It uses
  the better fit for the depth pass throughout the clip. Ties keep the
  shell.
  The experimental [joint ankle search](docs/BOOT_PROJECTION.md)
  keeps this choice. For rounded boots it takes three finer passes
  over the dimensions, then tests small changes in position and pitch
  for both feet together against each bare frame. Each translation
  fades to zero at the knee. It applies the changes to the depth
  pass and keeps the camera and original leg tracks fixed.
  The optional [leg identity check](docs/LEG_IDENTITY.md) writes
  separate tracks and side masks. It keeps knees, ankles and toes
  together, choosing the path with low acceleration and charging
  more for exchanging sides when the hips are far apart. An isolated
  exchange at either end needs support from the next or previous
  frame. An optional left ankle mark on the frame with the widest
  ankle separation names the two paths. The original boot images
  stay unchanged.
  The [overlap option](docs/LEG_SHADING.md) gives ambiguous boot
  pixels to the leg whose hip appears lower in the downward camera
  view. An experimental shading option also compares the brightness
  of the bare thighs and shins where the projected legs are close.
  It can reverse the labels across the clip if the presumed nearer
  leg is consistently darker.
- **A centered reference** uses a [footwear checkpoint](src/equipment_fitter/canonical.py).
  We center the visible artwork on the training-sized canvas. With the
  `feet` setting, the model can place pixels only in the lower third of
  the body bounds, padded by two pixels. This region limits the search.
  The model still has to infer each boot’s shape and position.
- **A standalone icon** can also use an [offline geometric fit](src/equipment_fitter/geometric_footwear.py).
  It scans the bottom seven rows of the body silhouette for up to two
  separate spans of occupied columns. If both the icon and the body show
  two separate shapes, it pairs them left to right. Otherwise it reuses
  the widest icon piece for each span. It scales each shoe proportionally,
  centers it over its span and aligns its bottom to the local sole.
  Overlapping feet can merge into one span, and a raised foot can leave
  the search band entirely.

### Clothing and other fitted layers

For jackets, trousers, gloves and aligned boots, [inference](src/equipment_fitter/inference.py)
compares the clean target pose with the aligned reference body and item.
A [U-Net](src/equipment_fitter/model.py) predicts the visible equipment
pixels for each frame. This lets a sleeve bend at the elbow while the
rest of the jacket stays on the torso. Pose-conditioned checkpoints also
use supplied joint positions as heatmaps.

The direct model predicts color and opacity together. The reference
transfer model predicts opacity and learns which visible reference pixels
should contribute color to each output pixel. The centered footwear model
uses this same color transfer technique.

The optional [projected skeleton](docs/EQUIPMENT_FOLLOWUP.md) takes
16 normalized joint positions on the neutral body. It fits their
movement against the target outline in both directions. Each clothing
pixel follows nearby bones, with boots tied to shins and feet, pants
to hips and legs, jackets to the torso and arms, and hats to the head.
The projector samples the reference garment at the corresponding
source coordinates. Except in boot routing mode, `--learned` averages
that layer with the aligned model prediction in premultiplied RGBA.

### Shields and multi-part armor

The [offline placement model](scripts/train_mpfb_equipment_fitting.py)
predicts a mount point and projected axes for each rigid part from the
reference guides and the two body poses. A shield follows the forearm.
[Armor](scripts/mpfb_equipment_designs.py) has separate mounts for the
torso, shoulders and, on some designs, thighs. Raising an arm can turn
a shoulder piece independently of the chest.

The [renderer](scripts/measure_mpfb_equipment_variations.py) chooses the
available reference view closest to the predicted orientation, warps each
part to its new axes and combines the pieces in depth order.

### Handheld items

A [rigid motion profile](src/equipment_fitter/rigid_motion.py) stores each
frame’s shift and rotation around the grip. Two marks can also stretch the
drawing along its length. A frame can select a different drawing when the
item turns to show another side.

Grip Studio interpolates between marked frames. Optional point tracking
proposes grip positions and falls back to interpolation when the hand
disappears or neighboring tracks disagree. We can also [recover motion
from an existing equipment animation](scripts/measure_mana_world_chop_transfer.py)
by finding the rotations and shifts that best overlap its silhouettes,
then applying that motion to another item.

For compatible bodies, Grip Studio can [fit the right hand](docs/GRIP-EDITOR.md#fit-and-review-the-right-hand)
from neutral and moving silhouettes. It searches elbow and shoulder
poses and refits the skeleton across the clip, smoothing changes in
wrist acceleration where the outline gives weak evidence. The editor
uses the projected grip, direction, length and width. It flags weak
wrist evidence and disagreements with a second fit. Grip marks up to
four frames apart retain the editor's interpolation between them.
Elsewhere, corrections adjust the fitted motion locally. Tip edits
correct angle and length independently of grip edits.

The [automatic palm fitter](scripts/fit_temporal_palm.py) starts with
a grip and endpoint marked on the neutral artwork. It compares the
neutral body with each frame of an ordered clip to estimate the
right-hand grip and direction.
It refines the pose in rotated hand crops and uses motion continuity to
resolve disagreements between two models. The estimated wrist turn changes
the drawing’s projected length, width and shear. On flat sprites, optional
whole-body estimates help when the hand disappears against the torso.

An optional [correction pass](scripts/palm_residual.py) compares the
predicted pose, body outline and a crop around the grip with earlier
examples. It adjusts position, direction and projected length together.
When the tracker uses a short motion forecast, that forecast takes
precedence.

The [learned corrections](scripts/palm_context.py) also compare a wider
view of the forearm and a close crop rotated to the estimated direction.
On flat sprites, `shared` learns one measure of similarity for all three
corrections. The `context` option learns a separate measure for each.

For an ordered flat clip, the optional [bidirectional pass](scripts/bidirectional_palm.py)
starts with the learned `context` estimates before the short forecast.
If the grip jumps while the outline barely moves, it fits a curve to
the surrounding frames, leaving both ends of the jump out. It keeps
the pose that agrees better with the curve and transfers the estimated
movement and turn to the other frame. It needs at least five frames
and leaves the first and last poses alone.

The `bounded` option adds a [pace estimate](scripts/palm_pace.py) for
several slow steps in a row. It measures the change in the silhouette
relative to two faster steps, then scales grip movement and rotation
together. It checks both playback directions. A [final check](scripts/measure_bounded.py)
accepts this extra correction only if a nearby grip estimate reaches
at least as far in the proposed direction.

The [slowdown correction](scripts/palm_coast.py) can use the last reliable
approach when a clip ends with several small steps. It starts with the
bounded estimate and checks the review scores of the approach and the
current frame. If they indicate a reliable approach and an uncertain
fit, it can carry the last displacement and half the turn forward for
up to three steps. It retains the current projected length and shape.
The `coast` option stops when the accumulated silhouette change exceeds
the last large step. The `cap` option limits the correction to that
step's distance.

Two optional methods learn to correct the capped pose on flat clips.
The [history pass](scripts/palm_history.py) looks at the last three
changes in grip position and direction. It also compares the current
and previous outlines in the same window around the estimated hand.
At the start of each clip it repeats the first observation to fill any
missing history. It adjusts the grip, angle and projected length together.
The `history` method learns from earlier clips. The `paired` method
also learns from [matched clips](scripts/train_wristpair.py) where the
arm follows the same path while the wrist turns the opposite way.

The optional [lookahead pass](scripts/palm_lookahead.py) uses the whole
clip. From the same initial track, it runs the motion corrections and
the paired model in both playback directions. That gives the fitter
two estimates for a hidden hand, one using the approach and the other
using what happens after the hand emerges. A small network compares
nearby motion, how much of the area around the grip lies inside the
silhouette, the review score and disagreement between the estimates.
It weights grip position, direction and projected length separately.
Angles follow the shorter turn between the two estimates. Run
`--method lookahead` on one uninterrupted flat clip at a time.

The optional [grip correction](scripts/palm_gripgate.py) starts from
the lookahead result. It compares the body and hand outlines, the
estimated pose and the disagreement between playback directions with
earlier examples. It estimates the remaining horizontal and vertical
errors and moves the grip. The angle, projected length, width and shear
stay fixed. Use `--method grip_residual` with `--style flat`. The
`--method geometry` variant skips the image crops in this last step.
It uses the estimated pose, neutral marks, outline coverage and motion
in both playback directions. Both options take a single complete clip.

### Optional MakeHuman reconstruction

The [research solver](docs/SKELETON.md) fits a known skeleton to a
neutral body silhouette and one ordered clip. It estimates the body
proportions and camera, then rotates the joints to match each outline.
A second pass fits all frames together, penalizing sudden changes in
angular velocity. A variant also favors a relaxed wrist when its outline
is ambiguous. The moving palm carries the grip and three attachment
axes. Projecting them into the image gives the direction, length, width
and shear for the two-mark equipment fit. The full projection is a
separate experiment on compatible Blender characters. The editor
omits shear and uses positive projected widths.

The optional [elbow search](docs/ELBOW.md) keeps the first solution and
tries five more starting bends with a relaxed wrist. It refits the arm to
the silhouette from each starting point. One selector takes the best
outline match per frame. Another keeps the last two choices so it can
compare changes in speed and direction across the whole clip. Both then
refine the arm and wrist rotations together, keeping the rest of the
body fixed. A further pass checks for frames where every elbow candidate
fits poorly compared with the rest of the clip. It retries the shoulder
from several angles, keeps a clear improvement and refines the clip again.
Use `scripts/fit_elbow.py` for a single compatible clip.

The optional [joint refit](docs/JOINT_REFIT.md) checks for a run of
poor fits between two successful shoulder retries. It interpolates the
shoulder angles and elbow bend across that gap, keeps each frame's
wrist twist, then refines the arm. It accepts the change only if the
clip's outline cost improves.

With or without a gap, the refit then adjusts both arms, the wrist,
torso and stride across the clip. The camera, proportions and bone
lengths stay fixed. A penalty on changes in angular velocity starts
strong and weakens as the projected outline approaches the body mask.
Use `scripts/joint_refit.py` with the original ordered body masks. Its
`--method` selects `joint`, `uniform` or `steady` in order of increasing
wrist smoothing. Two alternatives, `arm` and `smoother`, hold the torso,
other arm and stride fixed. Pass the same method to the projector.

The [adaptive wrist options](docs/ADAPTIVE_WRIST.md) first estimate how
much the outline would change if the wrist turned. The solver discounts
changes that other joints could also explain. Where little evidence
remains, `adaptive` increases the penalty on changes in wrist velocity.
`jerk` instead penalizes changes in acceleration there, leaving more
room for the wrist to turn around. The `pooled` and `pooled_jerk`
variants spread the respective weights evenly over the clip. All
four keep all ten angles free and save the per-frame sensitivity.

The optional [wrist path comparison](docs/WRIST_PATHS.md) starts from
a `jerk` track. When the arm reverses, it tests a smooth wrist path
and a path that retraces the incoming movement. Frames with strong
outline evidence before and after the turn determine which fits better.
The `blend` option moves the wrist halfway toward the selected path
on weak frames between reliable observations. It leaves the original
angles intact when neither path fits well. Use `scripts/refine_wrist_paths.py`
before projection.

The [regularized wrist fit](docs/WRIST_CONSENSUS.md) adds three optional
estimates to the same track. `ridge` penalizes large offsets and swings
when fitting both families, then mixes the winning roll equally with
`jerk`. `cautious` keeps the original path choice but skips gaps shorter
than three frames. It moves a quarter of the way toward smooth paths
and halfway toward reflected ones. `guarded` uses that same gap rule
and weight with the regularized path. The original, unpenalized choice
sets the weight even if regularization changes the winning family.
Each option changes only wrist roll and recomputes the palm guides.

`acceleration` adds a cost on changes in wrist velocity over the
fitted wave. `selective` keeps the jerk fit when all gaps are short.
Otherwise it tries the acceleration fit only when both candidate
families fit within 2° and uses the original blend elsewhere.

### Optional solid sword and axe projection

The [weapon projector](docs/DEPTH.md) uses the fitted palm to rotate a
small 3D model. It starts with a handle and either a blade with a guard
or an axe head with one or two cutting edges. The neutral grip and axis
marks set position and scale. The solver adjusts the sections of the
model until its projected outline matches the neutral equipment alpha.
A prior on handle diameter helps estimate thickness where the outline
alone is ambiguous.

Each part keeps its own thickness as the wrist turns. A depth buffer
selects the nearest surface where parts overlap. Colors come from the
neutral image, extending the nearest opaque color onto unseen surfaces.
The separate body visibility pass can then hide the handle under the
hand. Use `scripts/project_weapon.py` with a saved clip fit.

## 3. Resolve visibility and export

Placement determines where the artwork lands. Visibility determines which
pixels survive. For example, a hand can cover the middle of a correctly
placed handle while both ends remain visible.

- Garment models learn visibility directly in the output alpha.
- The palm and multi-part fitters use a [visibility model](scripts/mpfb_equipment_learning.py)
  to trim the transformed artwork where the body covers it.
- Rigid profiles can put an item behind the body on individual frames.
  Grip Studio’s grip editor also supports manual hide and reveal strokes.

Review the layer over the character, then export the equipment alone.
Sheet exports preserve cell positions and timing. The palm clip fitter
writes one transparent PNG per frame plus `placements.json` with the
transforms and review flags. The original character stays unchanged.
