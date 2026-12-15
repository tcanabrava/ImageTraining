#set document(title: "Fitting equipment to existing 2D game spritesheets")
#set page(paper: "a4", margin: (x: 24mm, top: 21mm, bottom: 21mm), numbering: "1")
#set text(font: "Libertinus Serif", lang: "en", size: 11pt, fill: rgb("#182329"))
#set par(justify: true, leading: 0.53em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(fill: rgb("#164849"))
#show heading.where(level: 2): set text(fill: rgb("#164849"))
#show figure.caption: set text(size: 9.5pt)

#let ink = rgb("#182329")
#let muted = rgb("#45595d")
#let accent = rgb("#196F70")
#let light = rgb("#ebf0f0")
#let walk = json("/docs/benchmarks/lpc-tool-motion-corrections.json")
#let body-transfer = json("/docs/benchmarks/lpc-tool-body-transfer.json")
#let swing-calibration = json("/docs/benchmarks/lpc-tool-swing.json")
#let swing = json("/docs/benchmarks/lpc-swing-two-point-marks.json")
#let assistance = json("/docs/benchmarks/lpc-swing-mark-assistance.json")
#let mana-transfer = json("/docs/benchmarks/mana-world-chop-transfer.json")
#let mana-corrections = json("/docs/benchmarks/mana-world-sparse-corrections.json")
#let blender-equipment = json("/docs/benchmarks/mpfb-equipment-variations.json")
#let blender-examples = json("equipment-fitting-figures/blender-equipment-scores.json").samples
#let original-sword = json("/docs/benchmarks/mpfb-sword-anchor-density.json")
#let replicate-swords = json("/docs/benchmarks/mpfb-sword-anchor-replication.json")
#let studio-trial = json("/docs/benchmarks/grip-editor-overlay-trial.json")

#let pct(value) = {
  let tenths = int(calc.round(value * 1000))
  str(calc.quo(tenths, 10)) + "." + str(calc.rem(tenths, 10)) + "%"
}
#let result-table(columns, ..cells) = table(
  columns: columns,
  inset: (x: 7pt, y: 5pt),
  align: (col, row) => if row == 0 { bottom } else if col == 0 { left } else { right },
  stroke: (x: none, y: 0.45pt + light),
  fill: (_, row) => if row == 0 { light },
  ..cells,
)
#let panel-headings(..labels) = grid(
  columns: (1fr, 1fr, 1fr, 1fr),
  align: center,
  ..labels.pos().map(label => text(size: 8.5pt, fill: muted, weight: "semibold", label)),
)
#let walk-example = walk.scores.at("hammer-west").two_frame_edits
#let second-body-example = (
  body-transfer.results.at("pickaxe-west").one_frame_shift.per_frame_iou
    .at(body-transfer.scored_frames.position(index => index == 5))
)
#let swing-hammer = swing.results.west.hammer.scores

#align(center)[
  #text(size: 26pt, weight: "bold", fill: ink)[Fitting equipment to existing#linebreak()2D game spritesheets]
]
#v(4pt)

#block(inset: (x: 12pt, y: 9pt), fill: light, width: 100%)[
  *Abstract.* We study how to fit equipment artwork across the poses and views
  of an existing 2D character animation. The system exports an aligned RGBA
  spritesheet containing only the equipment. The source character art and
  animation timing are preserved. Our Grip Studio editor combines reusable
  motion profiles, pose-specific source drawings, per-frame occlusion, and
  sparse placement corrections. In a Liberated Pixel Cup walk, a track
  calibrated on an axe achieved #pct(walk.means.at("hammer-west").baseline.iou)
  and #pct(walk.means.at("pickaxe-west").baseline.iou) mean silhouette intersection
  over union (IoU) on two other tools. Reusing the track on a second body also
  benefited from a one-frame position calibration. On 12 distinct swing
  cels, a nearest-drawing baseline achieved #pct(swing.mean_iou.baseline).
  Two target-guided point correspondences and length matching increased
  mean IoU to #pct(swing.mean_iou.two_marks_with_length). Automatically detecting
  reference endpoints retained #pct(assistance.mean_iou.automatic_reference)
  with manual destination points. On 384 Blender-rendered layers, supplying
  rig geometry and selecting from three reference poses reached
  #pct(blender-equipment.overall.reference_bank_depth) with approximate
  visibility. On a second authored collection, The Mana World, fitting
  two unseen items to a chop reached #pct(mana-transfer.mean_iou.same_action)
  with a track from the same action and #pct(mana-transfer.mean_iou.other_action)
  with a track from a different attack. Learned candidate selection
  did not improve the same-action transfer on that regression set.
  In a separate 72-frame Blender test, a grip-relative axis head
  increased automatic visible IoU from 27.3% with the original
  heatmaps to 31.1%, compared with 30.7% for the existing fitter.
]

#figure(
  block(width: 110mm)[
    #panel-headings(
      [Walk 1#linebreak()#pct(walk-example.at("1"))],
      [Walk 3#linebreak()#pct(walk-example.at("3"))],
      [Walk 6#linebreak()#pct(walk-example.at("6"))],
      [Second body, walk 5#linebreak()#pct(second-body-example)],
    )
    #v(3pt)
    #image("equipment-fitting-figures/walk-layers.png", width: 100%,
      alt: "The clean character frames, fitted equipment alone, and composites. Three hammer walk frames and one pickaxe frame on a second body.")
  ],
  caption: [
    Aligned equipment on two Universal LPC bodies. Scores are visible IoU
    for the pictured frames. From top to bottom, the rows show
    the supplied character pixels, the fitted equipment pixels over a
    transparency checkerboard, and their composite at the same origin.
    The three hammer poses share an axe-derived motion profile with two
    position corrections. The pickaxe uses a shared shift calibrated on one
    axe pose on the second body. The crops are enlarged with nearest-neighbor sampling.
  ],
) <fig-layers>

= Introduction

Game artists often add equipment after the character animation is drawn.
Our deliverable is a second PNG, aligned at sprite resolution so that they
can open the original sheet, add the new layer at the same origin, and
inspect every combined frame (@fig-layers).

We study fitting from a small set of equipment references. The inputs describe
the appearance of the item, the clean animation, and any supplied placement
guidance. The fitting task is to determine the item's screen-space placement
and visible pixels across the supplied cels. Reuse across poses and views
is the primary task. Reuse on another body running the same animation is
a separate test of transfer.

This paper contributes an interactive fitting and export workflow and a
set of controlled evaluations for it. We measure how well a motion profile
transfers between equipment designs and two body templates on a walk. We then
use a swing to examine the role of pose-specific artwork, errors in position
and rotation, and the difference between inferring reference and destination
marks. A synthetic experiment measures where a fixed number of grip
annotations helps most. Our training experiments measure how often a
shortlist contains a good fit and how much of that potential an automatic
selector recovers.

= Related work

*Sprite workflows.* The Universal LPC generator assembles and exports an
existing catalog of aligned character and equipment art @lpc. This supplies
authored examples for evaluating fitted output. Sprite Layer Splitter
accepts registered body and equipment PNGs and exports separate front and
rear equipment sheets from an artist-provided mask @splitter. In our task
the equipment artwork still needs to be positioned across the animation.

*Attachment and animation.* Li et al. attach accessory layers to layered
character illustrations using constraints for points, boundaries, overlaps,
and occlusions, so the accessories adapt to edits of the body layers
@li2021accessories. APES infers articulated parts from sprite poses to
build a deformable puppet @xu2022apes. Sprite Sheet Diffusion synthesizes
character animation frames @hsieh2024sprite. Our inputs are the final
character frames and the desired item appearance. The placement profile
describes the equipment's motion in the image plane of those frames.

*Separate foreground layers.* LayerDiffuse and Back-to-Front Layered Image
Synthesis generate transparent foregrounds conditioned on a supplied
background @zhang2024layerdiffuse @kang2026bfs. DBL-Insert extends explicit
RGBA layer generation to video object insertion @han2026dbl. A spritesheet
adds a specific registration requirement. The equipment must match the
individual pose, facing, and native pixel grid of each existing animation
cel, including any repeated drawings in playback. We measure this against
authored per-frame overlays.

*Placement proposals and selection.* TopNet predicts plausible foreground
locations and scales using local background features @zhu2023topnet.
SurfEmb generates and refines multiple 3D pose hypotheses from
correspondences @haugaard2022surfemb. For candidate assessment, Tan et al.
rank detection proposals by localization quality, FoundationPose compares
pose hypotheses with images of the object, and the Object Placement
Assessment dataset uses human judgments of compositing plausibility
@tan2019ranking @wen2024foundationpose @liu2021opa.
Our target input is the clean character, and the desired equipment
placement is absent from it. Projecting training labels from Blender
rigs follows the use of rendered correspondence supervision in
AnimeRun @siyao2022animerun.

= Method

== Inputs and output

The base atlas $B$ contains frames $B_t$ at specified atlas coordinates and
durations. One or more equipment drawings $E_k$ are supplied as transparent
source cels. Each drawing has an attachment pivot $p_k$ and a reference
angle $theta_k$. In the evaluated rigid workflow these drawings come from
a prepared view or approved poses of the same item. The motion profile
stores a target pivot $p_t$, angle $theta_t$, and selected drawing $k$ for
each frame. It can also carry a length adjustment and a front or rear flag.

== Placement and visibility

In frame coordinates, write the mapping from a source location $x$ to its
destination as

$ T_t(x) = p_t + R(theta_t - theta_k) S_a(s_t)(x - p_k), $

where $R$ is an in-plane rotation. $S_a(s_t)$ scales by $s_t$ along the
marked axis $a$ and leaves the perpendicular component unchanged. For a
rigid fit $s_t = 1$. The renderer samples source artwork using
nearest-neighbor resampling for the pixel-art evaluations. A frame's
artwork choice carries its own pivot and reference angle, so swapping a
drawing preserves the target attachment.

The renderer starts with a transparent image the same size as $B$ and
writes one fitted equipment cel at each original atlas position. For a
rear cel, it sets equipment alpha to zero at body pixels with alpha
at least 128 on the 8-bit scale. For a front cel, it retains the fitted
alpha. The original base is read-only. The result can be composited by
ordinary alpha blending in an image editor or game engine. A separate
layout file preserves frame positions and durations.

== Reuse and correction

On a motion with compatible frame timing, an existing track can be
applied to another item registered at the same source attachment. A
change in body shape can be accommodated by a shared displacement
estimated on an approved frame. Grip Studio also supports changing
translation, rotation, drawing, and front or rear placement per frame.

For a two-point correction, the artist matches corresponding features on
the reference and desired placement, such as the two ends of a shaft.
The first correspondence fixes the position after rotation. The direction
between the two points sets the angle. If length matching is enabled, the
ratio of the two distances sets the axial scale. The reference-side
automation experiment estimates the shaft axis from visible pixels in a
wood-color range and orients it using nearby non-wood pixels. The
destination-side experiment interpolates the two detected point
coordinates across the approved same-item cels. Both suggestions are
evaluated as separate sources of placement information.

= Grip Studio

Grip Studio is the browser-based editor we built for this fitting workflow.
An artist loads a clean spritesheet or frame sequence and a separate equipment
reference. The timeline preserves the original frame order. The preview
switches between the base, the transparent fitted layer, and the composite
at the same coordinates. A separately authored or rendered target can be
shown when available, as in the Blender review project in @fig-studio.
Zoom and pan let the artist inspect small alignment and visibility errors
while edits retain native pixel coordinates.

#figure(
  image("equipment-fitting-figures/grip-studio.png", width: 100%,
    alt: "The running Grip Studio app shows a sword reference, a 384-pixel Blender frame with grip and tip guides, tracking and occlusion controls, and the frame timeline."),
  caption: [
    Grip Studio running the 384 × 384 Blender diagonal-swing review.
    The independent reference is at left and the marked composite is in
    the center. Placement, track review, and visibility editing are at
    right. The frame timeline and layer export belong to the same project.
    This screenshot illustrates the editor using a prepared review.
  ],
) <fig-studio>

The handheld workspace lets an artist mark grip and blade tip on the
reference and selected frames, then refine the overlay in position,
direction, and length. The remaining grips come from interpolation
or an optional CoTracker3 pass @karaev2024cotracker. Missing or disagreeing
tracks flag frames for review and fall back to interpolation. The user
can inspect the flagged frames and add a new mark. Hide and reveal strokes
edit equipment alpha where the body should cover it. The rigid-motion
workspace adds alternate source drawings, frame-specific front or rear
placement, and a shared translation correction for a reused track.

The app saves editable marks or motion profiles and exports a transparent
PNG for one frame or an equipment-only sheet and layout for a motion
profile. The rigid-motion workspace shares its preview and export
renderer with the command-line tool. The review loop is
to fit, composite over the original frame, correct visible errors, and
export the equipment separately.

= Evaluation

== Data, supervision, and metric

The authored LPC experiments use an axe, a hammer, and a pickaxe at a
pinned catalog revision @lpc. The walk uses native 64 × 64 cels.
Each side view has eight poses, of which six are scored per item on each
body. East-facing walk reuse mirrors the west motion. The swing uses
128 × 128 cells with centered body sprites. Its six item-view combinations
contain two distinct scored cels each, source cels 4 and 1, for 12
observations. Duplicate display frames contribute to playback time only.

We report visible silhouette IoU. For a fitted alpha mask $P$ and an authored
alpha mask $G$, thresholded at 128, it is $|P ∩ G| / |P ∪ G|$.
Means weight each distinct scored cel equally within a condition. We report
the groups as descriptive paired comparisons. Cels from one animation share
artwork and movement, and mirrored views share a placement track.

The Blender studies provide separate renders for the body, equipment,
visibility matte, and rig guides. We use these for a 384-layer comparison
across equipment categories, a three-motion test of keyframe layout, and
a two-motion editing trial with real visual annotations. Each places and
scores a separate transparent equipment layer. The availability of target
rig geometry differs by experiment and is specified with the results.

Inputs differ by condition. A reused walk track was calibrated on axe
artwork. The swing baseline uses approved cels outside the scored set and
retains authored front or rear assignments on scored cels. The manual
swing destinations were read from the authored scored artwork. The
silhouette-search diagnostic directly scores candidates against the
authored target. The figures and tables identify these uses of target
information.

The training studies also report unoccluded silhouette IoU against
equipment rendered without the body. Best-candidate IoU is the highest
overlap available in a saved proposal list, evaluated with the target
after proposal generation. Automatic IoU measures a single placement
chosen without the target layer. The Mana World validation means can
weight actions equally even when they have different cel counts.
Blender and authored sprite results are reported separately.

== Motion transfer on the walk

The source track uses a complete south-facing drawing registered to two
west-facing axe poses. It uses eased translation and short rotation
holds. Those holds were chosen after inspecting the axe's target-fit
diagnostic, making the calibration-item result exploratory. The hammer
and pickaxe use their own south-facing equipment reference and the
calibrated axe track. Two position corrections match the axe at two
stroke midpoints with rotation held fixed. A six-correction condition
calibrates every scored west-facing axe pose and then applies that
profile to the other tools. The axe check in @tab-walk is the mirrored
east result.

#figure(result-table(
  (1fr, 1fr, 1fr, 1fr),
  table.header([Item], [Shared track], [Two frame edits], [Six corrections]),
  ..(("Axe (east)", "axe-east"), ("Hammer", "hammer-west"), ("Pickaxe", "pickaxe-west"))
    .map(((label, key)) => {
      let row = walk.means.at(key)
      (label, pct(row.baseline.iou), pct(row.two_frame_edits.iou), pct(row.six_corrections.iou))
    }).flatten(),
), caption: [Mean visible IoU on the walk. The hammer and pickaxe use the same calibration in both mirrored side views.]) <tab-walk>

The dense calibration helped both transfer tools. The sparse edits also
improved both tools when applied at the calibrated frames only.
Interpolating the same two edits around the loop yielded
#pct(walk.means.at("hammer-west").two_corrections.iou) for the hammer and
#pct(walk.means.at("pickaxe-west").two_corrections.iou) for the pickaxe.
The mixed outcome illustrates that small corrections can depend on the
phase of the walk.

For the second LPC body, we reused the six-correction source profile and
the original reference artwork. The two bodies share the walk timing.
One approved west-facing axe frame was used to choose a constant shift of
one pixel left and one pixel down by maximizing silhouette overlap.
We scored six other frames per side. The same shift was applied to the
hammer and pickaxe with their own reference artwork. Their side-frame
targets were used only for scoring this condition.

#figure(result-table(
  (1fr, 1fr, 1fr, 1fr),
  table.header([Item], [Reused profile], [New front art], [One shared shift]),
  ..(("Axe", "axe-west"), ("Hammer", "hammer-west"), ("Pickaxe", "pickaxe-west"))
    .map(((label, key)) => {
      let row = body-transfer.results.at(key)
      (label, pct(row.reuse.iou), pct(row.new_body_front_art.iou), pct(row.one_frame_shift.iou))
    }).flatten(),
), caption: [Mean visible IoU on the second body. New front art replaces the reference only. The shared shift retains the original reference.]) <tab-body>

== Corrections on the authored swing

#let using-walk-art = (
  swing-calibration.results.values()
    .map(view => view.values().map(row => row.own_calibrated_walk_art.values())).flatten()
)
For the swing, the automatic baseline chooses the nearest approved
same-item drawing in time and interpolates its registered pose. At the same
interpolated poses, the walk drawing and the nearest approved drawing both
scored #pct(using-walk-art.fold(0.0, (total, score) => total + score) / using-walk-art.len())
to one decimal place. With the drawing and layer order held fixed, bounded search
over translations and rotations against each scored silhouette reached
#pct(swing.mean_iou.target_mask_search). This diagnostic measures how
much the fit can change using the same artwork and renderer. It depends
on the search bounds and serves as a target-guided comparison.

#let swing-bars = (
  ("Detected reference, interpolated destination", assistance.mean_iou.automatic_reference_and_interpolation, muted),
  ("Nearest approved drawing", swing.mean_iou.baseline, muted),
  ("Manual marks, rigid", swing.mean_iou.two_marks, accent),
  ("Detected reference, manual destination", assistance.mean_iou.automatic_reference, accent),
  ("Manual marks with length matching", swing.mean_iou.two_marks_with_length, accent),
  ("Target-silhouette position and rotation search", swing.mean_iou.target_mask_search, rgb("#835831")),
)
#figure(
  block(width: 100%)[
    #grid(
      columns: (71mm, 1fr, 14mm),
      row-gutter: 5.5pt,
      align: (left, left, right),
      ..swing-bars.map(((label, score, color)) => (
        text(size: 9pt, label),
        box(width: 100%, height: 7pt, fill: light, place(
          left, box(width: 100% * score, height: 7pt, fill: color),
        )),
        text(size: 9pt, pct(score)),
      )).flatten(),
    )
  ],
  caption: [
    Mean visible IoU on 12 held-out swing cels. Bar lengths use a 0–100%
    scale. The first two conditions retain authored layer order and predict
    placement from approved cels. Manual destinations and silhouette search
    use information from the scored artwork.
  ],
) <fig-swing-bars>

Reference-side endpoint detection was usually close to the manual
annotations. The median deviation over
#assistance.reference_error_px.points reference points was
#calc.round(assistance.reference_error_px.median, digits: 2) pixels, and
the maximum was #calc.round(assistance.reference_error_px.maximum, digits: 2)
pixels. The largest error was at the partly hidden shaft end of the
south-facing hammer. Interpolating destination points from approved cels
scored below the nearest-drawing baseline. Transferring the axe's marked
destination points to the hammer and pickaxe gave
#pct(assistance.mean_iou_hammer_and_pickaxe.axe_destination) on their eight
scored cels, compared with
#pct(assistance.mean_iou_hammer_and_pickaxe.both_manual) using their own
manual destinations. Their clean body cels were pixel-identical within
each view. The authored choice of tool direction and projected length
therefore differed even for the same body drawing.

#figure(
  block(width: 135mm)[
    #panel-headings([Starting composite], [Fitted layer], [Fitted composite], [Authored composite])
    #v(3pt)
    #image("equipment-fitting-figures/swing-corrections.png", width: 100%,
      alt: "Two west-facing hammer cels. The initial fit, refined transparent layer, refined composite, and authored composite show differences in shaft alignment and the motion streak.")
  ],
  caption: [
    West-facing hammer, scored cels 4 and 1. The fitted layer uses manual
    target correspondences and length matching. Visible IoU for cel 4
    (top) rises from #pct(swing-hammer.baseline.at("4")) to
    #pct(swing-hammer.two_marks_with_length.at("4")). For cel 1 (bottom)
    it rises from #pct(swing-hammer.baseline.at("1")) to
    #pct(swing-hammer.two_marks_with_length.at("1")). The authored
    example at right includes a painted motion streak absent in the fit.
  ],
) <fig-swing-layers>

== Cross-action transfer on The Mana World

We tested motion reuse on an independently authored collection from
The Mana World @manaworld. The pinned protocol uses the male base body,
both authored lateral directions, and a short sword for calibration.
The test items are a longsword and a chopping axe. Each item contributes
four chop cels per side. The original sprite definitions supply frame
indices, offsets, and timing for reconstructing the benchmark layers.
We leave palette substitutions disabled and score at the original pixel
scale in a shared 160 × 160 canvas.

Each item supplies one standing equipment reference per side, with a grip
read on that reference. We calibrated two short-sword tracks in each
direction by fitting the donor standing image to its four authored
attack cels. One track comes from the same chop and the other from
the regular attack. Both clips have four evenly spaced frames, so we
transfer by frame phase while retaining the target clip's durations.
The same reference, body, and renderer are used for each condition.
Equipment is placed in front, using the transparency already present
in the artwork.
The longsword and axe chop layers are held out of both track fits.
We render the predictions first, then use the held-out layers for
scoring and for a separate silhouette-search diagnostic.

#let mean-cels(values) = values.fold(0.0, (total, score) => total + score) / values.len()
#figure(result-table(
  (1.3fr, 1fr, 1fr, 1fr, 1fr),
  table.header([Item and facing], [Standing art], [Same action], [Other attack], [Target search]),
  ..(
    ("Longsword, left", "sword-long-left"), ("Longsword, right", "sword-long-right"),
    ("Axe, left", "axe-chop-left"), ("Axe, right", "axe-chop-right"),
  ).map(((label, key)) => {
    let scores = mana-transfer.results.at(key).visible_iou
    (label, pct(mean-cels(scores.static_stand.values())), pct(mean-cels(scores.same_action.values())),
     pct(mean-cels(scores.other_action.values())), pct(mean-cels(scores.target_search.values())))
  }).flatten(),
  [Overall], pct(mana-transfer.mean_iou.static_stand), pct(mana-transfer.mean_iou.same_action),
  pct(mana-transfer.mean_iou.other_action), pct(mana-transfer.mean_iou.target_search),
), caption: [
  Mean visible IoU on 16 chop cels in The Mana World.
  Target search uses each scored silhouette to estimate placement
  from the same standing artwork.
]) <tab-mana-transfer>

The same-action track improved overlap for every item and direction
relative to the other attack. Its fit was stronger on the longsword than
the axe. In both directions one axe phase had zero overlap even with
the same-action track. The higher target-search score shows that the
standing artwork can attain substantially better alignment with
different per-frame transforms. This paired test isolates the effect
of the action used for calibration on those items. Both tracks are
calibrated within The Mana World artwork.

=== Sparse corrections on the chop

We tested whether correcting one pose helps predict the other cels.
For each item and direction we took each of the four cels as the
sole approved example in turn. We fitted its authored silhouette to
simulate the edit and measured the other three cels. We tested a
shared position shift, a shared position and rotation correction, and
a variant that rotates the positional correction with the equipment
while keeping the angular correction constant. The same-action and
other-attack tracks were tested separately. The test yields 48 scored
predictions per method per track over 16 distinct source cels.

An exploratory follow-up tested every pair of approved cels. We
interpolated the position and rotation corrections over playback
time. One condition held the nearest correction outside the approved
interval. The other kept the original poses outside that interval.
The two-approval conditions also produce 48 predictions per method
per track, with the approved cels excluded from scoring.

#figure(result-table(
  (1.7fr, 1fr, 1fr),
  table.header([Edits applied to unmarked cels], [Same-action track], [Other-attack track]),
  ..(
    ("Starting fit", "one_approval", "baseline"),
    ("One approval, shared position", "one_approval", "shared_position"),
    ("One approval, shared position and rotation", "one_approval", "shared_pose"),
    ("One approval, shift rotates with item", "one_approval", "rotating_position_and_shared_angle"),
    ("Two approvals, interpolate and hold", "two_approvals", "interpolate_and_hold"),
    ("Two approvals, interpolate within bracket", "two_approvals", "interpolate_within"),
  ).map(((label, group, method)) => {
    let scores = mana-corrections.means.at(group)
    (label, pct(scores.same_action.at(method).mean_iou), pct(scores.other_action.at(method).mean_iou))
  }).flatten(),
), caption: [Mean visible IoU on the unmarked Mana World chop cels. The same cels repeat across the approval splits.]) <tab-mana-corrections>

The full one-frame correction raised mean IoU on the approved cels
from #pct(mana-corrections.approved_frame_mean_iou.same_action.baseline)
to #pct(mana-corrections.approved_frame_mean_iou.same_action.shared_pose)
for the same-action track. Applying that correction across the clip
lowered the mean on unmarked cels. Restricting the two-approval
interpolation to the bracket preserved the poses outside it. Within the
bracket, the same-action mean fell from
#pct(mana-corrections.means.bracketed_only.same_action.baseline.mean_iou)
to #pct(mana-corrections.means.bracketed_only.same_action.interpolate_within.mean_iou).
These cels needed different corrections at different phases.

Applying the edits only to the approved cels improved the complete
same-action clip from #pct(mana-transfer.mean_iou.same_action) to
#pct(mana-corrections.approved_only_whole_clip_mean_iou.same_action.one_approval)
with one approval and
#pct(mana-corrections.approved_only_whole_clip_mean_iou.same_action.two_approvals)
with two. Those whole-clip scores include the edited cels. We verified
that every unmarked cel stayed pixel-identical to the starting fit.

== Blender equipment across bodies, views, and poses

We rendered four swords, four axes, four shields, and four armor designs
on two MakeHuman body profiles, in two orthographic views and six test
poses. This yields 384 test layers at 576 × 576 pixels. Each design,
body, and view has three separate source poses. The comparison supplies
rig-projected attachment origins and axes to estimate how much can be
recovered from known placement. We compare translation, an affine warp
from the neutral reference, a warp from the closest available reference
orientation, and the same warp with approximate visibility computed
from the posed body's depth.

#figure(result-table(
  (1fr, 1fr, 1fr, 1fr, 1fr),
  table.header([Equipment], [Translation], [Neutral warp], [Three references], [With body depth]),
  ..(
    ("Swords", blender-equipment.by_category.sword),
    ("Axes", blender-equipment.by_category.axe),
    ("Shields", blender-equipment.by_category.shield),
    ("Armor", blender-equipment.by_category.armor),
    ("Overall", blender-equipment.overall),
  ).map(((label, row)) => (
    label, pct(row.translation), pct(row.neutral_projection), pct(row.reference_bank),
    pct(row.reference_bank_depth),
  )).flatten(),
), caption: [Mean visible IoU on the 384 Blender layers. Each category contains 96 layers. All conditions use supplied rig geometry.]) <tab-blender-equipment>

#figure(
  block(width: 128mm)[
    #panel-headings(..blender-examples.zip(
      ("Arming sword", "Bearded axe", "Heater shield", "Plate harness"),
      exact: true,
    ).map(((row, label)) => [#label#linebreak()#pct(row.visible_iou.reference_bank_depth)]))
    #v(3pt)
    #image("equipment-fitting-figures/blender-equipment.png", width: 100%,
      alt: "Four types of equipment rendered in Blender, with fitted equipment alone above the fitted and ground-truth composites.")
  ],
  caption: [
    Blender cross-body pose on the lean body, quarter view. Rows show
    the fitted equipment in isolation, the fitted composite, and the
    Blender target composite. Scores above each column are the pictured
    layer's visible IoU after depth masking. The shared pose was chosen
    independently of scores. The crop retains the complete equipment layer.
  ],
) <fig-blender-equipment>

The orientation-selected references improved overall mean IoU from
#pct(blender-equipment.overall.neutral_projection) to
#pct(blender-equipment.overall.reference_bank). The depth mask brought
shields to #pct(blender-equipment.by_category.shield.reference_bank_depth),
but lowered armor from #pct(blender-equipment.by_category.armor.reference_bank)
to #pct(blender-equipment.by_category.armor.reference_bank_depth).
The discontinuities in the fitted armor of @fig-blender-equipment show
where an approximate depth plane can remove parts of a curved surface.
Across the benchmark,
#blender-equipment.overall.at_least_90.reference_bank_depth of 384 layers
reached 90% IoU or higher.

== Allocating a fixed number of keyframe marks

Keyframe selection has been studied for motion editing @roberts2019keyframes.
Here we test allocation of a fixed grip annotation budget for equipment
fitting. In Blender, we rendered three sword swings, each with a common
set of 13 unmarked test frames across the compared layouts. The
six-mark layouts share four anchor phases and differ in where the two
extra marks are placed. In one layout the additional marks are close
to the hand crossing. In the other they fall earlier and later.
Both use exact rig-projected blade angle, length, and width. We
interpolate the grip and use exact or perturbed rig positions as the
simulated annotations. The two additional motions used a different
body and camera from the original experiment. The layouts were fixed
before those motions were rendered. Each noise radius was sampled in
24 trials from a disk, with perturbations shared at corresponding marks.

#let layouts(score, radius) = score.means_by_noise_radius_pixels.at(radius)
#let anchor-iou(row, position) = row.at("six_marks_" + position + "_crossing").all.mask_iou
#figure(result-table(
  (1fr, 1fr, 1fr, 1fr, 1fr),
  table.header([Swing], [Exact outer], [Exact middle], [Noisy outer], [Noisy middle]),
  ..(("Original", original-sword), ("Backhand", replicate-swords.backhand), ("Overhead", replicate-swords.overhead))
    .map(((label, score)) => {
      let exact = layouts(score, "0")
      let noisy = layouts(score, "1")
      (label, pct(anchor-iou(exact, "away_from")), pct(anchor-iou(exact, "near")),
       pct(anchor-iou(noisy, "away_from")), pct(anchor-iou(noisy, "near")))
    }).flatten(),
), caption: [
  Mean IoU with the same six-mark budget. Outer and middle denote the
  two additional grip marks. Noisy marks use simulated offsets within
  one pixel. Blade geometry is supplied by the rig.
]) <tab-keyframes>

The middle layout improved IoU on all three motions, including under
one-pixel perturbation. This result measures where grip measurements
matter under the given blade geometry. Automatically selecting
destination keyframes from real sprite art remains a separate experiment.

#let shown-sword-score(motion, position) = (
  replicate-swords.at(motion).exact_mark_frame_scores.at("six_marks_" + position + "_crossing")
    .find(row => row.frame == "start-to-mid-2").mask_iou
)
#figure(
  block(width: 141mm)[
    #panel-headings([Outer marks], [Middle marks, layer], [Middle marks, composite], [Blender target])
    #v(3pt)
    #image("equipment-fitting-figures/blender-keyframes.png", width: 100%,
      alt: "Backhand and overhead Blender frames compare a sword fitted from outer-phase and middle-phase grip marks, including the transparent layer.")
  ],
  caption: [
    Two unmarked Blender frames using the same six-mark budget. For
    the pictured backhand frame (top), fitting with outer and middle
    marks scored #pct(shown-sword-score("backhand", "away_from")) and
    #pct(shown-sword-score("backhand", "near")).
    The pictured overhead frame (bottom) scored
    #pct(shown-sword-score("overhead", "away_from")) and
    #pct(shown-sword-score("overhead", "near")).
    Blade geometry was supplied. The images are crops from the original
    96 × 96 renders. Scores use the full canvas.
  ],
) <fig-blender-marks>

== Editing trial in Grip Studio

One annotator placed six visual grips on each of two new 384 × 384
Blender clips, inside sweep and high cross. The annotator inspected
and corrected the windup overlay with the target layers hidden. We
replayed the edits and scored 15 unmarked frames per clip. The
comparison uses either shared Blender blade guides or visually marked
blade guides, with the same held-out frames in all conditions.

#let studio-score(motion, guides, variant) = studio-trial.motions.at(motion).mean.at(guides).at(variant).mask_iou
#figure(result-table(
  (1.65fr, 1fr, 1fr, 1fr, 1fr),
  table.header([Grip placement], [Inside sweep#linebreak()Rig guide],
    [High cross#linebreak()Rig guide], [Inside sweep#linebreak()Visual guide], [High cross#linebreak()Visual guide]),
  ..(
    ("Six visual grips", "ordinary"),
    ("Adjust windup only", "seated_frame"),
    ("Apply shift to all marks", "shifted"),
    ("Apply shift and track hand", "tracked_hand"),
    ("Exact rig grips", "exact_grip"),
  ).map(((label, variant)) => (
    label,
    pct(studio-score("inside-sweep", "shared_guides", variant)),
    pct(studio-score("high-cross", "shared_guides", variant)),
    pct(studio-score("inside-sweep", "visual_guides", variant)),
    pct(studio-score("high-cross", "visual_guides", variant)),
  )).flatten(),
), caption: [
  Mean visible IoU on unmarked frames in the Grip Studio pilot.
  The exact-grip condition is a diagnostic that supplies the Blender
  grip in every scored frame. Visual guides come from blade tips
  placed during the editing trial.
]) <tab-studio>

Applying one windup correction across the full clip reduced overlap in
both motions. Hand tracking improved over that shifted fit on high
cross, where the tracking checks passed on four frames, and was unused
on inside sweep. The shared-guide trial with exact grips reached
#pct(studio-score("inside-sweep", "shared_guides", "exact_grip")) and
#pct(studio-score("high-cross", "shared_guides", "exact_grip")).
With visual blade guides those exact-grip scores were
#pct(studio-score("inside-sweep", "visual_guides", "exact_grip")) and
#pct(studio-score("high-cross", "visual_guides", "exact_grip")).
This identifies direction and projected blade length as separate
sources of fitting error. The trial uses one annotator, and editing
time was not recorded.

== Learning to fit unmarked frames

=== Controlled training pilots

Three CPU pilots varied axis supervision, how guides were combined with
manual marks, and the visibility training data. On 96 rendered swords
and 96 axes, fine-tuning a frozen-grip axis head with endpoint supervision
changed visible IoU from 17.90% and 13.96% to 17.66% and 14.24%.
Grip-relative direction and length supervision reached 17.53% and
14.36%. A separate earlier checkpoint reached 22.29% and 20.21% on the
same synthetic test. On six authored LPC axe cels, source-anchored
direction-and-length fits reached 61.78% across two seeds, compared
with 61.20% for the existing fitter. The two seeds scored 62.46% and
61.09%. Source anchoring uses a marked reference frame.

With the same six-mark budget on two sword clips, framewise fusion
reached 41.24% on 30 unmarked frames, compared with 41.03% for
three-frame smoothing and 40.95% for learned temporal fusion.
Framewise fusion raised inside-sweep IoU from 35.80% to 43.35% and
lowered high-cross IoU from 46.26% to 39.14%. The models trained on
simulated mark noise, and the test clips share a sword design.

With placement fixed, visibility training on isolated layers reached
39.93% on 384 rendered layers. Mixing isolated and partially pre-cut
layers reached 39.79%, plain placement reached 39.70%, and the
original visibility checkpoint reached 40.67%. Both new models
selected a zero cutoff for armor on paired validation. Preserving
the authored cutouts gave 96.92% and 94.92% on two LPC armor probes,
where the original mask reduced those scores to 82.20% and 81.66%.

=== Authored supervision and the role of the validation split

The Mana World import reconstructed 223 training correspondences from
six equipment designs and 80 validation correspondences from two
others. The training correspondences cover 72 unique clean cels on one
body template. The import excluded the chop action, all three gear
designs in the chop protocol, and exact matches to its clean body cels.
The first validation split held out equipment designs while retaining
familiar actions. Rankers trained with authored targets and with
rigid reconstructions of the same targets scored 29.15% and 30.15%
on that split, compared with 28.18% for transfer. On the reserved
chop, both reduced visible IoU, to 30.89% and 35.60% from 45.26%.

We then held out regular attack, two-handed attack, and walk in separate
validation folds and removed exact clean-frame duplicates across actions.
Regular attack and sword stab therefore left training together.
Validation cels started from a separate item's same-action donor track,
matching the chop protocol. Regressing absolute IoU or the change in IoU
from the starting fit yielded no improvement at the tested validation
settings. Both acceptance policies selected the starting fit on all
16 chop cels. The equal-weight validation action mean was 33.22%,
with a target-guided best-candidate mean of 46.06%.

A matched correction experiment used 175 pairs with transfers from
another design at the same phase, comprising 143 walk and 32 attack
frames. A model trained on actual transfer errors reached 14.91%
on validation when the full correction was applied, compared with
9.06% for simulated jitter and 33.22% for the starting fit. Validation
selected zero correction for both training conditions.

=== Separating proposal coverage from selection

We generated and saved three 175-pose lists per frame. The local
grid covered eight pixels per axis and 60 degrees around the starting
pose. The wider grid spread the same budget over 24 pixels and 120
degrees. A third method used the donor grip and several clean-body
contour points. The local grid reached the highest validation
best-candidate mean and was frozen for the selector comparison.
Neither the geometry scorer nor a ranker trained on within-frame
near misses improved on the donor track under held-action validation.
Both left the reserved 16-frame result at 45.26%.

#figure(result-table(
  (1fr, auto, auto),
  [Proposal list], [Validation actions], [Reserved chop],
  [Local grid], [46.06%], [59.52%],
  [Wider equal-budget grid], [41.59%], [55.72%],
  [Contour attachment points], [45.93%], [58.18%],
), caption: [Best available visible IoU in each frozen list. These values use the authored target to score every candidate.]) <tab-proposal-coverage>

The wider target-guided search from the original chop experiment
reached 83.18% using the same artwork with a different search range
and resolution. In the fixed local grid, shifting alone raised
longsword IoU from 61.58% to 65.28%. Axe IoU rose from 28.93% to
41.15% with shifts, to 47.00% with rotation, and to 53.75% with
both. This isolates errors in proposal coverage from the 14.26
percentage-point gap between the donor fit and the best local
candidate. A wider diagnostic search and a budget-matched proposal
generator answer different questions.

=== Projected attachment supervision in Blender

Two heatmap runs used 9,216 examples from eight body profiles and six
sword, axe, and shield designs. A separate set of two profiles and three
designs supplied 144 validation examples. The 72-frame test uses two
additional bodies, six posed states, and a distinct held item per
category. The labels are the projected mount and the primary-axis endpoint.
The shared legacy placement checkpoint supplied a starting guide and
visibility model. It had seen proportion variants based on the test
prototypes, which were excluded from training the new heatmaps.

The learned list kept 35 candidates around the starting pose and
allocated the remaining budget to heatmap estimates and secondary peaks.
Before occlusion, the best available layer averaged 51.26% IoU,
compared with 50.62% for the local grid, 40.27% for the wider grid, and
46.10% for contour points. Applying the heatmap's single estimate
reduced visible IoU from 30.66% to 27.30%. Supplying the exact rig
mount and primary axis reached 66.07% unoccluded IoU with the same
renderer and reference artwork.

A grip-relative axis head trained for 320 updates per seed with
the original heatmaps and shared image features frozen. It raised
best-candidate unoccluded IoU to 51.80% and direct visible IoU to
31.15%. Mean projected length error fell from 30.84 to 15.62 pixels,
while mean angular error rose from 14.08 to 19.61 degrees.

#figure(result-table(
  (1fr, auto, auto, auto),
  [Direct placement], [Sword], [Axe], [Shield],
  [Existing fitter], [9.92%], [11.23%], [70.84%],
  [Heatmap direction and length], [10.39%], [7.00%], [64.51%],
  [Relative direction and length], [11.90%], [11.13%], [70.41%],
  [Heatmap direction, relative length], [10.52%], [11.72%], [72.21%],
  [Relative direction, heatmap length], [11.49%], [6.17%], [63.09%],
), caption: [Direct visible IoU on 24 reserved frames per category. Learned predictions are averaged across two seeds, with identical grips across the four axis combinations.]) <tab-axis-components>

The component comparison kept the grip, artwork, projection, and
visibility fixed. The pooled validation rule selected both components
from the relative head at 31.79% visible IoU. The heatmap-direction
hybrid scored 31.73% on validation and 31.48% on the reserved frames.
Selecting per category on validation chose the hybrid for shields,
which reached 72.21% on the reserved frames, but lowered the pooled
score to 30.24%. Each category had one validation design.

= Discussion and limitations

The walk and swing experiments show where the availability of equipment
motion matters. A shared walk amortizes the calibration across tool
designs and tolerates a small shared correction on a second body.
The swing includes visible changes in reach, orientation, and painted
motion. In that case the same body image can support several authored
equipment placements. The automatic reference endpoint is visible in
the item drawing, while the intended destination endpoint can be beyond
the body. This explains why measuring the reference points and estimating
the target trajectory require different evidence.

The authored tests cover two asset collections. The LPC tests cover
three rigid tools, matched walks on two body templates, and a
swing. The Mana World test covers two held-out items with one donor
and a fixed chop animation. Their means describe those conditions.
Each item supplies reference artwork from its own collection. The LPC shaft
detector uses palette assumptions. The per-cel layer flags in the
swing were supplied, and the rigid renderer's binary occlusion cannot
model partial interleaving within a single frame without additional
masks. Thin shafts can lose substantial IoU after small displacements.
IoU measures visible overlap and is insensitive to color or the perceived
quality of motion. The Blender category comparison receives target
attachment geometry and body depth. The synthetic keyframe placement
study uses rig guides and simulated marks. The two-motion editing trial
shows how visual annotations affect the fit, with artist time and
variation between annotators still unmeasured.

The automated experiments give separate evidence about proposing and
selecting fits. Validation on familiar actions overestimated the value
of learned corrections on the authored chop. The Blender axis ablation
shows a gain in projected length accuracy alongside a loss in angle
accuracy. The resulting visible-overlap gain over the existing fitter
is small and specific to the tested designs. The reported seeds share
the same frames and do not add independent test examples. The later
ablations revisit the same benchmark, and the hybrid was motivated by
the earlier angle and length measurements there. Its held-out score
should be treated as a regression check pending a new cohort.

Broader confirmation would hold out more complete clips and designs and
include a test in which calibration and fitting come from different
asset collections. Target-guided comparisons can quantify how much room remains
for placement improvements. An evaluation of assistance would give
artists the same reference and annotation budget and measure time,
correction counts, and overlay quality.

= Conclusion

Fitting the equipment as its own image layer makes registration and
visibility directly inspectable on the original character. In the tested
walk, motion reuse transferred to other tools and to a second body with
limited calibration. The independent Mana World comparison shows that
the action used to calibrate the track substantially affects transfer.
The tested LPC swing benefited from item-specific
correspondences, and a small synthetic study showed that their timing
can matter even at the same marking budget. These results identify where
reusable profiles can reduce placement work and where stronger
destination guidance is needed. The learned placements made modest
gains in synthetic candidate coverage, and the authored ranking
experiments did not improve the donor fit. Geometry, candidate
selection, and visibility therefore warrant separate measurements.

#pagebreak(weak: true)
= Reproducibility and artwork attribution

The repository includes the shared renderer and Grip Studio interface,
the LPC source selection and mark configurations, and per-cel benchmark
records under `docs/benchmarks`. The LPC evaluation scripts replay the
walk and swing conditions from the pinned artwork. The source configurations
record the timing, calibration cels, and item-specific marks.
The Mana World protocol also records source checksums and was committed
before held-out scoring. Its script exports the unchanged body atlas,
an independent equipment PNG for each fitting condition, the authored
target, and the per-cel scores.
The Blender result panels in @fig-blender-equipment and @fig-blender-marks
use the saved benchmark renders. The LPC panels in @fig-layers and
@fig-swing-layers use the pinned artwork and exported spritesheets.
The figure generator reads the base and fitted equipment separately and
composites them for presentation. @fig-studio shows the running local
editor with the native-resolution diagonal review loaded. The parameters
and command for replaying the editing trial are documented in the
repository's Grip Studio guide.

The training configurations, commands, split definitions, and result
tables are indexed in `docs/PLACEMENT_TRAINING_PLAN.md`. The
`mana-world-*` and `blender-attachment-*` records under
`docs/benchmarks` contain the candidate comparisons, validation
decisions, and checkpoint identifiers. The accompanying evaluation
scripts can export equipment-only review layers and their composites
for direct inspection.

The two pixel-art figures use artwork from the pinned LPC collection @lpc.
The body and head art credit Benjamin K. Smith (BenCreating),
bluecarrot16, Durrani, Eliza Wyatt (ElizaWy), Evert, JaidynReiman,
Johannes Sjölund (wulax), Matthew Krohn (makrohn), MuffinElZangano,
Pierre Vigier (pvigier), Stephen Challener (Redshrike), and TheraHedwig.
The tool art credits bluecarrot16, JaidynReiman, Pierre Vigier, and
Tuomo Untinen (reemax). The per-file source URLs, authors and upstream
license alternatives are included in the figure credits CSV. Body and
tool sources are available under #link("https://creativecommons.org/licenses/by-sa/3.0/")[CC BY-SA 3.0].

#show bibliography: set text(size: 9.5pt)
#bibliography("equipment-fitting.bib", style: "ieee")
