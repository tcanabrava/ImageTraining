#set page(width: 841mm, height: 594mm, margin: (x: 24mm, y: 20mm), fill: rgb("#f2f5f4"))
#set text(font: "DejaVu Sans", size: 21pt, fill: rgb("#16312e"))
#set par(leading: 0.36em, spacing: 0.52em)

#let ink = rgb("#123531")
#let muted = rgb("#506761")
#let teal = rgb("#08786e")
#let purple = rgb("#5d4d91")
#let amber = rgb("#a85a20")
#let slate = rgb("#6c8580")
#let pale = rgb("#e7eeec")
#let rule = rgb("#d1ded9")

#let codec = json("/docs/benchmarks/qwen21-rgba-roundtrip.json").scales
#let matched = json("/docs/benchmarks/qwen21-matched-reference-four-views.json")
#let canonical = json("/docs/benchmarks/canonical-matched-reference-placement.json").all
#let dev = json("/docs/benchmarks/qwen21-development-foot-crop.json").all
#let controls = json("/docs/benchmarks/qwen21-7soul-south-foot-controls.json").controls
#let rescue = json("/docs/benchmarks/qwen21-7soul-south-foot-crop.json").scores
#let seed43 = json("/docs/benchmarks/qwen21-matched-reference-seed43.json").runs
#let scale = json("/docs/benchmarks/qwen21-single-icon-scale.json").runs
#let icon = json("/docs/benchmarks/qwen21-single-icon-foot-extension.json").samples

#let num(x) = {
  let n = str(calc.round(x, digits: 3))
  let p = n.split(".")
  if p.len() == 1 { n + ".000" } else { n + "0" * (3 - p.at(1).len()) }
}
#let small(body) = text(size: 18pt, fill: muted, body)
#let tag(body) = text(size: 17pt, weight: "bold", tracking: 1.1pt, fill: teal, body)
#let card(title, body) = block(
  width: 100%, fill: white, radius: 5mm, inset: 7mm,
  stroke: 0.65pt + rule,
  [#text(size: 29pt, weight: "bold", fill: ink, title)
  #v(3mm)
  #body],
)
#let key(entries) = {
  for (i, entry) in entries.enumerate() {
    if i > 0 { h(7mm) }
    box(width: 4mm, height: 4mm, radius: 0.8mm, fill: entry.at(1))
    h(2mm)
    small(entry.at(0))
  }
}
#let barplot(rows, ceiling: 1.0, label-width: 34%) = {
  let chart = rows.map(((name, value, color)) => (
    text(size: 18pt, name),
    box(width: 100%, height: 5mm, fill: pale, radius: 0.7mm, align(left)[
      #if value > 0 { box(width: (100% * value / ceiling), height: 5mm, fill: color, radius: 0.7mm) }
    ]),
    align(right, text(size: 18pt, weight: "bold", num(value))),
  )).flatten()
  grid(columns: (label-width, 1fr, 17mm), column-gutter: 3mm, row-gutter: 3mm, align: horizon,
    ..chart,
    [], grid(columns: (1fr, 1fr, 1fr),
      small([0]), align(center, small(str(ceiling / 2))), align(right, small(str(ceiling)))),
    [],
  )
}
#let row(name, value, color) = (name, value, color)
#let charttitle(body) = text(size: 21pt, weight: "bold", body)
#let section-gap = 5mm
#let seedvalue(reference, design, variant) = seed43.find(r =>
  r.reference == reference and r.sample.starts-with(design) and r.variant == variant
).metrics.alpha_iou

#block(width: 100%, fill: ink, radius: 7mm, inset: (x: 14mm, y: 8mm), [
  #text(size: 18pt, weight: "bold", tracking: 1.6pt, fill: rgb("#a8e1d3"))[A FOOTWEAR CASE STUDY IN PIXEL-ART CHARACTER ANIMATION]
  #v(2mm)
  #text(size: 58pt, weight: "bold", fill: white)[Placing equipment on video game characters]
  #v(3mm)
  #text(size: 24pt, fill: rgb("#cfe5df"))[
    Can a character-derived placement cue help fit a standalone item to an animated sprite?
    For footwear, the answer depends on the reference and inference seed.
  ]
])

#v(5mm)

#grid(
  columns: (1fr, 1fr, 1fr), gutter: 8mm, align: top,
  [
    #card([Task and methods], [
      Given a character pose and an item reference, predict a transparent equipment layer
      to composite over the existing sprite. We test this on 64 × 64 footwear using a Qwen-Image-2.1
      rank-8 LoRA, a small canonical fitter, and geometric placement.
      #v(3mm)
      #tag[PLACEMENT CUE]
      #v(2mm)
      Focus generation on the intended attachment region. For footwear, crop a 40 × 40 window around
      the lower body, resize to 256 × 256, and prompt for footwear aligned to the feet.
      Reduce the output and paste it at the original coordinates.
      #v(3mm)
      #small[Same adapter and 12 denoising steps throughout. The LoRA received 164 training updates. Mask IoU measures overlap; boundary F1 requires exact edge positions.]
    ])
    #v(section-gap)
    #card([Codec sets the working size], [
      #small[16 LPC development sprites · frozen RGBA encode/decode · scored at 64 × 64]
      #v(3mm)
      #charttitle[Foreground composite MAE ↓]
      #v(3mm)
      #barplot((
        row([64 × 64], codec.at("1").metrics.target_foreground_composite_mae, slate),
        row([128 × 128], codec.at("2").metrics.target_foreground_composite_mae, slate),
        row([256 × 256], codec.at("4").metrics.target_foreground_composite_mae, teal),
      ), ceiling: 0.1, label-width: 25%)
      #v(3mm)
      At 256 × 256, the codec recovered all 16 binary masks exactly. RGB error remained.
    ])
    #v(section-gap)
    #card([A placement failure, recovered], [
      #small[7 green-boot south frames · standalone icon · seed 42]
      #v(3mm)
      #charttitle[Mask IoU ↑]
      #v(3mm)
      #barplot((
        row([Full body], rescue.lora.alpha_iou, slate),
        row([Crop only], controls.at(0).scores.at("crop-only").alpha_iou, slate),
        row([Prompt only], controls.at(1).scores.at("prompt-only").alpha_iou, amber),
        row([Crop + prompt], rescue.lora_foot_crop.alpha_iou, teal),
      ))
      #v(3mm)
      Clipping the original output left zero overlap and three empty masks.
    ])
  ],
  [
    #card([Same targets, different references], [
      #small[56 frames · two footwear designs · four walk directions · seed 42]
      #v(3mm)
      #key((([Full body], slate), ([Crop + prompt], teal)))
      #v(3mm)
      #charttitle[Mask IoU ↑]
      #v(2mm)
      #barplot((
        row([Icon · full], matched.all.icon_full.alpha_iou, slate),
        row([Icon · crop], matched.all.icon_crop.alpha_iou, teal),
        row([Walk frame · full], matched.all.frame_full.alpha_iou, slate),
        row([Walk frame · crop], matched.all.frame_crop.alpha_iou, teal),
      ))
      #v(3mm)
      #charttitle[Foreground composite MAE ↓]
      #v(2mm)
      #barplot((
        row([Icon · full], matched.all.icon_full.target_foreground_composite_mae, slate),
        row([Icon · crop], matched.all.icon_crop.target_foreground_composite_mae, teal),
        row([Walk frame · full], matched.all.frame_full.target_foreground_composite_mae, slate),
        row([Walk frame · crop], matched.all.frame_crop.target_foreground_composite_mae, teal),
      ), ceiling: 0.2)
      #v(3mm)
      Body poses and targets stayed fixed when we swapped the standalone icon for a crop from the excluded walk frame.
      #v(3mm)
      #small[Across the 42 frames outside the original south-view diagnostic, the crop raised icon IoU from 0.327 to 0.740 and lowered walk-frame IoU from 0.756 to 0.656.]
    ])
    #v(section-gap)
    #card([Established LPC development set], [
      #small[55 frames · two other footwear families · frame-derived references]
      #v(3mm)
      #charttitle[Mask IoU ↑]
      #v(2mm)
      #barplot((
        row([Canonical fitter], 0.7537086345, purple),
        row([LoRA · full], dev.lora.alpha_iou, slate),
        row([LoRA · crop], dev.lora_foot_crop.alpha_iou, teal),
      ))
      #v(3mm)
      LoRA recall fell from 89.2% to 81.5% with the crop. All 4,174 target foreground pixels were inside the crop window.
    ])
    #v(section-gap)
    #card([What the models drew], [
      #small[Green boot · south walk · first scored pose · seed 42]
      #v(3mm)
      #image("footwear-placement-results-panel.png", width: 100%, alt: "The green boot icon, input pose, canonical fitter output, cropped Qwen output, and provisional target.")
      #grid(columns: (1fr, 1fr, 1fr, 1fr, 1fr), align: center,
        small([Icon]), small([Body pose]), small([Canonical]), small([Qwen crop]), small([Draft target]))
    ])
  ],
  [
    #card([The icon result depends on seed], [
      #small[South-facing frames · standalone icon · mask IoU ↑]
      #v(3mm)
      #key((([Full body], slate), ([Crop + prompt], teal)))
      #v(3mm)
      #charttitle[Green boot]
      #v(2mm)
      #barplot((
        row([42 · full], icon.at("7soul-green-boot-south").lora.alpha_iou, slate),
        row([42 · crop], icon.at("7soul-green-boot-south").lora_foot_crop.alpha_iou, teal),
        row([43 · full], seedvalue("standalone_icon", "7soul", "full-body"), slate),
        row([43 · crop], seedvalue("standalone_icon", "7soul", "crop-and-prompt"), teal),
      ), label-width: 24%)
      #v(3mm)
      #charttitle[Dark boots]
      #v(2mm)
      #barplot((
        row([42 · full], icon.at("ettingrinder-dark-boots-south").lora.alpha_iou, slate),
        row([42 · crop], icon.at("ettingrinder-dark-boots-south").lora_foot_crop.alpha_iou, teal),
        row([43 · full], seedvalue("standalone_icon", "ettingrinder", "full-body"), slate),
        row([43 · crop], seedvalue("standalone_icon", "ettingrinder", "crop-and-prompt"), teal),
      ), label-width: 24%)
      #v(3mm)
      The green boot's zero-overlap failure disappeared at seed 43. The dark boot's crop advantage reversed.
    ])
    #v(section-gap)
    #card([The most accurate mask can lose color], [
      #small[Standalone icons · 56 provisional frames · foreground composite MAE ↓]
      #v(3mm)
      #barplot((
        row([Geometric placement], 0.1693221999, slate),
        row([Qwen · crop + prompt], matched.all.icon_crop.target_foreground_composite_mae, teal),
        row([Canonical · feet], canonical.icon_feet.target_foreground_composite_mae, purple),
      ), ceiling: 0.2, label-width: 43%)
      #v(3mm)
      Qwen with the crop led on icon-mask IoU (0.742). The feet-conditioned canonical fitter had lower foreground error (0.100).
    ])
    #v(section-gap)
    #card([Icon size explains part of one failure], [
      #small[Green boot · south view · seed 42 · full-body mask IoU ↑]
      #v(3mm)
      #barplot((
        row([32 × 26 icon], icon.at("7soul-green-boot-south").lora.alpha_iou, slate),
        row([21 × 17 icon], scale.at(0).scores.at("full-body").alpha_iou, teal),
      ), label-width: 32%)
      #v(3mm)
      The body, prompt, and adapter were fixed. The dark icon barely changed size and its IoU changed by 0.004.
    ])
  ],
)

#v(5mm)
#block(width: 100%, inset: (x: 9mm, y: 5mm), fill: rgb("#dfebe5"), radius: 4mm, [
  #text(size: 20pt, weight: "bold")[Scope.] Footwear only. Two provisional icon designs have assistant-authored targets awaiting independent review. LPC development uses frame-derived references.
  #h(4mm)
  #text(size: 20pt, weight: "bold")[Next test.] Confirm on reviewed footwear families, then test other attachment regions such as hands and head.
])
#v(3mm)
#small[ImageTraining project · Reproducible scores in `docs/benchmarks/` · Methods and experiment records in `papers/research/paper-placement.typ`]
