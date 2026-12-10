# Paper evaluation draft

## Question

How much does explicit body-derived placement improve single-icon footwear
fitting, and what trade-offs remain between silhouette fidelity, item appearance,
and runtime?

## Freeze before scoring

The two-icon workflow check and the frame-derived development set are for
method selection. Reserve newly reviewed design families for the paper test.
Keep every reference, variant, and pose belonging to those families out of
training and tuning. The prior LPC reserved set stays outside this protocol.

For a first independent pilot, select footwear references from fresh designs
and obtain fitted equipment-only layers reviewed against those references.
Include at least one wide toe or raised cuff that extends beyond the body alpha.
Record the source rights, review notes, sample IDs, and hashes of the images
and model checkpoints before running inference. Record which details a single
icon leaves ambiguous, especially around the back of the item.

## Comparison

Use the same icon and same body frame for each method. Compare the geometric
placement baseline, both canonical checkpoints, frozen Qwen, and the step-164
Qwen LoRA. For the LoRA, include the original inference setting and the
body-derived crop with placement prompt. Keep the 12 denoising steps and seed
42 fixed for the initial comparison. Use the development results to choose
the primary comparison before freezing the reviewed set.

The matched-reference pilot supports comparing two inference settings
explicitly. Qwen with the crop and placement prompt had the highest mask
IoU with standalone icons. The feet-conditioned canonical fitter had the
highest IoU with excluded walk-frame references and the lowest foreground
error in both settings among those two methods. This is a provisional
observation from two families. Keep both settings in the paper comparison.

The geometric baseline identifies visible foot spans in the lowest seven rows
of the body, proportionally resizes the icon, and aligns it to the soles.
It only uses the body and icon. The simple silhouette rule can merge
overlapping feet in profile.

## Measurements

- Report mask IoU, exact-position boundary F1, foreground composite MAE, and
  empty or misplaced outputs. Check that the crop preserves the full target
  on the development data. On the paper test, report any equipment the frozen
  crop excludes as part of the method's error.
- Measure inference time per frame and per walk cycle. Record model load time
  separately and include hardware, thread count, and denoising settings.
- Give reviewers the original icon, the clean body animation, and anonymized
  fitted walk cycles in randomized order. Rate recognizable item details,
  palette fidelity, placement, and temporal consistency on a three-point
  scale. Record when a detail is invisible in the reference. Keep authoring
  approval and model-output rating separate.
- Summarize results by design family. Report frame-pooled scores alongside
  family-level scores and disclose that frames and views of a design are
  correlated.

## Current pilot result

The geometric baseline scored 0.6168 mask IoU, 0.3935 boundary F1, and 0.1693
foreground error on the 56 provisional single-icon frames. It is a useful
placement control for the paper. These assistant-authored targets remain
pending review, so this score is for method development.

```sh
PYTHONPATH=src python -m equipment_fitter.geometric_footwear \
  --workflow-manifest data/icon-footwear-authoring/workflow-dataset.json \
  --output runs/icon-geometric-workflow
```
