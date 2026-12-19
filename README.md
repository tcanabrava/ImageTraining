# Equipment spritesheet fitting

Create an equipment design, then fit it across an existing character spritesheet.
The model outputs an aligned RGBA equipment sheet with occlusion baked into alpha.
The supplied character, poses, frame order, and timing remain unchanged.

Implementation language: **Python**, with **PyTorch** for training and inference.
Training will run on the University of Luxembourg's Iris GPU nodes; Aion can
support data preparation. The final product will expose design generation and
equipment fitting through a website.

See [the project plan](docs/PLAN.md) and [research notes](papers/README.md).
The [local Grip Studio editor](docs/GRIP-EDITOR.md) provides grip and
headwear placement, reusable head marks, spritesheet import, and
aligned equipment-only PNG export. An experimental [right-hand fit](docs/GRIP-EDITOR.md#fit-and-review-the-right-hand)
estimates grip and direction from body silhouettes and flags frames for review.
The [literature review](docs/LITERATURE_REVIEW.md) records reading coverage, limitations,
and the experiments required before selecting the research architecture.
Research PDFs remain in `papers/` locally; Git tracks their index and download
manifest rather than the large binary files. Datasets and model checkpoints also
remain outside Git.

The [spatial palm experiment](docs/SPATIAL_PALM.md) measures joint grip and direction prediction on independent Blender clips and includes a command-line predictor and an offline mask review.

The [local palm fitter](docs/PALM_PROJECTION.md) uses two marks on a neutral reference to fit aligned RGBA layers. It reached 59.41% visible IoU on new Blender clips.

The [clip fitter](docs/TEMPORAL_PALM.md) tracks grips through ordered frames, supports flat silhouettes and accepts optional corrections for hidden wrist turns.

The [full-body fallback](docs/ARM_PLACEMENT.md) reduced complete misses from 20 to 2 on 756 new flat layers. It remains optional because it lost accuracy on oblique views and the earlier validation replay.

The [joint blend and motion study](docs/PALM_CONSENSUS.md) tests when to trust five competing fits. On a separate 960-layer stress test the combined method cut complete misses from nine to one and layers below 10% IoU from 51 to 43.

The [silhouette correction study](docs/PALM_RESIDUAL.md) learns recurring errors in the blended pose. On 1,152 new synthetic flat layers it raised visible IoU from 44.45% to 47.09% and reduced layers below 10% IoU from 40 to 17.

The [pose similarity study](docs/PALM_CONTEXT.md) compares shared and separate corrections on new linear and curved motions. The shared model improved visible IoU from 45.47% to 47.74%. All six variants missed the same three frames. A separate slowdown test investigates those errors.

The [palm timing study](docs/BIDIRECTIONAL_PALM.md) checks both sides of a grip jump and limits corrections during slowdowns. On 672 new synthetic layers emphasizing restarts, bounded pace raised visible IoU from 51.26% to 52.06% and reduced complete misses from 19 to 8 versus the earlier pause rule.

The [matched slowdown study](docs/PALM_RESTART.md) measures whether seeing a restart improves the preceding frames. A separate 504-layer test of the optional `cap` method raised visible IoU from 47.62% to 49.79% and recovered all five complete misses. On three curved frames, the new fits increased grip error.

The [motion history and wrist study](docs/PALM_HISTORY.md) tests opposite wrist turns on matched arm paths. On 1,008 new synthetic layers, paired training improved visible IoU from 51.15% to 57.16% over the original history model and reduced layers below 10% from 31 to zero. Both methods lost overlap on the older flat replay and remain optional.

The [lookahead study](docs/PALM_LOOKAHEAD.md) tests whether seeing a wrist emerge helps fit earlier frames. On 128 layers with identical input prefixes, later images reduced direction error from 6.63° to 4.20° but increased grip error. Across 1,664 synthetic layers, learned fusion improved visible IoU from 52.29% to 56.31% over forward correction.

The [grip correction study](docs/PALM_GRIP.md) keeps the lookahead direction fixed. On 128 new hidden layers, the optional geometry correction reduced grip error from 4.17 to 2.69 pixels and raised visible IoU from 39.16% to 43.07%. It increased error on both earlier tests that withheld an entire arm path.

The [directional silhouette study](docs/PALM_RADIAL.md) tests local grip coordinates and wider outline samples. On two new arm paths, geometry missed 11 of 1,440 layers. All 11 came from two phases of one path. Both playback directions can agree on the wrong grip.

The [MakeHuman reconstruction study](docs/SKELETON.md) fits a moving skeleton to body silhouettes. On the same hook and sweep clips, visible equipment IoU rose from 39.26% to 60.19%. On three older motions, mean IoU improved but severe failures increased.

The [elbow and shoulder study](docs/ELBOW.md) tries several arm poses when the hand disappears into the body outline. On a separate 480-layer test, retrying the shoulder raised visible IoU from 53.46% to 63.07% over the local elbow search and reduced misses from 82 to 24.

The [solid weapon study](docs/DEPTH.md) fits a sword or axe to one neutral image and projects it with the moving palm. At identical estimated poses, mean visible IoU improved from 65.15% to 78.85% across six additional Blender designs. Both renderers missed the same 72 layers.

The [mesh proportion study](docs/PROPORTIONS.md) tests whether the fitter can correct distorted 3D assets. On 1,440 synthetic layers, correcting rebuilt Blender meshes raised visible IoU from 72.97% to 78.90%. The existing parametric fitter reached 78.38%.

The [joint refit study](docs/JOINT_REFIT.md) revisits the same 1,440 rebuilt weapon layers. Refitting the skeleton raised visible IoU from 80.00% after gap correction to 87.43%. On the 72 original misses, overlap rose from 31.06% to 88.87%.

The [adaptive wrist study](docs/ADAPTIVE_WRIST.md) found nine wrist angles with identical body silhouettes. On eight new clips, smoothing based on contour sensitivity improved slow turns but hurt quick flicks. A penalty on changes in acceleration gave the lowest mean direction error.

The [wrist path comparison](docs/WRIST_PATHS.md) tests whether later frames resolve a hidden wrist turn. On 264 ambiguous layers, blending two estimates raised visible IoU from 53.73% to 61.07%. The gain on six new clips was 1.51 points overall.

The [regularized wrist fit](docs/WRIST_CONSENSUS.md) raised mean visible IoU from 84.57% to 85.94% on eight new synthetic clips. One oblique reversal accounted for 90% of that gain. On the earlier 264 ambiguous layers it fell from 61.07% to 60.86%.

The [garment, mesh and wrist experiments](docs/EQUIPMENT_FOLLOWUP.md) combine a projected skeleton with the garment model, raising visible IoU from 79.17% to 80.57% on 288 layers. The report also tests rigid helmet motion in two sprite sets, audits six TripoSR meshes on Iris and compares wrist acceleration penalties.

The [boot study](docs/BOOT_FIT.md) corrects ankle positions and moves each boot separately. Switching to the image model for likely crossings raised visible IoU from 43.40% to 57.86% on 72 synthetic layers. It fell from 59.49% to 57.85% on 192 layers with different camera angles. The switch remains optional.

The [3D leg fitter](docs/LEG_TRACK.md) follows the feet through crossings and reuses overlapping reference pixels. On a new 240-layer lifting test, visible IoU rose from 71.49% with the old blend to 79.45%. On a separate walk, looking ahead reduced mean ankle error from 1.41 to 0.35 pixels. The fitter assumes stationary hips and a fixed camera.

The [moving leg fitter](docs/MOVING_LEGS.md) follows the pelvis and allows sideways steps. On 180 synthetic layers, IoU rose from 40.72% with stationary hips to 75.49%, and complete misses fell from 38 to zero. Supplying two more neutral views raised IoU from 63.99% to 76.02% on a separate turning clip.

The [one-view turn fitter](docs/BOOT_TURN.md) estimates body rotation and moves pixels from one drawing along a fitted boot surface. Combining this with the moving leg fitter raised visible IoU from 66.36% to 70.67% on 216 new synthetic layers. Three supplied views scored 73.16%. The pair can overlap well even when the tracker exchanges left and right.

The [leg identity study](docs/LEG_IDENTITY.md) scores each boot on its anatomical side. On the final two synthetic motions, optional whole-leg tracking with an endpoint check raised side IoU from 61.41% to 63.12%. Pair IoU stayed at 71.48%. A profile clip exposed a failure where both tracks were smooth but reversed.

The [shading and overlap study](docs/LEG_SHADING.md) tests two more motions under two lighting setups. Giving the nearer leg priority on overlapping pixels raised side IoU from 63.98% to 66.13% on 720 synthetic layers. Shading changed no tracks on those motions.

The [foot refinement study](docs/FOOT_REFINEMENT.md) keeps several possible leg poses through fine adjustment. On two new grounded motions, it reduced mean ankle and toe error from 0.859 to 0.593 pixels and raised pair IoU from 71.37% to 73.55% across 720 synthetic layers. Use `--refine-feet` with the one-view turn fitter.

The [boot geometry and visibility study](docs/BOOT_ORACLE.md) tests exact joints, rotations and garment motion separately. On a new bank and reversal, supplying exact 2D joints raised pair IoU from 71.86% to 74.44%. The experimental `--boot-depth` option reached 78.24% using estimated poses.

The [boot shape study](docs/BOOT_SHAPE.md) tests four new synthetic designs with rigid shoes and shafts. On 600 layers, the previous depth shell scored 73.90% pair IoU, below the earlier transfer at 81.09%. The experimental `--boot-shape` option chooses a model from the neutral drawing and reached 84.54%. It kept the shell on all 60 clean references for the original designs.

The [ankle binding study](docs/BOOT_BINDING.md) changes only the weights attaching the same boot meshes to the skeleton. Across 2,880 synthetic layers, knowing the binding raised IoU from 84.626% to 84.697%. A separate ankle sweep exposed a 25° limit in the pose search.

The [boot projection study](docs/BOOT_PROJECTION.md) separates errors from mesh shape, camera calibration, rotation and ankle placement. The experimental `--boot-joint` option refines dimensions and scores both ankles together. On 300 layers of a new synthetic lunge it raised IoU from 83.79% to 85.38%.

## First runnable experiment

The data importer, validator, preview tool, and PyTorch baseline are implemented.
See [dataset preparation](docs/DATASET.md) and [training/inference](docs/TRAINING.md).
The initial reference is an aligned equipment frame from a known animation.
Independent generated equipment illustrations are a later research milestone.

The [Iris smoke-test instructions](hpc/README.md) explain data transfer, Python
automatic module/environment setup, job submission, and which results to return.
After transferring the prepared data, run `bash hpc/run.sh` inside your GPU
allocation, or submit from the project root:

```sh
mkdir -p logs
sbatch hpc/iris-smoke.sbatch
```

[CPU and Iris GPU results](docs/RESULTS.md) document what the baseline learned and where
held-out equipment still fails. Automated tests cover the pipeline and HPC launcher orchestration. The glove and held-out footwear pilots have also completed on an Iris V100.

## Scope

- Input: approved equipment reference plus an existing base animation.
- Output: matching equipment-only RGBA frames, suitable for drawing over the base.
- Long-term equipment coverage: gloves, armor, helmets, weapons, and flexible items.
- Character animation generation is outside scope.
- The initial benchmark uses existing layered sprite assets; arbitrary styles and
  independently generated item illustrations require separate validation.

## Development policy

Complete and verify each implementation milestone, then commit it. Commit messages
must not include a `Co-authored-by` trailer. Record measured results and limitations;
do not label a pipeline smoke test as demonstrated equipment generalization.
