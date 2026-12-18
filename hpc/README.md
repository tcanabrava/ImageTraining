# First Iris test

This tests the **data/training/inference pipeline**, not the final research model.
It uses a small supervised U-Net and one supplied animation, with no network calls
during the job. It produces model weights, numeric diagnostics, and visual previews.
The glove and held-out footwear pilots have completed on an Iris V100; see
[measured results](../docs/RESULTS.md).

## 1. Prepare data before submitting

From the project root on a network-enabled preparation machine:

```sh
export PYTHONPATH="$PWD/src"
python -m equipment_fitter fetch-lpc --selection configs/lpc-glove.json --output data/lpc-glove
python -m equipment_fitter fetch-lpc --selection configs/lpc-footwear.json --output data/lpc-footwear
python -m equipment_fitter validate data/lpc-glove/dataset.json
python -m equipment_fitter validate data/lpc-footwear/dataset.json
```

Both datasets have already been downloaded in the development workspace. Skip
fetching when the directories exist. Transfer the repository and the prepared
`data/lpc-glove/` and `data/lpc-footwear/` directories to project/scratch storage
accessible from Iris compute nodes. Git intentionally excludes data, so a Git clone
alone does not transfer it. Keep the credit/provenance files with each dataset.

## 2. Run inside your interactive allocation

From the project root, after `salloc` has granted your GPU allocation:

```sh
bash hpc/run.sh
```

The launcher automatically loads `env/release/2023b` and
`ai/PyTorch/2.3.0-foss-2023b-CUDA-12.6.0`, creates `.venv-iris/` with
`--system-site-packages`, activates it in the job, checks dependencies and a CUDA
forward/backward pass, and launches the glove pilot. Subsequent runs reuse the
same environment. It imports the project from `src/`; no pip installation or
network download happens in the job.

The release module and GPU PyTorch module names were confirmed in the user's
Iris `module avail 2023b` output on 2026-10-29. The environment setup follows the
[ULHPC GPU Python example](https://hpc-docs.uni.lu/services/jupyter/)
and [module environment documentation](https://hpc-docs.uni.lu/environment/modules/).
Availability on your allocation still needs verification. To check setup without
training (no dataset required):

```sh
bash hpc/run.sh --check
```

The checks require Python 3.11+, NumPy, Pillow, and GPU-compatible PyTorch. If a
module is unavailable, inspect `module spider ai/PyTorch` on the compute node and
set `EQUIPMENT_MODULES` to the available software-set and GPU PyTorch module names.
`EQUIPMENT_RESIF_ARCH` defaults to `gpu`. For noninteractive SSH submissions,
the Iris launcher supplies `ULHPC_CLUSTER=iris` when the site variable is unset. To use a different managed environment
location, set `EQUIPMENT_VENV`. The launcher refuses to reuse an environment made
with a different Python/module stack; choose a new path in that case.

Existing custom setups remain supported: set `EQUIPMENT_PYTHON` to an already
prepared interpreter, or `EQUIPMENT_ENV_SCRIPT` to an absolute shell script that
loads your modules and activates your environment. These overrides bypass the
automatic module/venv setup, but still run the GPU checks. Module loading and
activation happen in a child process and do not change your interactive shell.

For the footwear pilot inside the same allocation:

```sh
bash hpc/run.sh data/lpc-footwear/dataset.json configs/train-smoke.json
```

## 3. Submit without an interactive allocation

From the project root on Iris:

```sh
mkdir -p logs
sbatch hpc/iris-smoke.sbatch
```

The batch script uses the same automatic environment setup. It requests one GPU, seven CPU cores, 16 GB host RAM, and twenty minutes.
These are initial request limits, not a measured Iris runtime. Pass your Slurm
account/QoS flags if your allocation requires them. The tiny model does not require
a 32 GB GPU specifically. GPU memory and timing are measured in the run output.

The glove test has seven training targets and no held-out designs. A successful
run establishes that the pipeline executes and can learn the training example.
It does not establish generalization.

Then run the footwear check, which has 21 training and 14 validation targets:

```sh
sbatch hpc/iris-smoke.sbatch data/lpc-footwear/dataset.json configs/train-smoke.json
```

For a longer glove overfitting diagnostic:

```sh
sbatch hpc/iris-smoke.sbatch data/lpc-glove/dataset.json configs/train-overfit.json
```

## 4. Inspect and return results

Each run writes `runs/iris-JOBID/`; repeated interactive runs append a timestamp
and process ID to preserve earlier results. Batch logs go in `logs/`; interactive
logs appear in your terminal. The launcher prints the output path. Return these artifacts for
the next engineering/research decision:

- `run.json`, `summary.json`, `baselines.json`, and `metrics.jsonl`.
- The job's `.out`/`.err` logs, especially if CUDA/environment setup fails.
- `previews/` alongside `ground-truth-previews/`: PNG rows are body, equipment,
  and composite; GIFs show playback. The matching source `CREDITS.csv` is retained.

`last.pt` contains the checkpoint. `predictions/` contains RGBA equipment and
composite PNGs; `inputs/` contains the single-reference inference inputs. Inference
does not use target equipment frames. Reference frames are displayed in previews
but excluded from train/validation metrics. Binary output alpha is used for this
pixel-art pilot; raw network metrics are recorded separately.

Inspect missing glove pixels, unwanted opacity, misplaced parts, color drift, and
frame-to-frame jitter. Compare the model to `copy_reference` in `baselines.json`.
Validation is only on different footwear designs on the same body and animation;
it is not a test of new bodies, animation families, or independently generated art.

Current cluster guidance: [Iris GPU hardware](https://hpc-docs.uni.lu/systems/iris/compute/)
and [ULHPC Slurm](https://hpc-docs.uni.lu/slurm/). Jobs and measured outcomes are recorded in [the results](../docs/RESULTS.md).
No HPC credentials are required for preparing the local pipeline.

Launcher tests simulate Slurm/modules to check setup, reuse, overrides, and failure
handling. They do not replace running `--check` on Iris.

## Weapon grip and direction training

The weapon model learns the grip location and the endpoint of the
projected blade or shaft axis. It uses the sword and axe rows from
`runs/mpfb-equipment-training-full/`, with a neutral reference and
clean target images for each body and view.

Stage a repository snapshot in scratch with the cohort `frames.json`
files and their clean `base.png` frames at the original relative paths.
Weapon RGBA layers and visibility mattes are unnecessary for training
this model. Clean images can be stored at 160 × 160 for transfer if
they use the same bilinear resize as the data loader. Preserve the
original render size and orthographic scale in each manifest because
the attachment labels use those units.

From the staged workspace on Iris, submit one V100 job.

```sh
mkdir -p logs
sbatch hpc/weapon-guides.sbatch
```

The job writes `runs/mpfb-weapon-guides/weapon-guides.pt` and logs the
validation grip and axis endpoint errors. Copy the checkpoint back to
the development workspace to compare with the existing placement model
on the 192 sword and axe cases.

```sh
PYTHONPATH=src python scripts/train_mpfb_weapon_guides.py \
    --checkpoint runs/mpfb-weapon-guides/weapon-guides.pt
```

The comparison keeps the reference view and visibility model fixed.
It measures the original fitter, moving only the grip, and fitting both
predicted guides. The review ZIP contains original base PNGs and
separate predicted and target equipment layers.

## Equipment training campaign

The [campaign manifest](../configs/equipment-campaign.json) defines three
weapon conditions with three seeds each. It reuses the already submitted
uniform seed-42 checkpoint, so these conditions add eight weapon jobs.
The campaign also includes one visibility job and a paired handedness
experiment at seed 42.

| Condition | Training change |
| --- | --- |
| Uniform | Sample poses uniformly at the original training resolution. |
| Hard poses | Draw half of each batch from poses with the largest projected grip and endpoint changes or strong foreshortening. Draw the rest uniformly. |
| Pixel mix | Sample poses uniformly and reduce 35% of body/reference pairs to a hard-alpha 48 × 48 rendering before restoring the network input size. |
| Pre-cut visibility | Mix isolated equipment masks with partially clipped inputs. Calibrate on paired isolated and already-cut masks. |
| Both hands | Add an explicit anatomical hand input and reflect half of the training pairs, guides, and labels to the opposite side. |
| Both hands with identity pairs | Use the same hand input and mirroring, and use each target frame as its own marked reference on 15% of examples. |

The weapon jobs use the same data split and 1,400 updates. The handed
models add hand inputs to the same backbone.
The visibility job uses 900 updates and retains the existing placement
checkpoint for evaluation. Each array task requests one V100 and a
40-minute limit, with at most two tasks active concurrently. The maximum
reservation across the eleven new tasks is seven hours and 20 minutes
of GPU time. The weapon
pack has 12,288 training and 384 validation examples. The visibility
pack has 6,144 training and 768 validation examples.

From the local repository, build the compact visibility inputs using
the layered renders and verify the campaign inputs.

```sh
PYTHONPATH=src python scripts/train_equipment_campaign_visibility.py \
    --source runs/mpfb-equipment-training-full
PYTHONPATH=src python scripts/run_equipment_campaign.py --check
```

In the Iris scratch workspace, use the staged source files and campaign
manifest. Make the clean-frame data available at
`runs/mpfb-equipment-training-full/` and the visibility archive at
`data/equipment-campaign/visibility.npz`. Submission uses the array
setting in the batch script.

```sh
mkdir -p logs
sbatch --test-only --array=0 hpc/equipment-campaign.sbatch
sbatch hpc/equipment-campaign.sbatch
```

To launch only the new handedness pair, use
`sbatch --array=9-10%2 hpc/equipment-campaign.sbatch`. If that pair was
submitted separately, use indices 0–8 for the remaining campaign.

Copy the checkpoints under `runs/equipment-campaign/` back to the same
relative path locally. Save the original seed-42 weapon checkpoint
separately and pass it with `--prior`.

```sh
PYTHONPATH=src python scripts/run_equipment_campaign.py --evaluate \
    --prior runs/mpfb-weapon-guides-iris-6525069/weapon-guides.pt
```

The evaluation reports the 192 rendered sword and axe comparisons,
paired improvements and regressions, and mean IoU and standard
deviation across completed seeds. Each weapon candidate also runs on
the same independently authored LPC axe. The visibility candidate
uses the original placement on all 384 rendered cases and the three
LPC designs. The summary records any missing checkpoints, and the
review directories preserve the original base images and equipment
overlays. The handedness trials also score reflected Blender inputs
with the left hand selected, and the LPC probe reports source-frame
grip and endpoint bias. The test frames are reserved for reporting.
Checkpoint selection uses validation only. A Qwen comparison can use the same
placement guides once these experiments establish a weapon baseline.

## Workspace SSH access

`hpc/ssh.config` uses your existing `iris-cluster` entry in `~/.ssh/config`.
It shares an authenticated connection for 30 minutes after the last session ends,
without forwarding your SSH agent. From the local project root, authenticate in
**your own terminal** (enter your key passphrase there, never in chat):

```sh
ssh -F hpc/ssh.config iris-cluster true
```

Subsequent workspace commands can reuse that connection:

```sh
ssh -F hpc/ssh.config -o BatchMode=yes iris-cluster 'hostname; pwd'
```

To close the shared connection explicitly:

```sh
ssh -F hpc/ssh.config -O exit iris-cluster
```

The profile requires an already trusted host key and an existing account/key
configuration. It does not copy keys or store credentials in the repository.

## TripoSR geometry pilot on Iris

This optional pilot keeps the environment, model weights, caches and meshes
in a private directory under Iris `$SCRATCH`. The workstation streams the
existing inputs directly into SSH. It never writes a local archive. Run
from the repository root after the [solid weapon study](../docs/DEPTH.md)
has produced `runs/blender-depth/fresh`. Check the scratch quota and
authenticate using the workspace SSH profile before submission.

```sh
ssh -F hpc/ssh.config iris-cluster 'df-ulhpc'
bash hpc/submit-triposr.sh
```

Record the printed scratch directory and Slurm job ID. Each submission
creates a fresh directory. The access host must have outbound HTTPS and
Python 3 and curl. The login step downloads CPython 3.11 wheels from
PyPI release metadata and checks each release file's SHA-256 before
staging it. It fetches the pinned [TripoSR source](https://github.com/VAST-AI-Research/TripoSR/tree/107cefdc244c39106fa830359024f6a2f1c78871),
[checkpoint and configuration](https://huggingface.co/stabilityai/TripoSR/tree/5b521936b01fbe1890f6f9baed0254ab6351c04a),
DINO configuration and offline packages. The checkpoint alone is 1.68 GB.
The job checks its SHA-256, uses the project's 2023b GPU environment and
requests one GPU for up to 20 minutes. The compute step runs offline.
The launcher uses alpha from the supplied image and CPU PyMCubes for
surface extraction, avoiding a separate background model and CUDA build.

The pilot compares six neutral images from `fresh-0/left` against 30
lunge and return frames each. Only the neutral cutout goes to TripoSR.
The first registration assumes the canonical +X camera, matches the
longer bounding-box dimension, centers the projection and estimates
grip depth from nearby vertices. The pilot scores eight registrations of
each generated mesh alongside the parametric control.

| Score key | How the candidate is attached |
|---|---|
| `triposr` | Original nearest-vertex estimate |
| `ray` | Midpoint of the first and last triangle intersections through the grip |
| `segment` | Midpoint of the thickest interval along the ray |
| `aligned` | Fit the neutral outline, then select the thickest interval |
| `free` | Adjust dimensions after the initial rigid fit |
| `plane` | Align the broad face and fit length, width and thickness |
| `metric` | Use perpendicular planes to estimate depth compression before fitting |
| `guarded` | Retain `aligned` if `metric` loses over two points of neutral IoU |

The [proportion study](../docs/PROPORTIONS.md) tests these controls on
deliberately distorted meshes and rebuilt Blender surfaces.

The [known-mesh check](../docs/REGISTRATION.md) documents how we tested
these choices before running a neural model. All variants and the parametric
control use the same Blender grip, normalized axes and renderer. The
metric is full silhouette IoU at alpha 128 before body occlusion. Empty
meshes score zero on all 30 frames. Earlier visible IoUs with estimated
poses measure a different task.

Retrieve just the report after completion, substituting the recorded
scratch directory for `PILOT_DIR`. The meshes remain on scratch.

```sh
mkdir -p runs/triposr
scp -F hpc/ssh.config iris-cluster:PILOT_DIR/results/scores.json runs/triposr/
```

### CPU fallback and mesh audit

When GPU scheduling stalls, use the same staged directory on Iris.
The CPU job shares the verified weights, wheels and inputs. It creates
a separate working directory and environment. It uses the same PyTorch
module with CPU inference and requests 16 cores. The [completed pilot](../docs/EQUIPMENT_FOLLOWUP.md#triposr-on-iris)
used this route. Avoid a duplicate run if the GPU job has started.

```sh
# On Iris, from the staged pilot directory
sbatch hpc/triposr-cpu.sbatch
# After completion, replace JOBID with the CPU job number
cd cpu-JOBID
sbatch ../hpc/triposr-audit.sbatch
```

Read `results-cpu/scores.json` and `results-cpu/audit.json` in that
directory. The audit requires all six saved meshes. It tests axis
conventions and thickness changes, and checks the moving scores of
three controls against the original run.

Local checks cover streaming, registration, scoring and the scratch
directory guards. Live staging and CPU inference succeeded on Iris.
The GPU launcher still needs a completed run.
