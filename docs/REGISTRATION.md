# Where is the grip inside a mesh?

A perfect weapon mesh can still rotate around the wrong point. We isolated
this error before running [TripoSR on Iris](../hpc/README.md#triposr-geometry-pilot-on-iris).
The experiment supplies the original Blender geometry and true rig motion.
It measures **registration alone**. No pretrained model ran in this test.

## Why the first method failed

The pilot centered and scaled a mesh using the bounding box of the neutral
equipment image. It estimated grip depth halfway between the closest and
farthest vertices near the grip's screen position. Blender can describe a
long handle with triangles whose vertices are all at the ends. Our six
pilot weapons were displaced along the camera axis by roughly 18–23 pixels
on average per design even though the neutral projection looked close.

A ray through the grip intersects the surfaces between vertices. On the
left-view arming sword, the intersection depths relative to the true grip
were approximately −15.15, −12.78, −5.28 and +5.38 pixels at the original
placement. The ray passed through the guard, an air gap and then the handle.
The two outer hits put the midpoint at −4.89 pixels. Pairing successive
hits and taking the thickest interval put it at +0.05 pixels.

## Measurement

We regenerated all eight weapons with the original Blender generators,
including bevels. For each reference we expressed the geometry in the
neutral camera frame and removed its translation and scale. The fitter
received the normalized candidate, the neutral cutout, the marked grip
and the neutral palm orientation. The comparison uses full silhouette
IoU at alpha 128. All methods use the same target grip and rotations.
Target equipment images are used only for scoring.

- **Vertex** repeats the original pilot with the Blender vertices.
- **Dense** repeats it with extra samples on the same triangles. Subdivision
  spaces samples at most one pixel apart along each edge at the original
  camera scale. This is a density sensitivity check using the known scale.
- **Ray** uses the first and last triangle intersections.
- **Segment** selects the thickest interval. Shared edge hits count once.
- **Aligned** first adjusts translation, uniform scale and three camera
  angles to match the neutral contour in both directions. It then applies
  the segment rule. If the mesh lacks paired edges, outline fitting is
  skipped. Odd hit counts fall back to the outer interval. A missed ray
  retains the previous estimate.
- **Known** uses the original attachment, which also checks how closely
  our triangle rasterizer matches the Blender masks.

## Results on original meshes

| Equipment layers | Vertex | Dense | Ray | Segment | Aligned | Known |
|---|---:|---:|---:|---:|---:|---:|
| Pilot, 180 | 15.50% | 77.01% | 79.82% | 95.92% | 97.57% | 99.46% |
| Remaining lunge and return, 1,740 | 27.70% | 86.72% | 89.24% | 96.23% | 97.91% | 99.55% |
| Four other motions, 960 | 34.88% | 84.48% | 85.28% | 96.64% | 97.88% | 99.38% |

The pilot uses six designs on the first body from the left camera.
The remaining group includes the other body and camera combinations
and the two original designs. These rows reuse the same arm motions.
The last row uses thrust, fold, feint and parry with the tapered longsword
and double crescent axe. We added that check after choosing the interval
rule on the lunge and return data. All clips come from previous studies.

**One frame can hide a bad attachment.** On the six neutral pilot images,
Vertex, Dense, Ray and Segment all scored 96.29%. Translation along the
viewing direction is invisible until the weapon turns. The much smaller
difference between Dense and Ray on moving frames shows why the sparse
Blender vertex result alone would overstate the improvement.

Aligned improved 745 of the 960 four-motion layers over Dense, lost 213
and tied twice. The largest loss was 3.42 percentage points. The longsword
improved from 72.29% to 98.07% while the axe rose from 96.67% to 97.70%.
Vertex missed 28 layers on these motions and 111 on the other lunge and
return cases. Dense and Aligned had zero misses across all three sets.

**Camera error check.** We applied a fixed rotation of 4°, −6° and 5°
around the camera X, Y and Z axes before registration, retaining the
original neutral artwork. Dense then scored 38.47%, 35.20% and 28.46%
in table order. Aligned scored 97.40%, 97.65% and 97.56%. This is one
controlled perturbation. An incorrect front face, missing handle or
distorted neural mesh could still defeat the fit. A thicker object
in front of the handle can fool the interval rule.

## Reproduction

Use the [existing Blender renders and compiled helpers](DEPTH.md#reproduce-the-comparisons)
with Blender on PATH. The script starts two CPU workers, passes evaluated
meshes in memory and writes only the [summary and code hashes](benchmarks/blender-registration.json).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B scripts/probe_registration.py
```

The [Iris pilot](../hpc/README.md#triposr-geometry-pilot-on-iris) retains
all four registration variants for the same generated mesh and adds
[proportion correction and a fallback](PROPORTIONS.md). The density
control and known placement are available only in the Blender diagnostic.
