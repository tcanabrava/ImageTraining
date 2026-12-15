# Resolving tied sprite rotations

**Decision — retain the original default.** The new method improved the original chop by 5.78 percentage points. The gain on three additional designs was just 0.20 points. Even selecting the best donor tie with access to the new item's true mask would add only 1.10 points over the new method there. The next experiment should test joint grip and direction prediction.

## Experiment

The [audit](FITTING_IOU_AUDIT.md) identified integer rotations of a short donor sprite with equal mask overlap and different transfer quality. The [comparison policy](../configs/mana-world-donor-plateaus.json) was fixed before scoring the additional designs. The comparison saves all four placements before evaluating the destination frames.

* Original uses the existing coarse sweep and local refinement.
* Dense first and dense middle examine every integer degree and translations within 44 pixels per axis. They select the first or upper middle maximum after sorting by signed angle, x and y.
* Plateau groups consecutive optimal angles at each displacement on a circle. It chooses the longest run, then the smallest displacement magnitude, then the central angle nearest zero. It records every run so a later stage can recover disconnected alternatives. This is a deterministic tie policy, with no temporal inputs.
* Best tied uses the target after freezing the decisions. It measures the maximum attainable by choosing among the same donor maxima. It cannot change the reference, pivot or motion model.

| Mean visible IoU by cel | Cels | Original | Dense first | Dense middle | Plateau | Best tied |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 80 | 28.18% | 26.89% | 32.35% | 30.17% | 34.60% |
| Original chop | 16 | 45.26% | 47.31% | 51.04% | 51.04% | 51.04% |
| Additional designs | 68 | 32.87% | 33.32% | 33.10% | 33.06% | 34.16% |

On the original chop, exhaustive search with first-winner ordering adds 2.05 points, then tie handling adds 3.73. On the additional set those changes contribute +0.45 and −0.25 points. Although 40 of 68 transfers have tied donor poses, many of the alternatives render similar masks. Plateau improves 15 cels, worsens 16 and leaves 37 unchanged. Compare the [per-action and per-design scores](benchmarks/mana-world-donor-plateaus.json).

The adoption rule requires no decrease on any validation action and an improvement on the additional set. Walk rose from 20.63% to 23.69%, regular attack from 28.85% to 29.65%, and two-handed attack moved from 50.1695% to 50.1678%. This last small decrease technically fails the rule. The weak additional result is the more important limitation.

## Scope and reproducibility

Validation uses the existing placement-stage donor bank. The chop retains its original item-specific pivots. The additional set uses the same short-sword donor with a fixed (80, 102) pivot for every item, both lateral directions, and matching authored timing. Dagger, Jackal and Lider provide walk and regular attack. Only dagger provides chop. Its final chop cel is empty in both directions. The first run of this comparison stopped on empty targets, so I retained both as zero for every method and reported a second summary on the 66 nonempty targets (33.86% to 34.07%). The additional set shares the asset collection, donor and motions. It tests transfer to other designs under this pivot convention. Mirrored sides and reused donor frames are correlated.

Run with the pinned Mana World cache, authored training export and placement-stage candidate bank in place. The additional file digests record the local cache used here.

```sh
PYTHONPATH=src python3 scripts/measure_donor_registration.py
PYTHONPATH=src python3 scripts/measure_mana_world_chop_transfer.py --registration plateau
python3 -m pytest -q
```

The first command writes frozen tracks, per-frame scores and a summary to `runs/mana-world-donor-plateaus/`. The second exports inspectable equipment layers and motion profiles under `runs/mana-world-chop-transfer-plateau/`. Omitting the flag retains the earlier behavior. The original summary replay matched byte for byte. All 16 new same-action scores matched the exported-atlas evaluation to 1e-10.
