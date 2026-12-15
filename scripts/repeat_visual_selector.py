"""Post-hoc sensitivity to selector initialization and sampling, keeping the banks fixed."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from statistics import mean

import torch

from equipment_fitter.data import save_json
import train_visual_selector as visual

SEEDS = range(42, 47)


def repeat(task):
    torch.set_num_threads(3)
    source, seed = task
    cfg = dict(visual.banks.read(visual.CONFIG), selector_seed=seed)
    x, _, train_hash = visual.inputs(source)
    model = visual.fit(x, visual.labels(source, train_hash), cfg)
    valid, _, valid_hash = visual.inputs("validation")
    bank, trials = visual.select_policy(visual.predict(model, valid), visual.labels("validation", valid_hash))
    selected = trials[bank]["selected"]
    images, _, test_hash = visual.inputs("test")
    choices = visual.decisions(visual.predict(model, images), visual.banks.BANKS[bank], selected["margin"])
    if seed == visual.banks.read(visual.CONFIG)["selector_seed"]:
        original = visual.banks.read(visual.OUTPUT / f"test-{source}-choices.json")
        if choices.tolist() != original["choices"][bank]:
            raise ValueError("First seed failed to reproduce")
    return dict(
        seed=seed,
        source=source,
        bank=bank,
        validation=selected,
        choices=choices.tolist(),
        test_hash=test_hash,
    )


def summarize(records):
    _, rows, test_hash = visual.inputs("test")
    scores = visual.labels("test", test_hash)
    poses = sorted({r["pose"] for r in rows})
    for r in records:
        if r["test_hash"] != test_hash:
            raise ValueError("Bank changed")
        cols = visual.banks.BANKS[r["bank"]]
        values = scores[:, cols].gather(1, torch.tensor(r["choices"])[:, None]).flatten()
        delta = values - scores[:, 1]
        r["visible"] = values.mean().item()
        r["gain"] = delta.mean().item()
        r["gain_excluding"] = {
            p: delta[[i for i, row in enumerate(rows) if row["pose"] != p]].mean().item() for p in poses
        }
        del r["choices"]
    return dict(
        central=scores[:, 1].mean().item(), mean_visible=mean(r["visible"] for r in records), runs=records
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        records = list(pool.map(repeat, [(s, i) for s in visual.SOURCES for i in SEEDS]))
    save_json(visual.OUTPUT / "repeat-choices.json", records)
    save_json(
        visual.OUTPUT / "repeats.json",
        {s: summarize([r for r in records if r["source"] == s]) for s in visual.SOURCES},
    )
