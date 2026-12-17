"""Score frozen elbow alternatives and the existing geometry and skeleton baselines."""

import argparse
from pathlib import Path
import torch

from equipment_fitter.data import save_json
from measure_consensus import assemble, banks, score
from measure_gripgate import gate, estimator, look, pair
from measure_palm_anatomy import digest, fresh
from measure_skeleton import pose
from measure_temporal_palm import clip_inputs, scale_marks
import palm_radial
from solve_elbow import ROOT, CONFIG, STUDIES, inputs, protocol, skeleton
from train_joint_grip import image, read

METHODS = ("geometry", "regularized", "polish", "local", "path")


def dataset(study):
    if study == "reserved":
        return fresh(read(CONFIG), ROOT)
    other = palm_radial if study == "radial" else gate
    return fresh(read(other.CONFIG), other.OUTPUT)


@torch.inference_mode()
def prepare():
    """Run the same frozen geometry stack as the previous benchmark."""
    data = assemble(ROOT, CONFIG)
    dest = ROOT / "fresh-test"
    samples = list(clip_inputs(data, dest, "flat"))
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    extra = {}
    estimate, _ = estimator(hashes, extra)
    directional = pair.load_models(extra)
    fusion = look.load(extra)
    models = gate.load(extra)
    records = {}
    for ref, paths, grip, axis, clips, entries in samples:
        images = [image(p) for p in paths]
        direct, risk = estimate(ref, paths, grip, axis, images, clips)
        for sl in clips:
            f, b, x, _ = look.candidates(direct[sl], images[sl], risk[sl], grip, axis, directional)
            fused, _ = look.predict(fusion, f, b, x)
            features = gate.describe(f, b, fused, images[sl], risk[sl], grip, axis)
            xy = gate.positions(models, features)["geometry"]
            fits = gate.replace_grip(fused, xy * data[1])
            for t, frame in enumerate(entries[sl]):
                for key, part in frame:
                    records[key] = dict(poses=scale_marks(part, axis, grip, dict(geometry=fits[t].tolist())))
        print(ref, len(records), flush=True)
    save_json(ROOT / "geometry.json", dict(records=records, hashes=hashes | extra))


def geometry(study):
    if study == "reserved":
        return ROOT / "geometry.json"
    return skeleton.ROOT / ("fresh-test" if study == "radial" else "replay") / "predictions.json"


def policy(study, data):
    return dict(
        trial=digest(Path(__file__)),
        manifest=digest(data[0] / "frames.json"),
        geometry=digest(geometry(study)),
        tracks=digest(ROOT / f"{study}.json"),
        **protocol(study),
    )


def run(study):
    data = dataset(study)
    path, folder = inputs(study)
    saved = read(ROOT / f"{study}.json")
    if saved["policy"] != protocol(study):
        raise ValueError("Solver changed")
    old = read(geometry(study))["records"]
    base = read(path)["clips"]
    if set(saved["clips"]) != set(base):
        raise ValueError("Different clip sets")
    records = {}
    for row, ref in data[-1]:
        k = row["folder"]
        name, index = k.rsplit("/", 1)[0].rsplit("-", 1)
        clip = base[name]
        estimates = clip["estimates"] | saved["clips"][name]["estimates"]
        p = ref["parts"][0]
        poses = {"geometry": old[k]["poses"]["geometry"]}
        for m in METHODS[1:]:
            poses[m] = pose(
                estimates[m]["guides"][int(index)], clip["neutral"], p["origin"][:2], p["axes"][0][:2]
            )
        if study != "reserved" and poses["regularized"] != old[k]["poses"]["regularized"]:
            raise ValueError("Baseline pose changed")
        records[k] = dict(poses=poses)
    dest = ROOT / study
    dest.mkdir(exist_ok=True)
    rows = score(data, folder.parent, dest, records, policy(study, data), methods=METHODS)
    if study != "reserved":
        previous = {r["folder"]: r for r in read(geometry(study).parent / "frames.json")}
        if any(r[m] != previous[r["folder"]][m] for r in rows for m in METHODS[:2]):
            raise ValueError("Inconsistent baseline scores")


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=(*STUDIES, "prepare"))
    study = parser.parse_args().study
    if study == "prepare":
        prepare()
    else:
        run(study)
