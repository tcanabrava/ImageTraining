"""Compare the editor's visible-track and fallback policy on two demo motions."""
import json
from pathlib import Path
from statistics import mean

import numpy as np

from equipment_fitter.data import rgba, save_json
from measure_mpfb_sword_anchor_density import LAYOUTS, alpha_mask, mask_iou
from measure_mpfb_sword_keyframes import interpolate_cubic
from measure_mpfb_sword_visibility import landmarks, warp_profile
from run_grip_editor import Tracker, prepared_demos
from train_mpfb_sword_refiner import TEST_STYLE

OUTPUT = Path("runs/grip-editor-check")


def compare_demo(tracker, motion, demo, keyframes):
    root = Path(f"runs/mpfb-sword-{motion}-inbetweens-3")
    metadata = json.loads((root / "poses.json").read_text())
    names = metadata["poses"][1:]
    images = [rgba(path) for path in demo["paths"]]
    guides = {name: landmarks(root / "renders" / name, images[0].size) for name in names}
    reference = rgba(demo["reference_path"])
    source = landmarks(root / "renders/neutral", reference.size)
    manual = {item["name"]: item["grip"] for item in demo["manifest"]["frames"] if item["grip"]}
    marks = [(names.index(name), *manual[name]) for name in keyframes]
    marks.sort()
    tracked = tracker.track(images, marks)
    times = np.array([mark[0] for mark in marks])
    points = np.array([mark[1:] for mark in marks])
    rows = []
    # Exclude every original manually marked frame from both layouts.
    excluded = set(demo_frame["name"] for demo_frame in demo["manifest"]["frames"] if demo_frame["grip"])
    for index, name in enumerate(names):
        if name in excluded:
            continue
        base_path = root / "renders" / name
        truth = guides[name]
        target = alpha_mask(rgba(base_path / f"{TEST_STYLE}.png"))
        prior = interpolate_cubic(index, times, points)
        proposal = tracked[index]["point"]
        used = proposal is not None and not tracked[index]["needs_review"]
        editor = np.array(proposal) if used else prior
        scores = {
            label: {
                "mask_iou": mask_iou(warp_profile(reference, source, truth, grip), target),
                "grip_error_pixels": float(np.linalg.norm(grip - truth["grip"])),
            } for label, grip in (("interpolation", prior), ("editor", editor))
        }
        rows.append({"frame": name, "tracker_used": used, "flagged": tracked[index]["needs_review"], "scores": scores})
    return rows


def main():
    OUTPUT.mkdir(exist_ok=True)
    tracker = Tracker("cpu")
    report = {
        "scope": "Two existing demo motions with visual grip marks. Blender blade guides are shared. "
                 "The same annotated frames are excluded from both layouts.",
        "motions": {},
    }
    for motion, demo in prepared_demos(prefer_high_resolution=False).items():
        report["motions"][motion] = {}
        for layout in ("four_marks", "six_marks_near_crossing"):
            rows = compare_demo(tracker, motion, demo, LAYOUTS[layout])
            report["motions"][motion][layout] = {
                "frames": len(rows),
                "tracker_used": sum(row["tracker_used"] for row in rows),
                "flagged": sum(row["flagged"] for row in rows),
                "mean": {method: {metric: mean(row["scores"][method][metric] for row in rows)
                                  for metric in ("mask_iou", "grip_error_pixels")}
                         for method in ("interpolation", "editor")},
                "frames_scored": rows,
            }
            print(motion, layout, report["motions"][motion][layout]["mean"], flush=True)
    save_json(OUTPUT / "comparison.json", report)


if __name__ == "__main__":
    main()
