"""Prepare the first two independent-reference footwear authoring dossiers."""
import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .data import asset_path, load_dataset, require_development, rgba, save_json

DESIGNS = {
    "diagonal-strap": "Warm brown low shoe, one cream diagonal strap, one dark square buckle.",
    "split-cuff": "Slate mid-height boot, a shallow V at the outer cuff, one copper rivet on each side.",
}
VIEWS = ("north", "west", "south", "east")


def prepare(manifest, output):
    document, report = load_dataset(manifest)
    require_development(document)
    size = document["frame_size"]
    if size != [64, 64] or document.get("animation") != "walk":
        raise ValueError("Expected the expanded 64×64 footwear walk")
    guides = {}
    for view in VIEWS:
        candidates = [s for s in document["samples"] if s.get("view") == view]
        layouts = {(s["base"], s["reference_frame"]) for s in candidates}
        if len(layouts) != 1 or any(s["frames"] != candidates[0]["frames"] for s in candidates):
            raise ValueError(f"Expected a single body and frame layout for {view}")
        guides[view] = candidates[0]
    if output.exists():
        raise ValueError("Choose a new authoring directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".footwear-authoring-", dir=output.parent) as temp:
        staging = Path(temp) / "kit"
        staging.mkdir()
        (staging / "guides").mkdir()
        for view, guide in guides.items():
            body = asset_path(manifest.parent, guide["base"])
            shutil.copyfile(body, staging / "guides" / f"{view}.png")
        samples = []
        for design, brief in DESIGNS.items():
            folder = staging / design
            folder.mkdir()
            for view, guide in guides.items():
                sample_id = f"{design}-{view}"
                target = f"{design}/{view}-equipment.png"
                reference = f"{design}/{view}-reference.png"
                review = f"{design}/{view}-review.json"
                body = rgba(staging / "guides" / f"{view}.png")
                Image.new("RGBA", body.size).save(staging / target)
                Image.new("RGBA", tuple(size)).save(staging / reference)
                save_json(staging / review, {
                    "creator": "", "source": "", "rights": "", "method": "",
                    "image_sha256": "", "design_description": brief, "target_design_id": design,
                    "target_fingerprint": "",
                    "pairing_review": {"status": "pending", "reviewer": "", "notes": ""},
                })
                samples.append({
                    "id": sample_id, "design_id": design, "split": "test", "category": "footwear",
                    "view": view, "base": f"guides/{view}.png", "equipment": target,
                    "reference_frame": guide["reference_frame"], "frames": guide["frames"],
                    "reference": {"kind": "separately_authored", "image": reference, "provenance": review},
                })
        save_json(staging / "draft-dataset.json", {
            "schema_version": 1, "frame_size": size, "animation": "walk", "samples": samples,
            "body_guide_dataset_fingerprint": report["fingerprint"],
        })
        credits = manifest.parent / "CREDITS.csv"
        if credits.is_file():
            shutil.copyfile(credits, staging / "CREDITS.csv")
        briefs = "\n".join(f"- **{design}** — {brief}" for design, brief in DESIGNS.items())
        (staging / "README.md").write_text(
            "# Independent footwear authoring kit\n\n"
            f"{briefs}\n\n"
            "Reference authors draw the item in each direction on the 64×64 reference canvases. "
            "Give them the brief and reference canvases. Fitting authors receive the brief, the body guides, "
            "and the matching equipment sheets. Keep the two authoring passes independent.\n\n"
            "Draw equipment only on transparent layers. Keep the guide frame positions and dimensions. "
            "The draft preserves all eight walk tiles per view and the existing excluded reference index. "
            "Reviewers record provenance and accept a pairing only after seeing both sets of artwork. "
            "Blank canvases and pending review records deliberately fail dataset validation.\n"
        )
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.manifest, args.output)
