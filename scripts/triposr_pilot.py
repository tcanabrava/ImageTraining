"""Stream the six-design pilot to Iris, or score isolated geometry there."""

import argparse
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from PIL import Image

SOURCE = Path("runs/blender-depth/fresh")
FILES = (
    "scripts/triposr_pilot.py",
    "scripts/weapon_depth.py",
    "scripts/mesh_registration.py",
    "scripts/fit_proportions.py",
    "scripts/skeleton_fit.py",
    "scripts/weapon_raster.cpp",
    "scripts/skeleton_edges.cpp",
    "hpc/environment.sh",
    "hpc/triposr.sbatch",
    "hpc/triposr-cpu.sbatch",
    "hpc/prepare-triposr.sh",
)


def add_bytes(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def pack(out):
    """No local staging directory. Send only neutral artwork, poses and binary masks."""
    data = json.loads((SOURCE / "frames.json").read_text())
    groups = {}
    with tarfile.open(fileobj=out, mode="w|") as archive:
        for path in FILES:
            archive.add(path, recursive=False)
        for row in data["frames"]:
            if (row["body"], row["view"]) != ("fresh-0", "left"):
                continue
            key = row["name"]
            group = groups.setdefault(key, dict(category=row["category"], targets=[]))
            part = row["parts"][0]
            axes = np.array(part["axes"])
            axes[:, 2] *= data["size"] / data["ortho_scale"]
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            record = dict(pose=row["pose"], grip=part["origin"][:2], axes=axes.tolist())
            path = SOURCE / row["folder"] / "unoccluded.png"
            if row["reference"]:
                record["axis"] = part["axes"][0][:2]
                group["neutral"] = record
                archive.add(path, f"inputs/{key}.png")
            else:
                record["file"] = f"targets/{key}-{row['pose']}.png"
                group["targets"].append(record)
                with Image.open(path) as art:
                    mask = art.getchannel("A").point(lambda x: 255 if x >= 128 else 0, mode="1")
                    buf = io.BytesIO()
                    mask.save(buf, format="PNG")
                    add_bytes(archive, record["file"], buf.getvalue())
        if len(groups) != 6 or any("neutral" not in g or len(g["targets"]) != 30 for g in groups.values()):
            raise ValueError("Expected six neutral references and 180 target masks")
        manifest = dict(scale=data["size"] / data["ortho_scale"], designs=groups)
        add_bytes(archive, "pilot.json", json.dumps(manifest).encode())


def guide(record, scale=1):
    return np.vstack((np.zeros(3), np.array(record["axes"]) * scale))


def register(vertices, ref, box):
    """Map the canonical +X camera to pixel coordinates and attach the mesh at the grip."""
    xyz = np.array(vertices, dtype=float)[:, [1, 2, 0]] * [1, -1, -1]
    lo, hi = xyz.min(0), xyz.max(0)
    extent = (hi - lo)[:2].max()
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Degenerate mesh")
    a, b = np.array(box).reshape(2, 2)
    xyz = (xyz - (hi + lo) / 2) * (b - a).max() / extent
    xyz[:, :2] += (a + b) / 2 - ref["grip"]
    # Approximate the grip's hidden depth by the midplane of the nearest surface samples.
    radius = np.linalg.norm(xyz[:, :2], axis=1)
    nearby = xyz[radius <= radius.min() + 2, 2]
    xyz[:, 2] -= (nearby.min() + nearby.max()) / 2
    return xyz @ np.linalg.inv(ref["axes"])


def condition(art, box):
    crop = art.crop(box)
    side = int(np.ceil(max(crop.size) / 0.85))
    canvas = Image.new("RGB", (side, side), (128, 128, 128))
    canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2), crop.getchannel("A"))
    return canvas


def iou(prediction, truth):
    a = np.asarray(prediction.getchannel("A")) >= 128
    b = np.asarray(truth, dtype=bool)
    if a.shape != b.shape or not b.any():
        raise ValueError("Expected a nonempty target mask on the same canvas")
    return float((a & b).sum() / (a | b).sum())


def guard(aligned, metric, faces, ref, alpha):
    """Reject a clear loss of neutral overlap. Ties retain the depth correction."""
    import weapon_depth as depth

    rgb = np.zeros((*alpha.shape, 3), np.uint8)

    def score(v):
        image = depth.render(
            dict(vertices=v, faces=faces), rgb, ref["grip"], guide(ref), ref["grip"], guide(ref)
        )
        return iou(image, alpha >= 128)

    return aligned if score(aligned) - score(metric) > 0.02 else metric


def reconstruct(model, art, neutral, path):
    import torch
    import mesh_registration
    from fit_proportions import correct

    box = art.getchannel("A").point(lambda x: 255 if x >= 128 else 0).getbbox()
    with torch.inference_mode():
        codes = model([condition(art, box)], device=str(next(model.parameters()).device))
        try:
            mesh = model.extract_mesh(codes, has_vertex_color=False, resolution=256)[0]
        except ValueError as exc:
            if "Surface level" in str(exc):
                return None
            raise
    if not len(mesh.faces):
        return None
    vertices = register(mesh.vertices, neutral, box)
    faces = np.asarray(mesh.faces)
    alpha = np.array(art.getchannel("A"))
    alternatives = mesh_registration.variants(vertices, faces, neutral, alpha)
    aligned = alternatives["aligned"]
    alternatives.update(correct(vertices, aligned, faces, neutral, alpha))
    alternatives["guarded"] = guard(aligned, alternatives["metric"], faces, neutral, alpha)
    np.savez_compressed(path, vertices=vertices, faces=mesh.faces, **alternatives)
    return {
        name: dict(vertices=points, faces=mesh.faces)
        for name, points in dict(triposr=vertices, **alternatives).items()
    }


def load_model(device):
    import torch
    from omegaconf import OmegaConf
    from tsr.system import TSR

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Run on an allocated Iris GPU")
    cfg = OmegaConf.load("model/config.yaml")
    OmegaConf.resolve(cfg)
    model = TSR(cfg)
    model.load_state_dict(torch.load("model/model.ckpt", map_location="cpu", weights_only=True))
    model.renderer.set_chunk_size(8192)
    model.eval().to(device)
    return model


def evaluate(model, data, output):
    import weapon_depth as depth

    rows = []
    missing = []
    methods = ("triposr", "ray", "segment", "aligned", "free", "plane", "metric", "guarded")
    for key, group in data["designs"].items():
        ref = group["neutral"]
        art = Image.open(f"inputs/{key}.png").convert("RGBA")
        rgb = depth.texture(art)
        neutral = guide(ref, data["scale"])
        solid = depth.reconstruct(art, ref["grip"], ref["axis"], neutral, group["category"])
        neural = reconstruct(model, art, ref, output / f"{key}.npz")
        if neural is None:
            missing.append(key)
            neural = dict.fromkeys(methods)
        for record in group["targets"]:
            scores = {}
            with Image.open(record["file"]) as mask:
                for method, mesh in dict(parametric=solid, **neural).items():
                    if mesh is None:
                        scores[method] = 0.0
                        continue
                    image = depth.render(mesh, rgb, ref["grip"], neutral, record["grip"], guide(record))
                    scores[method] = iou(image, mask)
            rows.append(dict(design=key, pose=record["pose"], **scores))
        print("Scored", key, flush=True)
    means = {k: float(np.mean([r[k] for r in rows])) for k in ("parametric", *methods)}
    return dict(metric="full mask IoU at true rig poses", missing=missing, means=means, rows=rows)


def run(device):
    import torch

    output = Path("results" if device == "cuda" else "results-cpu")
    data = json.loads(Path("pilot.json").read_text())
    model = load_model(device)
    output.mkdir()
    report = evaluate(model, data, output)
    report["device"] = device
    if device == "cuda":
        report.update(gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated())
    (output / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["means"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "score"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.action == "pack":
        pack(sys.stdout.buffer)
    else:
        run(args.device)
