"""Serve the local sprite attachment editor, skeleton fitter and point trackers."""
import argparse
import base64
from binascii import Error as Base64Error
from functools import partial
from hashlib import file_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
import io
import json
from pathlib import Path
import math
import os
import sys
import threading
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from PIL import Image, UnidentifiedImageError

from headwear_fit import estimate_tracks, model_instance
from editor_skeleton import Skeleton

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "src"))
from equipment_fitter.rigid_motion import fit_motion_marks, motion_layout, render_equipment_atlas, valid_pose_reference_name

APP = WORKSPACE / "apps/grip-editor"
CACHE = WORKSPACE / "data/cache/cotracker3"
TRACKER_SOURCE = CACHE / "co-tracker-82e02e8029753ad4ef13cf06be7f4fc5facdda4d"
TRACKER_WEIGHTS = CACHE / "scaled_offline.pth"
TRACKER_DIGEST = "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834"
DEMO_MOTIONS = {"diagonal": "Diagonal swing", "return-cut": "Return cut"}
TRIAL_MOTIONS = {"inside-sweep": "Inside sweep", "high-cross": "High cross"}
MAX_FRAMES = 120
MAX_DIMENSION = 512
MAX_REQUEST_BYTES = 48 * 1024 * 1024
HEAD_CHECKPOINT = WORKSPACE / "runs/mpfb-headwear-fit/headwear.pt"
MAX_SHEET_SIDE = 4096
MOTION_EXAMPLE = {
    "base.png": WORKSPACE / "data/lpc-rigid-tool-walk/west/base.png",
    "reference.png": WORKSPACE / "runs/lpc-tool-motion-corrections/references/hammer.png",
    "motion.json": WORKSPACE / "runs/lpc-tool-motion-corrections/profiles/six_corrections-west.json",
}
SWING_EXAMPLE = {
    name: WORKSPACE / "runs/lpc-tool-swing/axe-west" / name
    for name in ("base.png", "reference.png", "motion.json")
}
POSE_BANK_EXAMPLE = {
    **{key: WORKSPACE / "runs/lpc-tool-swing/axe-west" / name for key, name in
       (("base.png", "base.png"), ("reference.png", "reference.png"), ("motion.json", "pose-bank-diagnostic-motion.json"))},
    **{f"cel-{index}.png": WORKSPACE / "runs/lpc-tool-swing/axe-west/poses" / f"cel-{index}.png" for index in (5, 3, 0)},
}


def prepared_demos(*, prefer_high_resolution=True, annotation_trial=None):
    result = {}
    marks_path = WORKSPACE / "configs/mpfb-sword-fresh-grip-marks.json"
    marks = json.loads(marks_path.read_text()) if marks_path.is_file() else {}
    clips = []
    motions = TRIAL_MOTIONS if annotation_trial else DEMO_MOTIONS
    for motion, title in motions.items():
        root = WORKSPACE / f"runs/mpfb-sword-{motion}-inbetweens-3"
        selected = root
        if annotation_trial:
            selected = root.with_name(f"{root.name}-384px-editor")
        elif prefer_high_resolution:
            candidates = (root.with_name(f"{root.name}-384px-editor"), root.with_name(f"{root.name}-384px"), root)
            selected = next((candidate for candidate in candidates if (candidate / "poses.json").is_file()), root)
        clips.append((motion, motion, title, selected))
        if selected != root and not annotation_trial:
            clips.append((motion, f"{motion}-96", title, root))
    for motion, demo_id, title, root in clips:
        source_manifest = root / "poses.json"
        if not source_manifest.is_file():
            continue
        metadata = json.loads(source_manifest.read_text())
        paths = {pose: root / "renders" / pose / "base.png" for pose in metadata["poses"][1:]}
        neutral = root / "renders/neutral"
        reference = neutral / "unoccluded-reference.png"
        if not reference.is_file():
            reference = neutral / "sword-crystal.png"
        if not reference.is_file() or not (neutral / "width-landmarks.json").is_file() or any(
            not path.is_file() or not (path.parent / "width-landmarks.json").is_file() for path in paths.values()
        ):
            continue

        def guide(folder):
            landmarks = json.loads((folder / "width-landmarks.json").read_text())
            vector = np.array(landmarks["tip"]) - landmarks["guard"]
            length = float(np.linalg.norm(vector))
            normal = np.array((-vector[1], vector[0])) / length
            width = sum(abs(np.dot(np.array(landmarks[key]) - landmarks["guard"], normal))
                        for key in ("blade_edge", "blade_face"))
            return {"angle": float(np.arctan2(vector[1], vector[0])), "length": length, "width": float(width),
                    "grip": landmarks["grip"]}

        source = guide(neutral)
        source_size = image_size(reference)
        src_grip = [p * side for p, side in zip(source["grip"], source_size)]
        src_tip = [value + delta * source["length"] * side for value, delta, side in zip(
            src_grip, (math.cos(source["angle"]), math.sin(source["angle"])), source_size
        )]
        frames = []
        for index, (pose, path) in enumerate(paths.items()):
            blade = guide(path.parent)
            grip = None if annotation_trial else marks.get(motion, {}).get(pose)
            if grip is not None and source_size != (96, 96):
                grip = [position * side for position, side in zip(blade["grip"], source_size)]
            frame = {"name": pose, "url": f"/demo/{demo_id}/{index}.png", "grip": grip}
            if annotation_trial != "manual-guides":
                frame["guide"] = {"angle": blade["angle"], "length": blade["length"] / source["length"],
                                  "width": blade["width"] / source["width"]}
            frames.append(frame)
        review_root = WORKSPACE / "runs/grip-studio-high-resolution-review" / motion
        review_marks = review_root / "grip-marks.json"
        review_targets = [review_root / f"{index + 1:03d}-{pose}" / "target.png"
                          for index, pose in enumerate(paths)]
        review = None
        if (not annotation_trial and source_size == (384, 384) and review_marks.is_file()
                and all(path.is_file() for path in review_targets)):
            review = {"marks": f"/demo/{demo_id}/review.json"}
            for index, frame in enumerate(frames):
                frame["target"] = f"/demo/{demo_id}/{index}-target.png"
        result[demo_id] = {
            "paths": list(paths.values()), "reference_path": reference,
            "neutral_path": neutral / "base.png",
            "review_marks": review_marks if review else None,
            "review_targets": review_targets if review else [],
            "manifest": {
                "id": demo_id, "name": f"{title} · {source_size[0]} px", "frames": frames,
                "hasNeutral": (neutral / "base.png").is_file() and not annotation_trial,
                "reference": {"url": f"/demo/{demo_id}/reference.png", "grip": src_grip, "tip": src_tip},
                "review": review,
            },
        }
    return result


def image_size(path):
    with Image.open(path) as image:
        return image.size


def read_png(value, maximum=MAX_DIMENSION):
    prefix = "data:image/png;base64,"
    if not isinstance(value, str) or not value.startswith(prefix):
        raise ValueError("Frames must be PNG images.")
    try:
        raw = base64.b64decode(value[len(prefix):], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "PNG" or min(image.size) < 2 or max(image.size) > maximum:
                raise ValueError(f"PNG dimensions must be between 2 and {maximum} pixels.")
            return raw, image.convert("RGBA")
    except (Base64Error, UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Invalid PNG image.") from error


def tracking_queries(raw, count, size, maximum=24):
    if not isinstance(raw, list) or not 1 <= len(raw) <= maximum:
        raise ValueError(f"Add between 1 and {maximum} anchor marks.")
    marks = []
    for mark in raw:
        if not isinstance(mark, dict):
            raise ValueError("Each grip mark needs a frame and point.")
        frame, point = mark.get("frame"), mark.get("point")
        if type(frame) is not int or not 0 <= frame < count:
            raise ValueError("Invalid mark frame.")
        if not isinstance(point, list) or len(point) != 2 or any(
            type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < limit
            for value, limit in zip(point, size)
        ):
            raise ValueError("A grip mark lies outside its frame.")
        marks.append((frame, float(point[0]), float(point[1])))
    if len({mark[0] for mark in marks}) != len(marks):
        raise ValueError("Use one grip mark per frame.")
    return sorted(marks)


def sheet_export(layers, layout):
    if not isinstance(layout, dict):
        raise ValueError("Invalid spritesheet layout.")
    keys = ("width", "height", "frameWidth", "frameHeight", "firstCell", "duration")
    if not all(type(layout.get(key)) is int for key in keys):
        raise ValueError("The spritesheet layout must contain integer dimensions and timing.")
    width, height, frame_width, frame_height, first, duration = (layout[key] for key in keys)
    if not (2 <= frame_width <= width <= MAX_SHEET_SIDE and 2 <= frame_height <= height <= MAX_SHEET_SIDE
            and width % frame_width == height % frame_height == 0 and 16 <= duration <= 60000):
        raise ValueError("Invalid spritesheet grid or frame time.")
    columns = width // frame_width
    cells = columns * (height // frame_height)
    if first < 1 or first + len(layers) - 1 > cells or any(layer.size != (frame_width, frame_height) for layer in layers):
        raise ValueError("The equipment layers do not match the spritesheet cells.")
    sheet = Image.new("RGBA", (width, height))
    frames = []
    for index, layer in enumerate(layers):
        cell = first + index - 1
        x, y = (cell % columns) * frame_width, (cell // columns) * frame_height
        sheet.paste(layer, (x, y))
        frames.append({"cell": cell + 1, "x": x, "y": y, "width": frame_width, "height": frame_height,
                       "durationMs": duration, "file": f"equipment/{index + 1:03d}.png"})
    png = io.BytesIO()
    sheet.save(png, "PNG")
    manifest = {"image": "equipment.png", "width": width, "height": height, "frames": frames}
    return png.getvalue(), json.dumps(manifest, indent=2) + "\n"


def combine_tracks(tracks, visible, marks, size):
    result = []
    for frame, points in enumerate(tracks):
        left = next((index for index in reversed(range(len(marks))) if marks[index][0] <= frame), None)
        right = next((index for index, mark in enumerate(marks) if mark[0] >= frame), None)
        if left is not None and left == right:
            result.append({"point": list(marks[left][1:]), "agreement": 0.0, "needs_review": False})
            continue
        neighbors = [index for index in (left, right) if index is not None]
        candidates = [i for i in neighbors if visible[frame, i] and np.isfinite(points[i]).all()
                      and all(0 <= p < dim for p, dim in zip(points[i], size))]
        agreement = None
        if len(candidates) == 2:
            agreement = float(np.linalg.norm(points[left] - points[right]))
            ratio = (frame - marks[left][0]) / (marks[right][0] - marks[left][0])
            point = (points[left] * (1 - ratio) + points[right] * ratio).tolist()
        else:
            point = points[candidates[0]].tolist() if candidates else None
        threshold = max(size) * (3 / 96)
        result.append({"point": point, "agreement": agreement,
                       "needs_review": len(candidates) < len(neighbors) or (agreement or 0) > threshold})
    return result


class Tracker:
    def __init__(self, device, resolution=None):
        self.device = device
        self.resolution = resolution
        self.model = None
        self.lock = threading.Lock()

    @property
    def available(self):
        return TRACKER_WEIGHTS.is_file() and (TRACKER_SOURCE / "cotracker/predictor.py").is_file()

    def track(self, images, marks):
        points, visible = self.track_points(images, marks)
        return combine_tracks(points, visible, marks, images[0].size)

    def track_points(self, images, marks):
        if not self.available:
            raise RuntimeError("The CoTracker3 source or checkpoint is missing. See the editor setup instructions.")
        import torch
        with self.lock:
            if self.model is None:
                with TRACKER_WEIGHTS.open("rb") as weights:
                    if file_digest(weights, "sha256").hexdigest() != TRACKER_DIGEST:
                        raise RuntimeError("The CoTracker3 checkpoint failed its checksum.")
                sys.path.insert(0, str(TRACKER_SOURCE))
                from cotracker.predictor import CoTrackerPredictor
                if self.device == "cpu":
                    torch.set_num_threads(4)
                self.model = CoTrackerPredictor(checkpoint=str(TRACKER_WEIGHTS), offline=True, v2=False)
                if self.device == "cpu":
                    self.model.interp_shape = (256, 256)
                if self.resolution is not None:
                    self.model.interp_shape = self.resolution
                self.model = self.model.eval().to(self.device)
            pixels = np.stack([
                np.asarray(Image.alpha_composite(Image.new("RGBA", image.size, "#dce3e8"), image).convert("RGB"))
                for image in images
            ])
            video = torch.from_numpy(pixels).permute(0, 3, 1, 2)[None].float().to(self.device)
            queries = torch.tensor([marks], dtype=torch.float32, device=self.device)
            with torch.inference_mode():
                tracks, visible = self.model(video, queries=queries, backward_tracking=True)
            points = tracks[0].detach().cpu().numpy()
            validity = visible[0].reshape(len(images), len(marks)).detach().cpu().numpy().astype(bool)
        return points, validity


class HeadwearEstimator:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.model = None
        self.pairwise = False
        self.motion_weight = 1.0
        self.lock = threading.Lock()

    @property
    def learned_available(self):
        return self.checkpoint.is_file() and find_spec("torch") is not None

    def track(self, images, marks, learned=False):
        model = None
        if learned:
            if not self.learned_available:
                raise RuntimeError("The trained head locator is unavailable. Use the silhouette locator or train a checkpoint.")
            import torch

            with self.lock:
                if self.model is None:
                    torch.set_num_threads(4)
                    checkpoint = torch.load(self.checkpoint, weights_only=True, map_location="cpu")
                    pairwise = checkpoint.get("pairwise", False)
                    candidate = model_instance(4 if pairwise else 2)
                    candidate.load_state_dict(checkpoint["model"])
                    self.pairwise = pairwise
                    self.motion_weight = checkpoint.get("motion_weight", 1.0)
                    self.model = candidate.eval()
                model = self.model
        positions, visible = estimate_tracks(images, marks, model, pairwise=learned and self.pairwise,
                                             motion_weight=self.motion_weight if learned else 1.0)
        return combine_tracks(positions, visible, marks, images[0].size)


class EditorHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, demos, tracker, headwear, skeleton=None, **kwargs):
        self.demos = demos
        self.tracker = tracker
        self.headwear = headwear
        self.skeleton = skeleton
        super().__init__(*args, **kwargs)

    def send_data(self, body, content_type, status=200, *, attachment=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, value, status=200):
        self.send_data(json.dumps(value).encode(), "application/json", status)

    def do_GET(self):
        path = urlsplit(self.path).path
        files = {"/": ("index.html", "text/html; charset=utf-8"),
                 "/editor.js": ("editor.js", "text/javascript; charset=utf-8"),
                 "/motion": ("motion.html", "text/html; charset=utf-8"),
                 "/motion-editor.js": ("motion-editor.js", "text/javascript; charset=utf-8"),
                 "/editor.css": ("editor.css", "text/css; charset=utf-8")}
        if path in files:
            name, content_type = files[path]
            self.send_data((APP / name).read_bytes(), content_type)
        elif path == "/api/motion-example":
            self.send_json({"available": all(file.is_file() for file in MOTION_EXAMPLE.values()),
                            "swing_available": all(file.is_file() for file in SWING_EXAMPLE.values()),
                            "pose_bank_available": all(file.is_file() for file in POSE_BANK_EXAMPLE.values())})
        elif path.startswith("/motion-example/"):
            name = path.removeprefix("/motion-example/")
            folder, _, filename = name.rpartition("/")
            example = {"": MOTION_EXAMPLE, "swing": SWING_EXAMPLE, "pose-bank": POSE_BANK_EXAMPLE}.get(folder, {})
            asset = example.get(filename)
            if asset is None or not asset.is_file():
                self.send_json({"error": "Motion example is unavailable."}, 404)
            else:
                self.send_data(asset.read_bytes(), "application/json" if asset.suffix == ".json" else "image/png")
        elif path == "/api/demos":
            self.send_json({"demos": [demo["manifest"] for demo in self.demos.values()],
                            "skeleton_available": bool(self.skeleton and self.skeleton.available),
                            "tracker_available": self.tracker.available,
                            "learned_head_available": self.headwear.learned_available})
        elif path.startswith("/demo/"):
            _, _, motion, filename, *rest = (path + "/").split("/")
            demo = self.demos.get(motion)
            asset = None
            content_type = "image/png"
            if demo and rest == [""]:
                if filename == "reference.png":
                    asset = demo["reference_path"]
                elif filename == "review.json":
                    asset = demo["review_marks"]
                    content_type = "application/json"
                elif filename.endswith("-target.png") and filename[:-11].isdigit():
                    index = int(filename[:-11])
                    if index < len(demo["review_targets"]):
                        asset = demo["review_targets"][index]
                elif filename.endswith(".png") and filename[:-4].isdigit():
                    index = int(filename[:-4])
                    if index < len(demo["paths"]):
                        asset = demo["paths"][index]
            if asset is None:
                self.send_json({"error": "Demo image not found."}, 404)
            else:
                self.send_data(asset.read_bytes(), content_type)
        else:
            self.send_json({"error": "Page not found."}, 404)

    def do_POST(self):
        if self.path not in ("/api/track", "/api/headwear", "/api/skeleton", "/api/export", "/api/motion-preview", "/api/motion-export", "/api/motion-align"):
            self.send_json({"error": "Unknown operation."}, 404)
            return
        try:
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                self.send_json({"error": "Open the editor from its local address."}, 403)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
                self.send_json({"error": "Request is empty or too large."}, 413)
                return
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Invalid request.")
            if self.path in ("/api/track", "/api/headwear", "/api/skeleton"):
                self.track_request(payload, headwear=self.path == "/api/headwear", skeleton=self.path == "/api/skeleton")
            elif self.path in ("/api/motion-preview", "/api/motion-export"):
                self.motion_request(payload, preview=self.path == "/api/motion-preview")
            elif self.path == "/api/motion-align":
                self.send_json(fit_motion_marks(payload["motion"], payload["frame"], payload["source_marks"], payload["target_marks"],
                                                 match_length=payload.get("match_length", False)))
            else:
                self.export_request(payload)
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            self.send_json({"error": str(error)}, 400)
        except (RuntimeError, ImportError) as error:
            self.send_json({"error": str(error)}, 503)

    def track_request(self, payload, headwear=False, skeleton=False):
        if payload.get("demo") in self.demos:
            images = []
            for path in self.demos[payload["demo"]]["paths"]:
                with Image.open(path) as image:
                    images.append(image.convert("RGBA"))
        else:
            frames = payload.get("frames")
            if not isinstance(frames, list) or not 2 <= len(frames) <= MAX_FRAMES:
                raise ValueError(f"Load between 2 and {MAX_FRAMES} frames to track.")
            images = [read_png(frame)[1] for frame in frames]
        if len({image.size for image in images}) != 1:
            raise ValueError("All base frames must share a canvas size.")
        if skeleton:
            if not self.skeleton:
                raise RuntimeError("Skeleton fitting is disabled in this session.")
            if not 2 <= len(images) <= MAX_FRAMES:
                raise ValueError(f"Load between 2 and {MAX_FRAMES} frames to fit.")
            demo = self.demos.get(payload.get("demo"))
            if payload.get("neutral"):
                reference = read_png(payload["neutral"])[1]
            elif demo and demo["manifest"]["hasNeutral"]:
                with Image.open(demo["neutral_path"]) as image:
                    reference = image.convert("RGBA")
            else:
                raise ValueError("Load a neutral bare body PNG first.")
            if reference.size != images[0].size:
                raise ValueError("The neutral body and animation must share a canvas size.")
            self.send_json({"poses": self.skeleton.track(reference, images)})
            return
        marks = tracking_queries(payload.get("marks"), len(images), images[0].size, MAX_FRAMES if headwear else 24)
        if headwear:
            learned = payload.get("learned", False)
            if type(learned) is not bool:
                raise ValueError("Invalid head locator selection.")
            self.send_json({"points": self.headwear.track(images, marks, learned),
                            "tracker": "learned-head" if learned else "head-silhouette"})
        else:
            self.send_json({"points": self.tracker.track(images, marks), "tracker": "CoTracker3"})

    def export_request(self, payload):
        frames = payload.get("frames")
        if not isinstance(frames, list) or not 1 <= len(frames) <= MAX_FRAMES:
            raise ValueError(f"Select between 1 and {MAX_FRAMES} equipment layers.")
        output = io.BytesIO()
        decoded = [read_png(frame) for frame in frames]
        with ZipFile(output, "w", ZIP_DEFLATED) as archive:
            for index, (content, _) in enumerate(decoded):
                archive.writestr(f"equipment/{index + 1:03d}.png", content)
            if payload.get("sheet") is not None:
                png, manifest = sheet_export([layer for _, layer in decoded], payload["sheet"])
                archive.writestr("equipment.png", png)
                archive.writestr("equipment.json", manifest)
        self.send_data(output.getvalue(), "application/zip", attachment="equipment-layers.zip")

    def motion_request(self, payload, *, preview):
        motion = payload["motion"]
        records = motion.get("frames") if isinstance(motion, dict) else None
        if not isinstance(records, list) or not 1 <= len(records) <= (1 if preview else MAX_FRAMES):
            raise ValueError("Invalid number of motion frames.")
        base = read_png(payload["base"], MAX_DIMENSION if preview else MAX_SHEET_SIDE)[1]
        reference = read_png(payload["reference"])[1]
        pose_images = payload.get("pose_references", {})
        if not isinstance(pose_images, dict) or any(not valid_pose_reference_name(name) for name in pose_images):
            raise ValueError("Invalid pose reference attachments.")
        images = {name: read_png(value)[1] for name, value in pose_images.items()}
        layer = render_equipment_atlas(base, reference, motion, images)
        png = io.BytesIO()
        layer.save(png, format="PNG")
        if preview:
            self.send_data(png.getvalue(), "image/png")
            return
        output = io.BytesIO()
        with ZipFile(output, "w", ZIP_DEFLATED) as archive:
            archive.writestr("equipment.png", png.getvalue())
            archive.writestr("layout.json", json.dumps(motion_layout(motion), indent=2) + "\n")
        self.send_data(output.getvalue(), "application/zip", attachment="equipment-motion.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--headwear-checkpoint", type=Path, default=HEAD_CHECKPOINT)
    parser.add_argument("--annotation-trial", choices=("shared-guides", "manual-guides"),
                        help="Serve unmarked trial clips without review targets.")
    args = parser.parse_args()
    demos = prepared_demos(annotation_trial=args.annotation_trial)
    handler = partial(EditorHandler, demos=demos, tracker=Tracker(args.device),
                      skeleton=None if args.annotation_trial else Skeleton(),
                      headwear=HeadwearEstimator(args.headwear_checkpoint))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Grip editor running at http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
