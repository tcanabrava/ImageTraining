from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageChops, ImageDraw

root = Path("runs/mpfb-pose-pilot")
poses = ("neutral", "stride-left", "stride-right", "look-down")
views = ("front", "side", "three-quarter")
rigs = ("default", "game_engine")
readme = root / "README.md"
readme.write_text(
    "# MPFB pose pilot\n\n"
    "Blender 5.3.1 with MPFB v2.0.18. One neutral base mesh posed with the Default and Game Engine rigs. "
    "Four hand-authored poses and three orthographic views per rig, all at 256 × 256 RGBA.\n\n"
    "Open base.png and place equipment.png above it at the same origin. "
    "The equipment pass uses the body as a holdout for occlusion. "
    "composite.png is an alpha composite of the two files. "
    "The helmet is a procedural shell attached to the head bone.\n\n"
    "MPFB source and bundled asset license: https://github.com/makehumancommunity/mpfb2/tree/v2.0.18\n"
)
preview = Image.new("RGB", (192 * 4, 192 * 2 + 40), "#e8edf2")
draw = ImageDraw.Draw(preview)
with ZipFile(root / "layer-review.zip", "w", ZIP_DEFLATED) as archive:
    archive.write(readme, readme.name)
    archive.write("scripts/render_mpfb_pilot.py", "render.py")
    archive.write("data/cache/mpfb/mpfb2-2.0.18/LICENSE.ASSETS.md", "MPFB-LICENSE.ASSETS.md")
    for row, rig in enumerate(rigs):
        archive.write(root / rig / "poses.json", f"{rig}/poses.json")
        for view in views:
            pose_bytes = set()
            for column, pose in enumerate(poses):
                folder = root / rig / pose / view
                base_path = folder / "base.png"
                equipment_path = folder / "equipment.png"
                pose_bytes.add(base_path.read_bytes())
                with Image.open(base_path) as base, Image.open(equipment_path) as layer:
                    assert base.mode == layer.mode == "RGBA"
                    assert base.size == layer.size == (256, 256)
                    assert base.getchannel("A").getextrema() == layer.getchannel("A").getextrema() == (0, 255)
                    assert layer.getchannel("A").getbbox()[1] < 100
                    composite = Image.alpha_composite(base, layer)
                    composite_path = folder / "composite.png"
                    composite.save(composite_path)
                with Image.open(composite_path) as saved:
                    assert ImageChops.difference(composite, saved).getbbox(alpha_only=False) is None
                for path in (base_path, equipment_path, composite_path):
                    archive.write(path, path.relative_to(root))
                if view == "three-quarter":
                    thumb = composite.resize((176, 176), Image.Resampling.LANCZOS)
                    x, y = 192 * column, 212 * row
                    preview.paste(thumb, (x + 8, y), thumb)
                    draw.text((x + 12, y + 178), f"{rig} / {pose}", fill="#1b2735")
            assert len(pose_bytes) == len(poses)
preview.save(root / "preview.png")
with ZipFile(root / "layer-review.zip") as archive:
    assert archive.testzip() is None
