"""Fresh body and pose confirmation using cached MakeClothes assets and a tmpfs profile."""

from pathlib import Path
import argparse
import tempfile
import json
import subprocess
import shutil
import os

CONFIG = Path("configs/blender-boot-fit.json")
MIRROR = Path("configs/blender-boot-mirror.json")
ROOT = Path("runs/mpfb-clothes-expanded")


def render(temp, config):
    profile = temp / "profile"
    extensions = profile / "extensions/user_default"
    extensions.mkdir(parents=True)
    (extensions / "mpfb").symlink_to(
        Path("data/cache/mpfb/mpfb2-2.0.18/src/mpfb").resolve(), target_is_directory=True
    )
    assets = temp / "makeclothes"
    assets.mkdir()
    for path in (ROOT / "makeclothes").glob("boots-*"):
        shutil.copyfile(path, assets / path.name)
    joint_names = ["upperleg01", "lowerleg01", "foot"]
    keys = [f"{name}.{s}" for name in joint_names for s in ("L", "R")]
    poses = {
        name: {k: [v, 0, 0] for k, v in zip(keys, angles, strict=True)}
        for name, angles in config["angles"].items()
    }
    training = json.loads((ROOT / "poses.json").read_text())
    styles = {s: v for s, v in training["styles"].items() if v["category"] == "boots"}
    meta = dict(
        styles=styles,
        views=config["views"],
        bodies=config["bodies"],
        poses=dict(reference=dict(neutral={}), holdout=poses),
    )
    (temp / "poses.json").write_text(json.dumps(meta))
    code = """import bpy,sys,json
from pathlib import Path
sys.path.insert(0,str(Path('scripts').resolve()))
import render_mpfb_clothes_expanded as render
bpy.ops.preferences.addon_enable(module='bl_ext.user_default.mpfb')
from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService
render.ROOT=Path(sys.argv[-1])
data=json.loads((render.ROOT/'poses.json').read_text())
render.BODIES=data['bodies']
render.pilot.CAMERAS=data['views']
for name in data['bodies']:
    render.render_body(HumanService,TargetService,name,data['styles'],data['poses'])
"""
    result = subprocess.run(
        [
            "blender",
            "-b",
            "-noaudio",
            "-t",
            "6",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python-expr",
            code,
            "--",
            str(temp),
        ],
        env=dict(os.environ, BLENDER_USER_RESOURCES=str(profile), ALSOFT_DRIVERS="null", TMPDIR=str(temp)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stdout[-2000:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("Need RAM-backed /tmp")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        path = MIRROR if args.mirror else CONFIG
        render(Path(work), json.loads(path.read_text()))
        print("Rendered", flush=True)
        from score_boot_fit import run

        run(Path(work), fresh=True, mirror=args.mirror)
