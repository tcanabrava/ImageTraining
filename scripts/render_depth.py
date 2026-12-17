"""Re-render existing shoulder clips with the remaining six melee designs."""

from pathlib import Path
import json
import sys
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_palm_anatomy import fresh

if __name__ == "__main__":
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    extension = json.loads(Path("configs/blender-depth.json").read_text())
    config = json.loads(Path(extension.pop("base")).read_text()) | extension
    fresh(config, Path("runs/blender-depth"), profile_index=int(sys.argv[-1]))
