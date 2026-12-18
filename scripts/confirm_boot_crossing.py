"""Stress-test projected ankle crossings in matched left and right steps."""

import argparse
import json
from pathlib import Path
import tempfile
import subprocess

from confirm_boot_fit import render

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", action="store_true", help="Test shallower and steeper views")
    args = parser.parse_args()
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("Need RAM-backed /tmp")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        path = Path("configs/blender-boot-views.json" if args.views else "configs/blender-boot-crossing.json")
        render(Path(work), json.loads(path.read_text()))
        print("Rendered", flush=True)
        from score_boot_crossing import test_crossing

        test_crossing(Path(work), path)
