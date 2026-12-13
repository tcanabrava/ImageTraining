import json

import pytest
from PIL import Image

from equipment_fitter.data import rgba
from equipment_fitter.rigid_motion import export_rigid_motion


def test_motion_export_preserves_original_base_and_frame_layout(tmp_path):
    base = Image.new("RGBA", (7, 3))
    base.putpixel((1, 1), (10, 20, 30, 255))
    reference = Image.new("RGBA", (3, 3))
    reference.putpixel((0, 1), (250, 40, 20, 255))
    base_path, ref_path, motion_path = [tmp_path / name for name in ("base.png", "equipment.png", "motion.json")]
    base.save(base_path)
    reference.save(ref_path)
    original = base_path.read_bytes()
    motion = {"schema_version": 1, "frame_size": [3, 3], "source_grip_px": [1, 1],
              "mirror_reference": True, "behind_body": True, "frames": [
                  {"xy": [0, 0], "duration_ms": 80, "offset_px": [-1, 0], "angle_degrees": 0},
                  {"xy": [4, 0], "duration_ms": 120, "offset_px": [0, 0], "angle_degrees": 0},
              ]}
    motion_path.write_text(json.dumps(motion))
    output = tmp_path / "fit"
    export_rigid_motion(base_path, ref_path, motion_path, output)

    sheet = rgba(output / "equipment.png")
    assert sheet.size == base.size
    assert sheet.getpixel((1, 1))[3] == 0
    assert sheet.getpixel((6, 1)) == reference.getpixel((0, 1))
    assert sheet.getchannel("A").getbbox() == (6, 1, 7, 2)
    assert base_path.read_bytes() == original
    layout = json.loads((output / "layout.json").read_text())
    assert layout["frames"] == [{"xy": [0, 0], "duration_ms": 80}, {"xy": [4, 0], "duration_ms": 120}]
    with pytest.raises(ValueError, match="overwrite an input"):
        export_rigid_motion(base_path, ref_path, motion_path, tmp_path)
