import json

import pytest
from PIL import Image

from equipment_fitter.data import rgba
from equipment_fitter.rigid_motion import export_rigid_motion, render_equipment_atlas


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


def test_motion_can_switch_between_front_and_behind_per_frame():
    base = Image.new("RGBA", (8, 4))
    for x in (1, 5):
        base.putpixel((x, 1), (12, 14, 16, 255))
    reference = Image.new("RGBA", (4, 4))
    reference.putpixel((1, 1), (240, 150, 100, 255))
    source = {"xy": [0, 0], "duration_ms": 100, "offset_px": [0, 0], "angle_degrees": 0}
    motion = {"schema_version": 1, "frame_size": [4, 4], "source_grip_px": [1, 1], "mirror_reference": False,
              "behind_body": True, "frames": [source, {**source, "xy": [4, 0], "behind_body": False}]}
    output = render_equipment_atlas(base, reference, motion)
    assert output.getpixel((1, 1))[3] == 0
    assert output.getpixel((5, 1)) == reference.getpixel((1, 1))


def test_pose_reference_preserves_grip_and_uses_its_authored_angle():
    base = Image.new("RGBA", (12, 6))
    reference = Image.new("RGBA", (6, 6))
    reference.putpixel((1, 2), (240, 150, 100, 255))
    alternate = Image.new("RGBA", (6, 6))
    alternate.putpixel((4, 3), (70, 180, 90, 255))
    alternate.putpixel((4, 2), (70, 180, 90, 255))
    first = {"xy": [0, 0], "duration_ms": 80, "offset_px": [2, 1], "angle_degrees": 0}
    selected = {**first, "xy": [6, 0], "angle_degrees": 80, "pose_reference": "raised"}
    motion = {"schema_version": 1, "frame_size": [6, 6], "source_grip_px": [1, 2],
              "mirror_reference": False, "behind_body": False, "frames": [first, selected],
              "pose_references": {"raised": {"grip_px": [4, 3], "angle_degrees": 80}}}

    result = render_equipment_atlas(base, reference, motion, {"raised": alternate})
    assert result.getpixel((3, 3)) == reference.getpixel((1, 2))
    assert result.getpixel((9, 3)) == alternate.getpixel((4, 3))
    assert result.getpixel((9, 2)) == alternate.getpixel((4, 2))
    assert result.crop((6, 0, 12, 6)).getbbox() == (3, 2, 4, 4)
    with pytest.raises(ValueError, match="needs the pose reference 'raised'"):
        render_equipment_atlas(base, reference, motion)
