import json

import pytest
from PIL import Image

from equipment_fitter.data import frame, load_dataset, rgba, save_json
from equipment_fitter.fixture import create_fixture
from equipment_fitter.qwen_edit_data import export
from equipment_fitter.qwen_lora_smoke import prepare


def test_export_produces_separate_rgba_edit_inputs_and_targets(tmp_path):
    manifest = create_fixture(tmp_path / "source")
    document, dataset = load_dataset(manifest)
    sample = document["samples"][0]
    equipment = rgba(manifest.parent / sample["equipment"])
    size = document["frame_size"]
    reference = frame(equipment, sample, 0, size)
    equipment.paste(reference, tuple(sample["frames"][1]["xy"]))
    equipment.save(manifest.parent / sample["equipment"])

    output = tmp_path / "export"
    assert export(manifest, output) == {"train": 5, "val": 3}
    train = json.loads((output / "train.json").read_text())
    val = json.loads((output / "val.json").read_text())
    assert {row["design_id"] for row in train}.isdisjoint(row["design_id"] for row in val)
    row = train[0]
    assert row["sample_id"] == sample["id"]
    assert row["frame_index"] == 2
    target, body, centered = [rgba(output / name) for name in (row["image"], *row["edit_image"])]
    assert target.size == body.size == centered.size == (128, 128)
    target_at_source_size = target.resize(tuple(size), Image.Resampling.NEAREST)
    expected = Image.alpha_composite(Image.new("RGBA", tuple(size)), frame(equipment, sample, 2, size))
    assert target_at_source_size.tobytes() == expected.tobytes()
    left, top, right, bottom = centered.getchannel("A").getbbox()
    assert abs(left - (centered.width - right)) <= 4
    assert abs(top - (centered.height - bottom)) <= 4
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["dataset"]["fingerprint"] != dataset["fingerprint"]


def test_export_refuses_reserved_splits(tmp_path):
    manifest = create_fixture(tmp_path / "source")
    document, _ = load_dataset(manifest)
    document["samples"][-1]["split"] = "test"
    save_json(manifest, document)
    output = tmp_path / "export"
    with pytest.raises(ValueError, match="reserved test"):
        export(manifest, output)
    assert not output.exists()


def test_smoke_metadata_uses_one_training_pair(tmp_path):
    dataset = tmp_path / "pairs"
    train = [{"image": "train/target.png", "edit_image": ["train/body.png", "train/reference.png"]}]
    save_json(dataset / "train.json", train)
    save_json(dataset / "val.json", [{"image": "val/target.png"}])
    save_json(dataset / "provenance.json", {
        "dataset": {"target_frames": {"test": 0}}, "working_size": [256, 256]
    })
    metadata = prepare(dataset, tmp_path / "smoke")
    assert json.loads(metadata.read_text()) == train

    train[0]["edit_image"][0] = "val/body.png"
    save_json(dataset / "train.json", train)
    with pytest.raises(ValueError, match="training split"):
        prepare(dataset, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
