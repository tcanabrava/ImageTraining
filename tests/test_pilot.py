import json
import pytest

from PIL import Image

from equipment_fitter.appearance import analyze
from equipment_fitter.fixture import create_fixture
from equipment_fitter.pilot import run_pilot
from equipment_fitter.preview import preview_dataset
from equipment_fitter.training import train


@pytest.mark.parametrize("architecture", ["unet", "canonical_transfer"])
def test_offline_pilot_produces_reviewable_artifacts(tmp_path, architecture):
    manifest = create_fixture(tmp_path / "data")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"architecture": architecture, "steps": 1, "batch_size": 1, "width": 4, "threads": 1}))
    output = tmp_path / "run"
    run_pilot(manifest, config, output, "cpu")
    assert (output / "summary.json").is_file()
    if architecture == "canonical_transfer":
        assert not (output / "inputs/glove-2/reference-base.png").exists()
    assert (output / "predictions/glove-2/equipment.png").is_file()
    assert (output / "previews/glove-2.gif").is_file()
    assert (output / "ground-truth-previews/glove-2.png").is_file()
    prediction_manifest = json.loads((output / "prediction-dataset.json").read_text())
    for sample in prediction_manifest["samples"]:
        p = output / sample["equipment"]
        with Image.open(p) as image:
            blank = Image.new("RGBA", image.size)
        blank.save(p)
    # Empty predictions are inspectable failures, not a reason to abort the report.
    preview_dataset(output / "prediction-dataset.json", output / "empty-previews", allow_empty=True)
    assert (output / "empty-previews/glove-0.gif").is_file()


def test_development_entry_points_reject_reserved_tests(tmp_path):
    manifest = create_fixture(tmp_path / "data")
    document = json.loads(manifest.read_text())
    document["samples"][-1]["split"] = "test"
    manifest.write_text(json.dumps(document))
    config = tmp_path / "config.json"
    config.write_text("{}")
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="reserved test"):
        run_pilot(manifest, config, output, "cpu")
    with pytest.raises(ValueError, match="reserved test"):
        train(manifest, config, output, "cpu")
    with pytest.raises(ValueError, match="reserved test"):
        analyze(tmp_path / "missing-checkpoint.pt", manifest, output)
    assert not output.exists()
