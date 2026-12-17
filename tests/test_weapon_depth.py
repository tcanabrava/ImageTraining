from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest

NEUTRAL = np.vstack((np.zeros(3), np.eye(3)))
TURN = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0]])
GRIP = [10, 10]


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("Needs g++ for native silhouette and raster tests")
    root = tmp_path_factory.mktemp("depth")
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for src, out in [("weapon_raster", "raster"), ("skeleton_edges", "edges")]:
        subprocess.run(
            [compiler, "-std=c++17", "-shared", "-fPIC", scripts / f"{src}.cpp", "-o", root / f"{out}.so"],
            check=True,
        )
    return root


@pytest.fixture
def depth(monkeypatch, libraries):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import weapon_depth

    monkeypatch.setattr(weapon_depth, "ROOT", libraries)
    monkeypatch.setattr(weapon_depth, "SKELETON", libraries)
    weapon_depth.rasterizer.cache_clear()
    yield weapon_depth
    weapon_depth.rasterizer.cache_clear()


def test_edge_on_thickness_and_clipping(depth):
    box = depth.loft([(0, 0, 3, 1), (10, 0, 3, 1)])
    faces = depth.triangles([box])
    assert len(depth.edges(faces)) == 18
    mesh = dict(vertices=box, faces=faces)
    rgb = np.full((32, 32, 3), 34, np.uint8)

    def area(guide, grip=GRIP, flat=False):
        layer = depth.render(mesh, rgb, GRIP, NEUTRAL, grip, guide, flat=flat)
        return np.array(layer.getchannel("A")).sum() / 255

    assert area(NEUTRAL) == 60
    assert area(TURN) == 20
    assert area(TURN, flat=True) == 0
    assert area(NEUTRAL, [-5, 10]) == 30
    assert area(NEUTRAL, [-100, 10]) == 0


def test_nearer_triangle_wins_independent_of_order(depth):
    # Both triangles cover the same target pixels. Their neutral samples differ in Y.
    rgb = np.zeros((32, 32, 3), np.uint8)
    rgb[:10, :, 0] = 255
    rgb[10:, :, 2] = 255
    vertices = [[x, y, z] for y in (-2, 2) for x, z in [(0, 0), (6, 0), (0, -6)]]
    faces = [[0, 1, 2], [3, 4, 5]]
    for order in [faces, faces[::-1]]:
        layer = depth.render(dict(vertices=vertices, faces=order), rgb, GRIP, NEUTRAL, GRIP, TURN)
        assert layer.getpixel((11, 11)) == (255, 0, 0, 255)


@pytest.mark.parametrize("kind", ["sword", "axe"])
def test_neutral_fit_from_alpha(depth, kind):
    neutral = NEUTRAL * 150
    origin = [32, 64]
    rgb = np.full((128, 128, 3), 123, np.uint8)
    parts, prior, *_ = depth.model(kind, 60, 4.5, 1)
    pieces = parts(prior)
    source = dict(vertices=np.vstack(pieces), faces=depth.triangles(pieces))
    art = depth.render(source, rgb, origin, neutral, origin, neutral)
    mesh = depth.reconstruct(art, origin, [60, 0], neutral, kind)
    actual = depth.render(mesh, depth.texture(art), origin, neutral, origin, neutral)
    a, b = [np.array(x.getchannel("A")) >= 128 for x in (art, actual)]
    assert np.sum(a & b) / np.sum(a | b) > 0.9


def test_invalid_inputs(depth):
    with pytest.raises(ValueError, match="nonzero"):
        depth.basis(np.zeros((4, 3)))
    with pytest.raises(ValueError, match="opaque"):
        depth.texture(Image.new("RGBA", (32, 32)))
    with pytest.raises(ValueError, match="mesh"):
        depth.render(dict(vertices=[[1, 1, 1]], faces=[[0, 1, 2]]), None, GRIP, NEUTRAL, GRIP, TURN)
