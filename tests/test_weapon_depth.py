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


@pytest.mark.parametrize("factor", [0.6, 1.0, 1.5])
def test_hidden_depth_from_two_planes(depth, factor):
    from scipy.spatial.transform import Rotation
    import fit_proportions as fit

    axes = Rotation.from_euler("x", 35, degrees=True).as_matrix()
    # Orthographic projection has no evidence of this depth change in the alpha.
    local = depth.loft([(-8, 0, 4, 2), (24, 0, 4, 2)])
    faces = depth.triangles([local])
    camera = local @ axes
    changed = camera * [1, 1, factor]
    np.testing.assert_array_equal(changed[:, :2], camera[:, :2])
    normal, estimated = fit.frame(changed, faces, axes)
    assert estimated == pytest.approx(factor)
    restored = fit.orient(changed, axes, normal, estimated)
    np.testing.assert_allclose(restored, local, atol=1e-8)


def test_no_depth_inference_without_transverse_evidence(depth):
    import fit_proportions as fit

    assert fit.camera_scale(None, np.array([0, 0, 1])) == 1
    assert fit.camera_scale(np.array([0, 1, 0]), np.array([0, 0, 1])) == 1
    assert fit.camera_scale(np.array([0, 0.9, 0.1]), np.array([0, -0.9, 0.1])) == 1


def test_dimension_fit_preserves_open_mesh_fallback(depth):
    import fit_proportions as fit

    initial = np.zeros((3, 3))
    aligned = initial + 1
    for v in fit.correct(initial, aligned, np.array([[0, 1, 2]]), {}, None).values():
        np.testing.assert_array_equal(v, aligned)


def test_correct_thickness_and_keep_grip(depth, monkeypatch, libraries):
    from scipy.spatial.transform import Rotation
    import fit_proportions as fit
    import skeleton_fit

    monkeypatch.setattr(skeleton_fit, "ROOT", libraries)
    axes = Rotation.from_euler("xyz", [26, -32, 7], degrees=True).as_matrix()
    neutral = np.vstack([np.zeros(3), axes])
    origin = [48, 64]
    rgb = np.zeros((128, 128, 3), np.uint8)
    parts = [depth.loft([(-15, 0, 4, 3), (50, 0, 4, 3)]), depth.loft([(10, 0, 15, 4), (16, 0, 15, 4)])]
    truth = np.vstack(parts)
    faces = depth.triangles(parts)

    def mask(vertices, pose):
        return np.asarray(
            depth.render(dict(vertices=vertices, faces=faces), rgb, origin, neutral, origin, pose).getchannel(
                "A"
            )
        )

    bad = truth * [1, 1, 1.7]
    result = fit.correct(bad, bad, faces, dict(axes=axes, grip=origin), mask(truth, neutral))["metric"]
    target = mask(truth, TURN) >= 128
    estimate = mask(result, TURN) >= 128
    assert (target & estimate).sum() / (target | estimate).sum() > 0.93


def test_neutral_guard_rejects_bad_projection_but_cannot_detect_hidden_depth(depth):
    from triposr_pilot import guard

    box = depth.loft([(-4, 0, 3, 1), (10, 0, 3, 1)])
    faces = depth.triangles([box])
    rgb = np.zeros((32, 32, 3), np.uint8)
    ref = dict(axes=np.eye(3), grip=GRIP)
    image = depth.render(dict(vertices=box, faces=faces), rgb, GRIP, NEUTRAL, GRIP, NEUTRAL)
    alpha = np.array(image.getchannel("A"))
    assert guard(box, box + [0, 3, 0], faces, ref, alpha) is box
    deeper = box * [1, 1, 1.8]
    assert guard(box, deeper, faces, ref, alpha) is deeper
