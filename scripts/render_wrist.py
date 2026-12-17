"""Generate clean matched wrist sweeps on training rigs and a separate layered evaluation set."""

import argparse
import json
import math
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_palm_anatomy import equipment, fresh, landmarks, pilot, setup, train

ROOT = Path("runs/blender-wrist")
CFG = json.loads(Path("configs/blender-wrist.json").read_text())
DENSE = json.loads(Path("configs/blender-palm-dense.json").read_text())
DENSE_ROOT = Path("runs/blender-palm-dense")
PROJECTION = json.loads(Path("configs/blender-palm-projection.json").read_text())
PROJECTION_ROOT = Path("runs/blender-palm-projection")


def export(index, studio=False, expanded=False, projection=False):
    cfg = DENSE if expanded else CFG
    studio = studio or expanded
    profile = f"train-{index:02}"
    target = (Path("runs/blender-palm-loss") if studio else ROOT) / "extra"
    if expanded:
        target = DENSE_ROOT / "extra"
    if projection:
        cfg, target, studio = PROJECTION, PROJECTION_ROOT / "extra", True
    size, scale = (576, 2.64) if studio else (train.SIZE, train.ORTHO_SCALE)
    allowed = json.loads(Path("configs/blender-attachment-shortlists.json").read_text())["train_designs"]
    body, rig, scene, camera = setup(train.PROFILE_VALUES[index], size, scale)
    items = train.training_items(rig, body, index)
    rows = []
    for j, az in enumerate(cfg.get("camera_azimuths", (-45, -15, 20))):
        view = f"view-{j}"
        if studio:
            equipment.flat_matte(scene, False)
        else:
            train.configure_style(scene, body, train.STYLES[(index + j) % 3])
        angle = math.radians(az)
        camera.location = (4.5 * math.sin(angle), -4.5 * math.cos(angle), 1.30 + 0.045 * (index % 4))
        pilot.aim(camera, (0, 0, 1.02))
        poses = [("neutral", -1, equipment.REFERENCES["neutral"])]
        for arm, _, values in train.geometry_poses(
            cfg["arm_count"], cfg.get("pose_seed", 28400) + 10 * index + j
        ):
            for phase, twist in enumerate((values[3],) if projection else cfg["train_twists"]):
                poses.append((arm, phase, (*values[:3], twist, *values[4:])))
        for arm, phase, values in poses:
            reference = phase < 0
            pose = arm if reference else f"{arm}-{phase}"
            equipment.pose_rig(rig, values)
            folder = Path(profile) / view / pose
            equipment.render(scene, target / folder / "base.png")
            joints = landmarks(rig, scene, camera)
            for name, (cat, parts) in items.items():
                if cat not in ("sword", "axe") or name.split("-", 2)[2] not in allowed:
                    continue
                rows.append(
                    dict(
                        body=profile,
                        view=view,
                        pose=pose,
                        clip=arm,
                        phase=phase,
                        reference=reference,
                        name=name,
                        category=cat,
                        folder=(folder / name).as_posix(),
                        landmarks=joints,
                        parts=[equipment.part_guide(scene, camera, parts[0])],
                    )
                )
    (target / profile / "frames.json").write_text(
        json.dumps(dict(size=size, ortho_scale=scale, config=cfg, frames=rows))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument(
        "--centers", action="store_true", help="Render the separate crop perturbation cohort."
    )
    parser.add_argument("--held-palm", action="store_true", help="Render the encoder holdout experiment.")
    parser.add_argument("--palm-loss", action="store_true", help="Render the loss and sampling cohort.")
    parser.add_argument(
        "--studio", action="store_true", help="Repeat the training sweeps in evaluation lighting and framing."
    )
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument(
        "--projection", action="store_true", help="Sample independent continuous wrist angles."
    )
    parser.add_argument("--projection-test", action="store_true")
    parser.add_argument("--consensus-profile", type=int, choices=range(4))
    parser.add_argument("--routing-profile", type=int, choices=range(4))
    parser.add_argument("--residual-profile", type=int, choices=range(4))
    parser.add_argument("--context-profile", type=int, choices=range(4))
    parser.add_argument("--pause-profile", type=int, choices=range(3))
    parser.add_argument("--bidirectional-profile", type=int, choices=range(4))
    parser.add_argument("--pace-profile", type=int, choices=range(4))
    parser.add_argument("--bounded-profile", type=int, choices=range(4))
    parser.add_argument("--restart-profile", type=int, choices=range(4))
    parser.add_argument("--cap-profile", type=int, choices=range(4))
    parser.add_argument("--bend-profile", type=int, choices=range(4))
    parser.add_argument("--counterturn-profile", type=int, choices=range(4))
    parser.add_argument("--wristpair-profile", type=int, choices=range(4))
    parser.add_argument("--gripgate-profile", type=int, choices=range(4))
    parser.add_argument("--shoulder-profile", type=int, choices=range(4))
    parser.add_argument("--elbow-profile", type=int, choices=range(4))
    parser.add_argument("--radial-profile", type=int, choices=range(4))
    parser.add_argument("--lookahead-profile", type=int, choices=range(4))
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("profiles", type=int, nargs="*")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    for profile in args.profiles:
        export(profile, args.studio, args.expanded, args.projection)
    if args.projection_test:
        fresh(PROJECTION, PROJECTION_ROOT)
    if args.context_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-context.json").read_text()),
            Path("runs/blender-palm-context"),
            profile_index=args.context_profile,
        )
    if args.pause_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-pause.json").read_text()),
            Path("runs/blender-palm-pause"),
            profile_index=args.pause_profile,
        )
    if args.bidirectional_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-bidirectional.json").read_text()),
            Path("runs/blender-palm-bidirectional"),
            profile_index=args.bidirectional_profile,
        )
    if args.pace_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-pace.json").read_text()),
            Path("runs/blender-palm-pace"),
            profile_index=args.pace_profile,
        )
    if args.bounded_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-bounded.json").read_text()),
            Path("runs/blender-palm-bounded"),
            profile_index=args.bounded_profile,
        )
    if args.restart_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-restart.json").read_text()),
            Path("runs/blender-palm-restart"),
            profile_index=args.restart_profile,
        )
    if args.cap_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-cap.json").read_text()),
            Path("runs/blender-palm-cap"),
            profile_index=args.cap_profile,
        )
    if args.bend_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-bend.json").read_text()),
            Path("runs/blender-palm-bend"),
            profile_index=args.bend_profile,
        )
    if args.counterturn_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-counterturn.json").read_text()),
            Path("runs/blender-palm-counterturn"),
            profile_index=args.counterturn_profile,
        )
    if args.shoulder_profile is not None:
        fresh(
            json.loads(Path("configs/blender-shoulder.json").read_text()),
            Path("runs/blender-shoulder"),
            profile_index=args.shoulder_profile,
        )
    if args.elbow_profile is not None:
        fresh(
            json.loads(Path("configs/blender-elbow.json").read_text()),
            Path("runs/blender-elbow"),
            profile_index=args.elbow_profile,
        )
    if args.radial_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-radial.json").read_text()),
            Path("runs/blender-palm-radial"),
            profile_index=args.radial_profile,
        )
    if args.gripgate_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-gripgate.json").read_text()),
            Path("runs/blender-palm-gripgate"),
            profile_index=args.gripgate_profile,
        )
    if args.lookahead_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-lookahead.json").read_text()),
            Path("runs/blender-palm-lookahead"),
            profile_index=args.lookahead_profile,
        )
    if args.wristpair_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-wristpair.json").read_text()),
            Path("runs/blender-palm-wristpair"),
            profile_index=args.wristpair_profile,
        )
    if args.residual_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-residual.json").read_text()),
            Path("runs/blender-palm-residual"),
            profile_index=args.residual_profile,
        )
    if args.routing_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-routing.json").read_text()),
            Path("runs/blender-palm-routing"),
            profile_index=args.routing_profile,
        )
    if args.consensus_profile is not None:
        fresh(
            json.loads(Path("configs/blender-palm-consensus.json").read_text()),
            Path("runs/blender-palm-consensus"),
            profile_index=args.consensus_profile,
        )
    if args.arm:
        fresh(json.loads(Path("configs/blender-palm-arm.json").read_text()), Path("runs/blender-palm-arm"))
    if args.temporal:
        fresh(
            json.loads(Path("configs/blender-palm-temporal.json").read_text()),
            Path("runs/blender-palm-temporal"),
        )
    if args.confirm:
        fresh(DENSE, DENSE_ROOT)
    if args.fresh:
        fresh(CFG, ROOT)
    if args.centers:
        fresh(json.loads(Path("configs/blender-centers.json").read_text()), Path("runs/blender-centers"))
    if args.held_palm:
        fresh(json.loads(Path("configs/blender-held-palm.json").read_text()), Path("runs/blender-held-palm"))
    if args.palm_loss:
        fresh(json.loads(Path("configs/blender-palm-loss.json").read_text()), Path("runs/blender-palm-loss"))
