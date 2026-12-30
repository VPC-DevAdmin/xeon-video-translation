"""Prepare a source once or render a control / translated scene without a backend job."""

import argparse
import json
from pathlib import Path

from .prepare import prepare
from .session import Session


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cmds = cli.add_subparsers(dest="action", required=True)
    masks = cmds.add_parser("matte")
    masks.add_argument("--ben3", type=Path, required=True)
    masks.add_argument("--device", default="cpu")
    masks.add_argument("--out", type=Path, required=True)
    normals = cmds.add_parser("geometry")
    normals.add_argument("--alpha", type=Path, required=True)
    normals.add_argument("--david", type=Path, required=True)
    normals.add_argument("--provider", default="CPUExecutionProvider")
    normals.add_argument("--out", type=Path, required=True)
    prep = cmds.add_parser("prepare")
    prep.add_argument("--alpha", type=Path, required=True)
    prep.add_argument("--normals", type=Path)
    cmds.add_parser("detail")
    cmds.add_parser("reconstruct")
    render = cmds.add_parser("render")
    render.add_argument("--scene", required=True)
    render.add_argument("--start", type=int, default=0)
    render.add_argument("--plate-start", type=int, default=0)
    render.add_argument("--frames", type=int, required=True)
    render.add_argument("--edit", type=Path, action="append", default=[])
    render.add_argument("--device", default="cpu")
    render.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    if a.action == "matte":
        from .analysis import matte

        matte(a.source, a.ben3, a.out, a.device)
    elif a.action == "geometry":
        from .analysis import geometry

        geometry(a.source, a.alpha, a.david, a.out, a.provider)
    elif a.action in ("detail", "reconstruct"):
        import cv2

        from .temporal import prepare_detail

        cv2.setNumThreads(1)

        print(
            prepare_detail(a.root, a.source, reconstruction=a.action == "reconstruct")
        )
    elif a.action == "prepare":
        print(prepare(a.root, a.source, a.alpha, a.normals))
    else:
        with Session(
            a.root,
            a.scene,
            a.source,
            a.device,
            start=a.start,
            plate_start=a.plate_start,
        ) as session:
            session.render(a.out, a.start, a.start + a.frames, edits=a.edit)
            a.out.with_suffix(".scene.json").write_text(
                json.dumps(session.audit, indent=2)
            )


if __name__ == "__main__":
    main()
