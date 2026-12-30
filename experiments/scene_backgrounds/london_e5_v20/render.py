"""Inject restoration only into an otherwise identical V19Mix session."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from crop import BASE, COUNT, SIDE, SOURCE, START, baseline, digest
from restore import V21, WEIGHTS, masks
from scene_render.session import Session


class Treatment:
    def __init__(self, name, audit, device):
        self.weight = WEIGHTS[name]
        if self.weight == "combined" and audit.get("combined_settings") != V21:
            raise ValueError("Stale V21 settings")
        self.audit = audit
        self.face = torch.as_tensor(masks()[0], device=device)

    def __call__(self, index, source):
        path = Path("cache") / f"{index}.npz"
        if (
            not START <= index < START + COUNT
            or digest(path) != self.audit["cache"][index - START]
        ):
            raise ValueError("Stale restoration")
        with np.load(path, allow_pickle=False) as patch:
            x, y = patch["xy"]
            roi = source[:, y : y + SIDE, x : x + SIDE]
            if self.weight == "face":
                values = (
                    torch.as_tensor(patch["rgb"], device=source.device)
                    .permute(2, 0, 1)
                    .float()
                    / 255
                )
                roi.lerp_(values, self.face)
            else:
                adaptive = self.weight in ("adaptive", "combined")
                delta = torch.as_tensor(
                    patch[self.weight if adaptive else "delta"], device=source.device
                )
                roi.add_(delta, alpha=(1 if adaptive else self.weight) / 255).clamp_(
                    0, 1
                )
        return source


def main(name):
    expected = baseline()
    with Session(BASE, "V19Mix", SOURCE, "cuda", start=START) as session:
        for key in (
            "profile",
            "analysis",
            "plate_sha256",
            "depth_sha256",
            "detail",
            "start",
            "plate_start",
        ):
            if session.audit[key] != expected[key]:
                raise ValueError("Baseline changed: " + key)
        if name in WEIGHTS:
            audit = json.loads(Path("cache/audit.json").read_text())
            if (
                audit["source"] != expected["analysis"]["source"]
                or audit["source_matches"] != COUNT
            ):
                raise ValueError("Wrong source")
            session.finish.source_filter = Treatment(name, audit, "cuda")
            session.audit["restoration"] = {
                **{k: v for k, v in audit.items() if k != "cache"},
                "audit_sha256": digest("cache/audit.json"),
                "weight": WEIGHTS[name],
            }
            session.audit["scene"] = name
        session.render(Path(name + ".mp4"), START, START + COUNT)
        Path(name + ".scene.json").write_text(json.dumps(session.audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["V19Mix", *WEIGHTS])
    main(parser.parse_args().name)
