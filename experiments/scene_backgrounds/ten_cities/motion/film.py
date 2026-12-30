"""Source-first Seine F presenter on a registered, pre-focused moving city plate."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from presenter import Riverside
from seine_finish import SkinFinish
from treatment import COUNT, SOURCE, START, Session, digest, direct

from cities import NAMES, VIEWS


class CityFinish(SkinFinish, Riverside):
    def focus_background(self, bg):
        # The generated plate already went through the still study lens.
        return bg

    def light(self, rgb, alpha, bg, *args):
        # Align the local flare and edge interaction with the destination,
        # preserving the source coordinates of face, hands and matte.
        dx = self.p.x
        if dx > 0:
            bg = F.pad(bg[:, :, dx:], (0, dx, 0, 0), mode="replicate")
        if dx < 0:
            bg = F.pad(bg[:, :, :dx], (-dx, 0, 0, 0), mode="replicate")
        # The inherited London reflection sampler also applies the offset.
        # In registered source coordinates the placement is already zero.
        final = self.p
        self.p = replace(final, x=0)
        try:
            return super().light(rgb, alpha, bg, *args)
        finally:
            self.p = final


def render(name, *, finish_class=CityFinish, extra_assets=(), treatment=None):
    ref = json.loads(Path("../seine-bridge-01/SeineF.scene.json").read_text())
    ctrl = json.loads(Path("../london-e5-v25/V25.scene.json").read_text())
    assert ref["start"] == START == 437 and COUNT == 375
    assert ref["profile"]["scale"] == 1
    assert digest("cache/audit.json") == ref["restoration"]["audit_sha256"]
    for f in ("aligned.npy", "badge.npy", "skin.npy"):
        assert digest(f) == ref["source_assets"][f]
    i, layer, asset = NAMES[name]
    profile = dict(ref["profile"], x=VIEWS[i - 1][1] - 910)
    (Path(name) / "scene.json").write_text(json.dumps(profile, indent=2))
    job = Session(
        Path("."), name, SOURCE, "cuda", start=START, finish_class=finish_class
    )
    job.finish.configure_room()
    job.finish.card = job.finish.card.astype("f")
    for j, axis in enumerate(["x", "y"]):
        old = ctrl["profile"]
        job.finish.card[:, j] = (job.finish.card[:, j] - old[axis]) / old["scale"]
    with job:
        job.render(Path(name + ".mp4"), START, START + COUNT, output_writer=direct)
    for k in ("analysis", "detail", "start", "windows"):
        assert ref[k] == job.audit[k], k
    fifth = Path("fifth.py").exists()
    fountain = fifth and name == "Trafalgar"
    if fountain:
        layer = "bowl"
    job.audit.update(
        restoration=ref["restoration"],
        benchmark="SeineF",
        wan="Wan2.2-I2V-A14B",
        source_assets={
            f: digest(f)
            for f in [
                *extra_assets,
                "film.py",
                "cities.py",
                *(["revision.py"] if Path("revision.py").exists() else []),
                *(["third.py"] if Path("third.py").exists() else []),
                *(
                    ["TrafalgarStone.png"]
                    if name == "Trafalgar" and Path("third.py").exists()
                    else []
                ),
                *(["fourth.py"] if Path("fourth.py").exists() else []),
                *(["fifth.py"] if fifth else []),
                *(["fountain.py", "bowl.png"] if fountain else []),
                *(["trafalgar_v6.py"] if Path("trafalgar_v6.py").exists() else []),
                *(["danube.py"] if Path("danube.py").exists() else []),
                *(["sixth.py", "trial.txt"] if Path("sixth.py").exists() else []),
                "study.py",
                "runner.py",
                "skin.npy",
                "aligned.npy",
                "badge.npy",
                asset + ".png",
            ]
            + [
                layer + str(i) + suffix
                for i in range(4 if fountain else 2)
                for suffix in [".json", "-a.mp4"]
            ]
        },
        edge_width=torch.stack(job.finish.widths).mean(0).tolist(),
    )
    if treatment is not None:
        job.audit["treatment"] = treatment
    Path(name + ".scene.json").write_text(json.dumps(job.audit, indent=2))


if __name__ == "__main__":
    render(sys.argv[1])
