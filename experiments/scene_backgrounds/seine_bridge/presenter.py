"""Use original moving source, tracked restoration, and one shared camera."""

import json
import sys
from pathlib import Path

import torch
from integration import move
from lounge import Lounge
from treatment import COUNT, SOURCE, START, Session, blur, digest, direct


class Riverside(Lounge):
    warm = False

    def focus_background(self, bg):
        # Broad blur circles in the distance and more definition at the stone.
        near = blur(blur(bg, 5), 5)
        middle = blur(blur(near, 7), 7)
        far = blur(blur(middle, 9), 7)
        return torch.lerp(
            torch.lerp(near, middle, (2 * self.depth).clamp(0, 1)),
            far,
            (2 * self.depth - 1).clamp(0, 1),
        )

    def expose_frame(self, composite, index):
        return move(composite, (index - START) / 25)

    def finish_noise(self, noise, layer_alpha, x, y):
        # Use one common sensor field. Restore the small presenter attenuation
        # applied before this hook by the base camera.
        gain = torch.ones_like(noise[:1])
        h, w = layer_alpha.shape[-2:]
        gain[:, y : y + h, x : x + w] -= 0.32 * self.p.shot_calibration * layer_alpha
        return noise / gain


class EveningRiverside(Riverside):
    silver = False

    def focus_background(self, bg):
        if self.silver:
            from seine_d import lamp_energy
        else:
            from seine_c import lamp_energy

        if not hasattr(self, "emission"):
            self.emission = torch.as_tensor(lamp_energy(), device=bg.device).permute(
                2, 0, 1
            )
        bg[:, 160:320] += self.emission
        return super().focus_background(bg)


class SilverRiverside(EveningRiverside):
    silver = True


def render(preview, full=False, enhanced=False, silver=False, rail=False, study=None):
    rail = rail or study is not None
    silver = silver or rail
    enhanced = enhanced or silver
    control = json.loads(Path("../london-e5-v25/V25.scene.json").read_text())
    assert control["profile"]["scale"] == 0.85 and COUNT == 375
    assert digest("cache/audit.json") == control["restoration"]["audit_sha256"]
    lounge = json.loads(Path("../london-lounge-01/LoungeM.scene.json").read_text())
    for k in ("aligned", "badge"):
        assert digest(k + ".npy") == lounge[k + "_sha256"]
    profile = dict(
        control["profile"],
        x=174,
        exposure=-0.115,
        key=0.23,
        overhead=0.115,
        bounce=0.22,
        daylight_balance=0.55,
        material_light=0.27,
        sky_light=0.28,
        plate_detail=0,
        face_light=0.78,
        grain=1.48,
    )
    name = "SeineProof" if preview else "SeineA"
    if enhanced:
        name = ("SeineD" if silver else "SeineC") + ("Proof" if preview else "")
        if rail:
            name = "SeineDRailProof" if preview else "SeineDRail"
        profile.update(scale=1.0, x=0, y=0)
        baseline = json.loads(Path("SeineB.scene.json").read_text())
        assert profile == baseline["profile"]
    elif full:
        profile.update(scale=1.0, x=0, y=0)
        shared = Path(name)
        name = "SeineB"
        Path(name).mkdir(exist_ok=True)
        for file in ("plate.mp4", "defocus.npy"):
            target = Path(name) / file
            if not target.exists():
                target.symlink_to(Path("..") / shared / file)
            if not target.samefile(shared / file):
                raise ValueError("B must use A's exact plate and lens map")
    finish = SilverRiverside if silver else EveningRiverside if enhanced else Riverside
    if study:
        from seine_finish import FlareFinish, ReviewFinish, SkinFinish

        mode = {"E": ReviewFinish, "EFlare": FlareFinish, "F": SkinFinish}[study]
        finish = type("SeineTrial", (mode, SilverRiverside), {})
        shared = Path("SeineDRail")
        name = "Seine" + study + ("Proof" if preview else "")
        Path(name).mkdir(exist_ok=True)
        for asset in ("plate.mp4", "defocus.npy"):
            dst = Path(name) / asset
            if not dst.exists():
                dst.symlink_to(Path("..") / shared / asset)
            if not dst.samefile(shared / asset):
                raise ValueError("Presenter trials require the repaired rail assets")
    (Path(name) / "scene.json").write_text(json.dumps(profile, indent=2))
    job = Session(
        Path("."),
        name,
        SOURCE,
        "cuda",
        start=START,
        finish_class=finish,
    )
    job.finish.configure_room()
    # The V25 badge centers are in delivery coordinates, unlike face tracking.
    job.finish.card = job.finish.card.astype("f")
    for i, axis in enumerate(("x", "y")):
        original = control["profile"]
        job.finish.card[:, i] = (job.finish.card[:, i] - original[axis]) * profile[
            "scale"
        ] / original["scale"] + profile[axis]
    with job:
        job.render(
            Path(name + ".mp4"),
            START,
            START + (6 if preview else COUNT),
            output_writer=direct,
        )
    for key in (
        ("analysis", "detail", "start")
        if preview
        else ("analysis", "detail", "start", "windows")
    ):
        assert job.audit[key] == control[key], key
    job.audit.update(
        restoration=control["restoration"],
        source_assets={
            p: digest(p)
            for p in (
                "quay.png",
                "cruise.png",
                "aligned.npy",
                "badge.npy",
                "river.py",
                "presenter.py",
            )
        },
        motion=[
            "two-way deck traffic",
            "cruise departure and wake",
            "moored launch",
            "river and reflections",
            "shared camera",
        ],
    )
    if enhanced:
        job.audit["source_assets"]["seine_c.py"] = digest("seine_c.py")
        job.audit["baseline"] = "SeineB"
    if silver:
        job.audit["source_assets"]["seine_d.py"] = digest("seine_d.py")
        job.audit["baseline"] = "SeineC"
    if rail:
        job.audit["source_assets"]["seine_rail.py"] = digest("seine_rail.py")
        job.audit["baseline"] = "SeineD"
    if study:
        job.audit["source_assets"]["seine_finish.py"] = digest("seine_finish.py")
        job.audit["baseline"] = "SeineDRail"
        job.audit["presenter_test"] = {
            "exposure_delta_ev": -1 / 3,
            "shadow": "EFlare" if study == "F" else study,
            "shared_camera": True,
            "sleeve_width_before_after": torch.stack(job.finish.widths)
            .mean(0)
            .tolist(),
        }
    if study == "F":
        job.audit["baseline"] = "SeineEFlare"
        job.audit["source_assets"].update(
            {p: digest(p) for p in ("seine_skin.py", "skin.npy")}
        )
    Path(name + ".scene.json").write_text(json.dumps(job.audit, indent=2))


if __name__ == "__main__":
    render(
        "--preview" in sys.argv,
        "--full" in sys.argv,
        "--evening" in sys.argv,
        "--silver" in sys.argv,
        "--rail" in sys.argv,
        "F"
        if "--skin" in sys.argv
        else "EFlare"
        if "--flare" in sys.argv
        else "E"
        if "--tint" in sys.argv
        else None,
    )
