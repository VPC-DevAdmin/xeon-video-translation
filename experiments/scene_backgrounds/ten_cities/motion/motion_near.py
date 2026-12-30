"""Pest-side Line 2 passage with isolated moving window light."""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from scene_render.finish import linear
from scene_render.media import reader
from seine_finish import gaussian, smooth
from treatment import COUNT, START, digest

from budapest_v11 import AlignmentFinish
from danube_v14 import GrainMatch
from film import render
from korzo_v11 import geometry
from pest_tram import ENTRY, EYE, FAR_OFFSET, GAUGE, SPEED, WIRE, D, Tram, front


def main(key):
    root = Path("../cities-motion-11C")
    base = json.loads((root / "Budapest.scene.json").read_text())
    baseline = root / "Budapest/plate.mp4"
    evening_trial = key in {"NearTram-B-wan04A", "NearTram-B-wan04B"}
    architecture = key in {"NearTram-B-wan04C", "NearTram-B-wan04D"}
    study = (
        key.removeprefix("NearTram-B-wan05")
        if key.startswith("NearTram-B-wan05")
        else ""
    )
    architecture06 = key.startswith("NearTram-B-wan06")
    river13 = key.startswith("NearTram-B-wan13")
    water12 = key.startswith("NearTram-B-wan12") or river13
    dusk11 = key.startswith("NearTram-B-wan11") or water12
    single10 = key.startswith("NearTram-B-wan10") or dusk11
    if single10:
        from wan10_city import ASSETS, SIGMA, TRIALS10, SingleCamera

        version10 = "C" if dusk11 else key.removeprefix("NearTram-B-wan10")
        assert version10 in TRIALS10
        parent_optics = "NearTram-B-wan08Mix2"
        approved = Path("../cities-motion-" + parent_optics)
        manifest = json.loads((approved / "Budapest.scene.json").read_text())
        assert manifest["treatment"]["name"] == parent_optics
        assert manifest["profile"] == base["profile"]
        locked = approved / "Budapest/plate.mp4"
        assert (
            digest(locked)
            == manifest["plate_sha256"]
            == "cf3a7c17f3b64414fdf1da4951f379b75822b66e08e78e5e3f47996639b2dc9b"
        )
        for f in (
            "C03b.png",
            "wan05_tram.py",
            "line2_plate.py",
            "passC-a.mp4",
            "exitD-a.mp4",
            "line2.json",
            "line2_mechanics.py",
        ):
            assert digest(f) == manifest["source_assets"][f], f
        if dusk11:
            from wan11_city import TRIALS11, Dusk

            version11 = "Mix" if water12 else key.removeprefix("NearTram-B-wan11")
            assert version11 in TRIALS11
            parent_optics = "NearTram-B-wan10C"
            previous = Path("../cities-motion-" + parent_optics)
            manifest = json.loads((previous / "Budapest.scene.json").read_text())
            assert manifest["treatment"]["name"] == parent_optics
            assert digest(locked) == manifest["treatment"]["base_plate"]
            assert (
                digest(previous / "Budapest/plate.mp4")
                == manifest["plate_sha256"]
                == "c5174848e4968f5013cde1811ed1420eeba195728c4238c047e50590bff23251"
            )
            for f in ("wan10_city.py", *ASSETS):
                assert digest(f) == manifest["source_assets"][f], f
        if water12:
            from wan12_water import BASE, CONTROL, TRIALS12, Water

            version12 = "Mix" if river13 else key.removeprefix("NearTram-B-wan12")
            assert version12 in TRIALS12
            parent_optics = "NearTram-B-wan11Mix"
            previous = Path("../cities-motion-" + parent_optics)
            parent_river = previous / "Budapest/plate.mp4"
            ambient = Path("../cities-motion-NearTram-B-wan11T/Budapest/plate.mp4")
            manifest = json.loads((previous / "Budapest.scene.json").read_text())
            assert manifest["treatment"]["name"] == parent_optics
            assert digest(parent_river) == manifest["plate_sha256"] == BASE
            assert manifest["profile"] == base["profile"]
            if version12 == "A":
                assert digest(ambient) == CONTROL
            for f in (
                "wan11_city.py",
                "wan10_city.py",
                "wan05_tram.py",
                "line2_plate.py",
                "line2_mechanics.py",
                "C03b.png",
                "Korzo.png",
            ):
                assert digest(f) == manifest["source_assets"][f], f
        if river13:
            from wan13_water import REFERENCE, TRIALS13, River13

            version13 = key.removeprefix("NearTram-B-wan13")
            assert version13 in TRIALS13
            parent_optics = "NearTram-B-wan12Mix"
            prior = Path("../cities-motion-" + parent_optics)
            manifest = json.loads((prior / "Budapest.scene.json").read_text())
            assert manifest["treatment"]["name"] == parent_optics
            assert (
                digest(prior / "Budapest/plate.mp4")
                == manifest["plate_sha256"]
                == REFERENCE
            )
            assert manifest["treatment"]["base_plate"] == BASE
            assert manifest["profile"] == base["profile"]
        study = "Mix"
    reconstruction09 = key.startswith("NearTram-B-wan09")
    lighting08 = reconstruction09 or key.startswith("NearTram-B-wan08")
    optics07 = lighting08 or key.startswith("NearTram-B-wan07")
    if architecture06 or optics07:
        from wan06_city import TRIALS, Architecture

        version06 = key.removeprefix("NearTram-B-wan06")
        parent_optics = "NearTram-B-wan05Mix"
        if optics07:
            from wan07_city import OPTICAL_TESTS, Optics07

            version07 = key.removeprefix("NearTram-B-wan07")
            if lighting08:
                from wan08_city import TRIALS08, Illumination08

                version08 = key.removeprefix("NearTram-B-wan08").removesuffix("2")
                if reconstruction09:
                    from wan09_city import ASSETS, TRIALS09, Reconstruction09

                    version09 = key.removeprefix("NearTram-B-wan09")
                    assert version09 in TRIALS09
                    version08 = "Mix"
                assert version08 in TRIALS08
                version07 = "Mix"
            assert version07 in OPTICAL_TESTS
            version06 = "Mix"
            parent_optics = (
                "NearTram-B-wan07Mix" if lighting08 else "NearTram-B-wan06Mix"
            )
        if reconstruction09:
            parent_optics = "NearTram-B-wan08Mix2"
        assert version06 in TRIALS
        study = "Mix"
        approved = Path("../cities-motion-" + parent_optics)
        manifest = json.loads((approved / "Budapest.scene.json").read_text())
        assert manifest["treatment"]["name"] == parent_optics
        assert manifest["profile"] == base["profile"]
        if reconstruction09:
            assert digest("wan08_city.py") == manifest["source_assets"]["wan08_city.py"]
        if lighting08:
            assert digest("wan07_city.py") == manifest["source_assets"]["wan07_city.py"]
        if optics07:
            for file in ("wan05_city.py", "wan06_city.py", "study.py"):
                assert digest(file) == manifest["source_assets"][file], file
        for file in (
            "C03b.png",
            "wan05_tram.py",
            "passC-a.mp4",
            "exitD-a.mp4",
            "line2.json",
            "line2_plate.py",
            "line2_mechanics.py",
            "pest_tram.py",
        ):
            assert digest(file) == manifest["source_assets"][file], file
    version14 = (
        key.removeprefix("NearTram-B-wan14")
        if key.startswith("NearTram-B-wan14")
        else None
    )
    version15 = (
        key.removeprefix("NearTram-B-wan15")
        if key.startswith("NearTram-B-wan15")
        else None
    )
    version17 = (
        key.removeprefix("NearTram-B-wan17")
        if key.startswith("NearTram-B-wan17")
        else ""
    )
    version18 = (
        key.removeprefix("NearTram-B-wan18")
        if key.startswith("NearTram-B-wan18")
        else ""
    )
    version19 = (
        key.removeprefix("NearTram-B-wan19")
        if key.startswith("NearTram-B-wan19")
        else ""
    )
    version20 = (
        key.removeprefix("NearTram-B-wan20")
        if key.startswith("NearTram-B-wan20")
        else ""
    )
    version21 = key.removeprefix("NearTram-B-wan21") if key.startswith("NearTram-B-wan21") else ""
    version22 = key.removeprefix("NearTram-B-wan22") if key.startswith("NearTram-B-wan22") else ""
    version23 = key.removeprefix("NearTram-B-wan23") if key.startswith("NearTram-B-wan23") else ""
    version24 = key.removeprefix("NearTram-B-wan24") if key.startswith("NearTram-B-wan24") else ""
    version25 = key.removeprefix("NearTram-B-wan25") if key.startswith("NearTram-B-wan25") else ""
    version26 = key.removeprefix("NearTram-B-wan26") if key.startswith("NearTram-B-wan26") else ""
    if version26:
        from wan26_scene import PARENT26, SD, Study26, parent26, render26, sensor26
        version25 = "MixFull"
    if version25:
        from wan25_scene import PARENT25, Full25, Study25, parent25

        version24 = "Mix"
    if version24:
        from wan24_scene import PARENT24, Study24, parent24

        version23 = "A"
    if version23:
        from wan23_scene import PARENT23, Study23, parent23

        version22 = "Mix"
    if version22:
        from wan22_scene import PARENT22, Study22, parent22

        version21 = "Mix"
    if version21:
        from wan21_scene import PARENT21, Study21, parent21, render_window

        version20 = "Mix"
    if version20:
        from wan20_scene import PARENT20, Study20, parent20

        version19 = "A"
    if version19:
        from wan19_study import PARENT19, SAMPLES, Study19, parent19

        version18 = "Mix"
    motion18 = version18 == "MixMotion"
    if motion18:
        version18 = "Mix"
    if version18:
        version17 = "Mix"
    version16 = (
        "A"
        if version17
        else (
            key.removeprefix("NearTram-B-wan16")
            if key.startswith("NearTram-B-wan16")
            else ""
        )
    )
    if version16:
        from wan16_scene import PARENT16, STUDIES, Hillside, Surround16, parent16

        version15 = "Mix"
        grade16 = Hillside() if version16 in ("A", "Mix") else None
    if version15:
        from wan15_face import PARENT15, TRIALS15, Face15, check_parent

        version14 = "D"
    if version14:
        from wan14_presenter import PARENT, SHA, TRIALS, Integration14, verify

        manifest = verify(version14)
        if version16:
            from wan15_face import PARENT15 as prior15

            prior = json.loads(
                Path("../cities-motion-" + prior15 + "/Budapest.scene.json").read_text()
            )
            assert (
                prior["treatment"]["name"] == prior15
                and prior["plate_sha256"] == manifest["plate_sha256"]
            )
            manifest = parent16(version16, prior)
            if version17:
                from wan17_study import PARENT17, TRIALS17, Plate17, Study17, parent17

                manifest = parent17(version17, manifest)
                grade17 = Plate17(version17)
                if version18:
                    from wan18_study import (
                        PARENT18,
                        TRIALS18,
                        Study18,
                        bank18,
                        parent18,
                        render_stills,
                    )

                    manifest = parent18(version18, manifest)
                    if version19:
                        manifest = parent19(manifest)
                        if version20:
                            manifest = parent20(manifest)
                            if version21:
                                manifest = parent21(manifest)
                                if version22:
                                    manifest = parent22(manifest)
                                    if version23:
                                        manifest = parent23(manifest)
                                        if version24:
                                            manifest = parent24(manifest)
                                            if version25:
                                                manifest = parent25(manifest)
                                                if version26:
                                                    manifest = parent26(manifest)
        elif version15:
            manifest = check_parent(version15, manifest)
        study = "Mix"
    tracked = single10 or bool(version14)
    city = study in {"E", "F", "G", "Mix"}
    near = study in {"B", "C", "D", "Mix"}
    parent_key = "V20Empty"
    if architecture:
        from buda_facades import STRENGTH, facade
    if architecture or study:
        ref = json.loads(
            Path("../cities-motion-NearTram-B-wan03/Budapest.scene.json").read_text()
        )
        assert ref["treatment"]["name"] == "NearTram-B-wan03"
        for file in ("line2.json", "passC-a.mp4", "exitD-a.mp4", "line2_mechanics.py"):
            assert digest(file) == ref["source_assets"][file]
    if evening_trial:
        from buda_evening import TRIALS, evening

        parent_key = TRIALS[key]
        previous = json.loads(
            Path("../cities-motion-NearTram-B-wan03/Budapest.scene.json").read_text()
        )
        assert previous["treatment"]["name"] == "NearTram-B-wan03"
        assert previous["source_assets"]["line2.json"] == digest("line2.json")
    parent = json.loads(
        Path(f"../cities-motion-{parent_key[1:]}/Budapest.scene.json").read_text()
    )
    assert parent["treatment"]["name"] == parent_key
    assert parent["treatment"]["presenter_plate"] == base["plate_sha256"]
    assert key.startswith("NearTram-") and Path("trial.txt").read_text().strip() == key
    assert base["treatment"]["name"] == "V11C" and base["profile"]["scale"] == 1
    assert COUNT == 375 and base["start"] == START
    assert digest(baseline) == base["plate_sha256"]
    assert geometry()["V11C"] == base["treatment"]["placement"]
    for file, sha in parent["source_assets"].items():
        if file != "trial.txt":
            assert digest(file) == sha, file
    assert not Path("Budapest").is_symlink()
    if city and not version14:
        from cities import build
        from wan05_city import SteadyBuda

        for name in ("plate.mp4", "defocus.npy"):
            assert not Path("Budapest", name).is_symlink()
        if single10:
            if water12:
                cv.setNumThreads(3)
                scene = (
                    River13(version13, parent_river)
                    if river13
                    else Water(version12, parent_river, ambient)
                )
            else:
                scene = (
                    Dusk(version11, locked)
                    if dusk11
                    else SingleCamera(version10, locked)
                )
            build("Budapest", factory=lambda name, proof: scene)
            assert scene.j == COUNT and scene.last == 359
        elif reconstruction09:
            build("Budapest", factory=lambda name, proof: Reconstruction09(version09))
        elif lighting08:
            build("Budapest", factory=lambda name, proof: Illumination08(version08))
        elif optics07:
            build("Budapest", factory=lambda name, proof: Optics07(version07))
        elif architecture06:
            build("Budapest", factory=lambda name, proof: Architecture(version06))
        else:
            build("Budapest", factory=lambda name, proof: SteadyBuda(study))
        assert digest("Budapest/defocus.npy") == parent["depth_sha256"]
    elif not version14:
        assert digest("Budapest/plate.mp4") == parent["plate_sha256"]
    take = key.split("-")[1]
    empty = take == "Empty"
    lit = not key.endswith("-off")
    cv.setNumThreads(3)
    wan = (
        bool(study)
        or architecture
        or evening_trial
        or key
        in {
            "NearTram-B-wan01",
            "NearTram-B-wan02",
            "NearTram-B-wan03",
        }
    )
    if wan:
        from line2_plate import GeneratedTram

        tram = GeneratedTram()
        if near:
            from wan05_tram import Interaction05

            treatment05 = Interaction05(tram, study)
        assert ("enamel_reduction" in tram.spec) == (
            bool(study) or architecture or evening_trial or key.endswith("wan03")
        )
    else:
        tram = Tram()
    if version26:
        optics19 = Study26(version26)
    elif version25:
        optics19 = Full25() if version25 == "MixFull" else Study25(version25)
    elif version24:
        optics19 = Study24(version24)
    elif version23:
        optics19 = Study23(version23)
    elif version22:
        optics19 = Study22(version22)
    elif version21:
        optics19 = Study21(version21)
    elif version19:
        optics19 = Study20(version20) if version20 else Study19(version19)
    trace = []
    print("plate-ready", key, flush=True)
    jobs = []

    passes = []
    per_frame = []

    class LockedFinish(GrainMatch, AlignmentFinish):
        variant = replace(AlignmentFinish.variant, optics="V11C")

        def frame(self, src, mask, plate, normals, tiles, index, *args):
            if tracked:
                assert index == START + len(passes)
                per_frame.clear()
            n = int((index - START + 0.5) * 24 / 25)
            nose = -90.0 if empty else front(take, n / 24)
            if wan:
                # The generated windows have their own timing and positions.
                field, rails = tram.sample(n)
            else:
                field, rails = tram.lighting(nose)
            trace.append([n, nose, *field, rails.max()])
            self.active = lit and (field.max() > 0 if wan else -6.5 < nose < 32.7)
            if self.active:
                self.left, self.right, self.shade = map(float, field)
                self.rail_field = torch.as_tensor(rails, device=self.device)[
                    None, None, :
                ]
            if evening_trial:
                plate = evening(plate, n)
            if architecture:
                plate = facade(plate, n, STRENGTH[key])
            if version19:
                plate = optics19(plate, n)
            if near:
                plate = treatment05.ground(plate, n)
                self.n05 = n
            if version16 and grade16 is not None:
                graded = grade16(plate)
                plate = bank18(plate, graded) if version18 in ("A", "Mix") else graded
            if version17:
                plate = grade17(plate, n)
                if version22:
                    plate = optics19.windows(plate, n)
                if version18 == "B":
                    self.city18 = plate.copy()
            result = super().frame(
                src,
                mask,
                tram.plate(plate, n if wan else nose),
                normals,
                tiles,
                index,
                *args,
            )

            if tracked:
                assert per_frame == ["light", "background", "camera", "grain"], (
                    index,
                    per_frame,
                )
                passes.append(index)
            return result

        def expose_frame(self, composite, index):
            if version26:
                self.frame26 = index
            if tracked:
                per_frame.append("camera")
            if version14 in ("C", "D", "Mix"):
                return self.lens14(composite, index)
            return super().expose_frame(composite, index)

        def finish_noise(self, *args):
            if tracked:
                per_frame.append("grain")
            if version14 in ("C", "D", "Mix"):
                field = args[0] * self.sensor
                if version26:
                    return sensor26(self, field, *args[1:], SD[version26])
                return field
            return super().finish_noise(*args)

        def light(self, rgb, alpha, bg, *args):
            if tracked:
                per_frame.append("light")
            plate = control()
            assert plate is not None
            if version18 == "B":
                plate = self.city18
            fg = super().light(rgb, alpha, linear(self.tensor(plate)), *args)
            if not self.active:
                return fg
            surfaces = args[-1]
            # Broad outward-facing lobes derived from the live silhouette.
            soft = gaussian(alpha, 21, 3)
            up = F.pad(soft[:, :-46], (0, 0, 46, 0))
            l = F.pad(soft[:, :, :-61], (61, 0))
            r = F.pad(soft[:, :, 61:], (0, 61))
            left = (soft - 0.74 * l - 0.26 * up).clamp_min(0)
            right = (soft - 0.74 * r - 0.26 * up).clamp_min(0)
            skin = 1 - smooth(surfaces.skin, 0.015, 0.25)
            material = (surfaces.cloth + surfaces.hair).clamp(0, 1) * skin * alpha
            # No change to hands, frontal skin, eyes, lanyard or badge.
            x = torch.arange(1920, device=fg.device)[None, None, :]
            side = smooth((x - 945).abs(), 168, 278)
            material *= 1 - smooth(self.rows, 0.77, 0.86)
            material *= torch.maximum(
                side, (1 - smooth(self.rows, 0.16, 0.23)) * surfaces.hair
            )
            lev = material * (left * self.left + right * self.right) * 3.4
            sky = material * (left + right).clamp_max(1) * self.shade
            wrap = fg.new_tensor([0.011, 0.0052, 0.0016])[:, None, None]
            loss = fg.new_tensor([0.022, 0.05, 0.098])[:, None, None]
            return fg * (1 - loss * sky) + lev * wrap

        def focus_background(self, bg):
            if tracked:
                per_frame.append("background")
            out = super().focus_background(bg)
            if not self.active:
                return out
            # The lit rim faces up or sideways. Only iron receives it.
            m = self.rail
            soft = gaussian(m, 5, 2)
            rim = (soft - F.pad(soft[:, :-11], (0, 0, 11, 0))).clamp_min(0)
            left = (soft - F.pad(soft[:, :, :-10], (10, 0))).clamp_min(0)
            right = (soft - F.pad(soft[:, :, 10:], (0, 10))).clamp_min(0)
            facing = 0.115 + 0.85 * rim + 0.42 * (left + right)
            power = m * facing * self.rail_field * (1 - 0.52 * self.occlusion)
            result = (
                out * (1 - 0.035 * m * self.shade)
                + power * bg.new_tensor([0.051, 0.026, 0.008])[:, None, None]
            )

            if study in {"B", "Mix"}:
                result = treatment05.metal(result, self.n05, m, facing, self.occlusion)
            return result

    finish = LockedFinish
    if version14:

        class Presenter(Integration14, LockedFinish):
            version = version14

        finish = Presenter
        if version15:

            class FacePresenter(Face15, Presenter):
                study15 = version15

            finish = FacePresenter
            if version16:

                class ScenePresenter(Surround16, FacePresenter):
                    study16 = version16

                finish = ScenePresenter
                if version17:

                    class TrialPresenter(Study17, ScenePresenter):
                        trial17 = version17

                    finish = TrialPresenter
                    if version18:

                        class Presenter18(Study18, TrialPresenter):
                            trial18 = version18

                        finish = Presenter18

    def factory(*args, **kwargs):
        job = finish(*args, **kwargs)
        jobs.append(job)
        return job

    assert asdict(LockedFinish.variant) == base["treatment"]["variant"]
    with reader(baseline) as control:
        render_job = render
        if version26:
            render_job = render26
        elif version21 and version25 != "MixFull":
            render_job = render_window
        elif version18 and not (motion18 or version20):
            render_job = render_stills
        render_job(
            "Budapest",
            finish_class=factory,
            **({"samples": SAMPLES} if version19 and not version20 else {}),
            extra_assets=(
                *(optics19.assets if version19 else ()),
                *(("wan18_study.py", "render_wan18.sh") if version18 else ()),
                *(("wan17_study.py", "render_wan17.sh") if version17 else ()),
                *(("wan16_scene.py", "render_wan16.sh") if version16 else ()),
                *(("wan15_face.py", "render_wan15.sh") if version15 else ()),
                *(("wan14_presenter.py", "render_wan14.sh") if version14 else ()),
                "motion_near.py",
                "motion_near.sh",
                "line2_atlas.png",
                "pest_tram.py",
                "motion_v20.sh",
                "buda_v20.py",
                *parent["source_assets"],
                *(tram.assets if wan else ()),
                *(("wan05_city.py",) if city else ()),
                *(("wan06_city.py",) if architecture06 or optics07 else ()),
                *(
                    ("wan10_city.py", "wan07_city.py", "wan06_city.py", *ASSETS)
                    if single10
                    else ()
                ),
                *(("wan11_city.py",) if dusk11 else ()),
                *(("wan12_water.py",) if water12 else ()),
                *(("wan13_water.py",) if river13 else ()),
                *(("wan09_city.py", *ASSETS) if reconstruction09 else ()),
                *(("wan08_city.py",) if lighting08 else ()),
                *(("wan07_city.py",) if optics07 else ()),
                *(("wan05_tram.py",) if near else ()),
                *(("buda_facades.py",) if architecture else ()),
                *(("buda_evening.py",) if evening_trial else ()),
            ),
            treatment={
                **parent["treatment"],
                "name": key,
                **(
                    {
                        "wan05": study,
                        "baseline": "NearTram-B-wan03",
                        "steady_practicals": city,
                    }
                    if study
                    else {}
                ),
                **(
                    {
                        "wan06": TRIALS[version06],
                        "baseline": parent_optics,
                        **({"wan09": TRIALS09[version09]} if reconstruction09 else {}),
                        **({"wan08": TRIALS08[version08]} if lighting08 else {}),
                        **({"wan07": OPTICAL_TESTS[version07]} if optics07 else {}),
                        "base_plate": manifest["plate_sha256"],
                    }
                    if architecture06 or optics07
                    else {}
                ),
                **(
                    {
                        "wan10": TRIALS10[version10],
                        **(
                            {
                                "wan13": TRIALS13[version13],
                                "river_input": BASE,
                                "open_sha256": digest("Open.mp4"),
                            }
                            if river13
                            else {}
                        ),
                        **(
                            {
                                "wan12": TRIALS12[version12],
                                "river_control": CONTROL if version12 == "A" else None,
                            }
                            if water12
                            else {}
                        ),
                        **(
                            {
                                "wan11": TRIALS11[version11],
                                "deck": "two-lane-taxis",
                                "source_plate": digest(locked),
                            }
                            if dusk11
                            else {}
                        ),
                        "baseline": parent_optics,
                        "base_plate": manifest["plate_sha256"],
                    }
                    if single10
                    else {}
                ),
                **({"wan_departure": tram.spec} if wan else {}),
                **(
                    {"far_bank_lighting": True, "baseline": "NearTram-B-wan03"}
                    if evening_trial
                    else {}
                ),
                **(
                    {"facade_strength": STRENGTH[key], "baseline": "NearTram-B-wan03"}
                    if architecture
                    else {}
                ),
                **(
                    {
                        **manifest["treatment"],
                        "name": key,
                        **({"wan18": TRIALS18[version18]} if version18 else {}),
                        **({"wan19": optics19.params} if version19 else {}),
                        **({"wan20": optics19.audit20} if version20 else {}),
                        **({"wan21": optics19.audit21} if version21 else {}),
                        **({"wan22": optics19.audit22} if version22 else {}),
                        **({"wan23": optics19.audit23} if version23 else {}),
                        **({"wan24": optics19.audit24} if version24 else {}),
                        **({"wan25": optics19.audit25} if version25 else {}),
                        **({"wan26": optics19.audit26} if version26 else {}),
                        "baseline": PARENT26
                        if version26
                        else PARENT25
                        if version25
                        else PARENT24
                        if version24
                        else PARENT23
                        if version23
                        else PARENT22
                        if version22
                        else PARENT21
                        if version21
                        else PARENT20
                        if version20
                        else PARENT19
                        if version19
                        else PARENT18
                        if version18
                        else PARENT17
                        if version17
                        else PARENT16
                        if version16
                        else PARENT15
                        if version15
                        else PARENT,
                        **({"wan17": TRIALS17[version17]} if version17 else {}),
                        **({"wan16": STUDIES[version16]} if version16 else {}),
                        **({"wan15": TRIALS15[version15]} if version15 else {}),
                        "base_plate": SHA,
                        "wan14": TRIALS[version14],
                    }
                    if version14
                    else {}
                ),
                "water_only": "V19C",
                "ferry_enabled": False,
                "near_pest": {
                    "light": lit,
                    "wire_m": WIRE,
                    "return_offset": FAR_OFFSET,
                    "entry": None if empty else ENTRY[take],
                    "speed": SPEED,
                    "gauge": GAUGE,
                    "depth": D,
                    "eye": EYE,
                },
                "presenter_plate": base["plate_sha256"],
            },
        )
    if version19:
        optics19.verify()
    if single10:
        assert passes == list(range(START, START + COUNT)) and len(jobs) == 1
        if water12:
            assert scene.checked == 360
        elif dusk11:
            assert scene.traffic.n == 360
        Path("pipeline.json").write_text(
            json.dumps(
                {
                    "worker": key,
                    "control": manifest["plate_sha256"],
                    "unique_motion_frames": scene.last + 1,
                    "input_frames": scene.j,
                    "checked_frames": len(passes),
                    "ordered_once_per_input": list(per_frame),
                    "city_sigma_native": SIGMA if version10 != "D" else None,
                    **(
                        {
                            "water_checks": scene.checked,
                            "city_focus_calls": 0,
                            "inherited_focus": "11Mix",
                            "lighting": "ABCD",
                        }
                        if water12
                        else {
                            "city_focus_calls": scene.calls,
                            **(
                                {
                                    "deck_changes": scene.traffic.n,
                                    "lighting": scene.flags,
                                }
                                if dusk11
                                else {}
                            ),
                            "max_delta_below_row624": int(abs(scene.delta[625:]).max()),
                        }
                    ),
                },
                indent=2,
            )
        )
    if version14:
        assert passes == list(range(START, START + COUNT)) and len(jobs) == 1
        jobs[0].report()
        Path("pipeline.json").write_text(
            json.dumps(
                {
                    "worker": key,
                    "control": SHA,
                    "checked_frames": len(passes),
                    "ordered_once_per_input": per_frame,
                    "unique_motion_frames": len({r[0] for r in trace}),
                    "shared_lens": version14 in ("C", "D", "Mix"),
                },
                indent=2,
            )
        )
    rows = torch.stack(jobs[0].audit_light).cpu().numpy()
    expected = np.loadtxt(root / "interaction.csv", delimiter=",")
    assert rows.shape == (COUNT, 3) and np.isfinite(rows).all()
    if version14 in ("B", "C", "D", "Mix"):
        # Adaptive feather changes fractional coverage. Check the moving
        # silhouette still projects onto the same receiver throughout.
        assert np.allclose(rows, expected, rtol=0.04, atol=0.001)
    else:
        assert np.allclose(rows, expected, rtol=1e-5)
    np.savetxt(
        "interaction.csv",
        rows,
        delimiter=",",
        header="visible_coverage,peak_shadow,peak_sky",
    )
    np.savetxt(
        "window.csv",
        trace,
        delimiter=",",
        header="frame,guide_nose,left,right,shade,rail_max",
    )
    print("complete", key, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
