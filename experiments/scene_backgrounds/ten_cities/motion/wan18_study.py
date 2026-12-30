"""Budapest 18. Four independent changes to Wan 17Mix and a shadow-off witness."""

import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

PARENT18 = "NearTram-B-wan17Mix"
TRIALS18 = {
    "Control": "17Mix, same raw shutter",
    "Off": "17Mix without presenter shadows",
    "A": "recover bank luminance at fixed hue",
    "B": "sample the graded city before the tram for inherited ambient light",
    "C": "project the rail key onto the ledge and pavement",
    "D": "increase dark plate sensor response",
    "Mix": "bank luminance and key-aligned stone receiver",
}
SAMPLES = (36, 192, 300)


def parent18(key, previous):
    from treatment import digest

    assert key in TRIALS18
    root = Path("../cities-motion-" + PARENT18)
    parent = json.loads((root / "Budapest.scene.json").read_text())
    assert parent["treatment"]["name"] == PARENT18 and parent["profile"]["scale"] == 1
    assert parent["treatment"]["baseline"] == previous["treatment"]["name"]
    for k in (
        "analysis",
        "profile",
        "plate_sha256",
        "depth_sha256",
        "start",
        "plate_start",
        "detail",
        "restoration",
        "windows",
    ):
        assert parent[k] == previous[k], k
    for name, sha in parent["source_assets"].items():
        assert digest(root / name) == sha, name
        if name not in ("motion_near.py", "trial.txt"):
            assert digest(name) == sha, name
    return parent


def bank18(before, graded, recovery=1.0):
    """Restore only the luminance removed by Hillside, in its own coordinates."""
    out = graded.copy()
    sl = np.s_[:490, :1590]
    c = graded[sl].astype("f")
    y = cv.cvtColor(c, cv.COLOR_RGB2GRAY)
    old = cv.cvtColor(before[sl].astype("f"), cv.COLOR_RGB2GRAY)
    # Protect the roof ridge. Transition into the darker tree belt over
    # the full upper bank. Everything here is independent of the presenter.
    t = ((np.arange(len(y), dtype="f")[:, None] - 72) / 188).clip(0, 1)
    lift = 0.35 + 0.65 * t * t * (3 - 2 * t)
    scale = 1 + lift * recovery * (old - y).clip(min=0) / np.maximum(y, 1)
    out[sl] = np.rint(c * scale[..., None]).clip(0, 255).astype("uint8")
    return out


def receiver18(xx, yy, front, reverse, iron):
    # The ledge top rises toward the right in plate space. No attenuation
    # above the masonry, nor where a foreground iron foot covers the stone.
    t = ((yy + 0.032 * xx - 970) / 11).clamp(0, 1)
    stone = t * t * (3 - 2 * t) * (1 - iron)
    return stone * (0.098 * front + 0.029 * reverse)


def dark_gain18(sensor, coverage):
    t = ((sensor - 1.10) / 0.21).clamp(0, 1)
    return 1 + 0.15 * t * t * (3 - 2 * t) * (1 - coverage)


class Study18:
    def light(self, rgb, alpha, bg, *args):
        from seine_finish import gaussian

        fg = super().light(rgb, alpha, bg, *args)
        if self.trial18 == "Off":
            self.near = self.cast = self.occlusion = torch.zeros_like(self.cast)
        elif self.trial18 in ("C", "Mix"):
            # Use the exact V10 projected key before clipping it to the iron.
            projected = F.grid_sample(
                alpha[None], self.grid, align_corners=True, padding_mode="border"
            )[0]
            self.stone18 = receiver18(
                self.xx, self.yy, gaussian(projected, 56, 8), self.cast, self.rail
            )
            # Replace V14's leftward stone term once. Keep both iron terms.
            self.cast = torch.zeros_like(self.cast)
        return fg

    def focus_background(self, bg):
        out = super().focus_background(bg)
        if self.trial18 in ("C", "Mix"):
            return out * (1 - self.stone18)
        return out

    def finish_noise(self, noise, layer_alpha, x, y):
        from seine_finish import gaussian

        field = super().finish_noise(noise, layer_alpha, x, y)
        if self.trial18 != "D":
            return field
        # Conservative margin covers lens warp and the small shared camera move.
        placed = torch.zeros_like(field[:1])
        h, w = layer_alpha.shape[-2:]
        placed[:, y : y + h, x : x + w] = layer_alpha
        guard = gaussian(F.max_pool2d(placed, 31, 1, 15), 4, 2).clamp(0, 1)
        return field * dark_gain18(self.sensor, guard)


@contextmanager
def shutter_writer(path, shape, watermark, *, fine=False, samples=SAMPLES):
    """Keep only the selected 24 Hz exposures while consuming ordered 25 Hz history."""
    from treatment import COUNT

    from korzo import source_offset

    ids = {source_offset(n): n for n in samples}
    pos = 0

    def write(frame):
        nonlocal pos
        if pos in ids:
            rgb = np.asarray(frame)
            assert rgb.shape == (1080, 1920, 3) and rgb.dtype == np.uint8
            assert cv.imwrite(
                f"study-{ids[pos]}.png", cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
            )
        pos += 1

    yield write
    assert pos == COUNT


def render_stills(name, *, finish_class, extra_assets, treatment, samples=SAMPLES):
    """Mirror film.render setup. No movie writer, audio pass or playback test."""
    from film import COUNT, SOURCE, START, Session, digest

    root = Path("../cities-motion-" + PARENT18)
    ref = json.loads((root / "Budapest.scene.json").read_text())
    ctrl = json.loads(Path("../london-e5-v25/V25.scene.json").read_text())["profile"]
    assert digest("cache/audit.json") == ref["restoration"]["audit_sha256"]
    (Path(name) / "scene.json").write_text(json.dumps(ref["profile"], indent=2))
    job = Session(
        Path("."), name, SOURCE, "cuda", start=START, finish_class=finish_class
    )
    job.finish.configure_room()
    job.finish.card = job.finish.card.astype("f")
    for j, axis in enumerate(["x", "y"]):
        job.finish.card[:, j] = (job.finish.card[:, j] - ctrl[axis]) / ctrl["scale"]
    with job:
        job.render(
            Path("study"),
            START,
            START + COUNT,
            output_writer=partial(shutter_writer, samples=samples),
        )
    for k in (
        "analysis",
        "profile",
        "detail",
        "start",
        "windows",
        "plate_sha256",
        "depth_sha256",
    ):
        assert ref[k] == job.audit[k], k
    job.audit.update(
        treatment=treatment,
        restoration=ref["restoration"],
        stills=samples,
        source_assets={f: digest(f) for f in {*ref["source_assets"], *extra_assets}},
    )
    Path(name + ".scene.json").write_text(json.dumps(job.audit, indent=2))
