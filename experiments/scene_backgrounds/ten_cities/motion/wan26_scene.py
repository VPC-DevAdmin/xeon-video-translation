"""Budapest 26. Background luma grain within 25Mix's existing sensor stage."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from integration import camera as motion
from treatment import START, digest, direct
from wan25_scene import Full25

PARENT26 = "NearTram-B-wan25MixFull"
SD = {"Control": 0., "A": .6, "B": 1., "C": 1.4, "D": 1.8}
WINDOW26 = (7, 12)


def parent26(previous):
    root = Path("../cities-motion-" + PARENT26)
    ref = json.loads((root / "Budapest.scene.json").read_text())
    t = ref["treatment"]
    assert t["name"] == PARENT26 and t["baseline"] == previous["treatment"]["name"]
    assert t["wan25"]["seconds"] == [0, 15] and ref["profile"]["scale"] == 1
    for field in ("analysis", "profile", "start", "windows", "restoration",
                  "plate_sha256", "depth_sha256"):
        assert ref[field] == previous[field], field
    for name, sha in ref["source_assets"].items():
        assert digest(root / name) == sha, name
        if name not in ("motion_near.py", "trial.txt"):
            assert digest(name) == sha, name
    return ref


def plate_weight(job, alpha, x, y):
    """Reproject the matte through the exact lens14 grid before sensor noise."""
    placed = torch.zeros_like(job.sensor)
    h, w = alpha.shape[-2:]
    placed[:, y:y+h, x:x+w] = alpha
    zoom, dx, dy = motion((job.frame26 - START)/25)
    r = (1 + .0011*job.radius) / zoom
    grid = torch.stack(((job.xx-959.5-dx)*r/960, (job.yy-539.5-dy)*r/540), dim=-1)
    a = F.grid_sample(placed[None], grid, mode="bicubic", padding_mode="border",
                      align_corners=False)[0].clamp(0,1)
    # Fade only through fractional coverage, no expanded grain-free halo.
    return 1-a*a*(3-2*a)


def sensor26(job, shared, alpha, x, y, sd):
    if not sd or not 175 <= job.frame26-START < 300:
        return shared
    weight = plate_weight(job, alpha, x, y)
    # The same unit field for A-D, independent of the shared 7919 + index seed.
    gen = torch.Generator(device=shared.device).manual_seed(260000 + job.frame26)
    residual = torch.randn(weight.shape, device=shared.device, generator=gen)
    return shared + sd*weight*residual


class Study26(Full25):
    assets = (*Full25.assets, "wan26_scene.py", "render_wan26.sh")

    def __init__(self, key):
        super().__init__()
        self.audit26 = dict(trial=key, seconds=WINDOW26, extra_luma_sd=SD[key],
                            units="8-bit full range before Rec.709 encode",
                            seed_offset=260000, parent=PARENT26)


@contextmanager
def writer26(path, shape, watermark=None, *, fine=False):
    # Process the full take so all histories, lighting and frame seeds agree.
    with direct(path, shape, watermark, fine=fine) as push:
        count = 0
        def accept(frame):
            nonlocal count
            if 175 <= count < 300:
                push(frame)
            count += 1
        yield accept
        assert count == 375


def render26(*args, **kwargs):
    spec = importlib.util.spec_from_file_location("clip26", "film.py")
    clip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clip)
    clip.direct = writer26
    return clip.render(*args, **kwargs)
