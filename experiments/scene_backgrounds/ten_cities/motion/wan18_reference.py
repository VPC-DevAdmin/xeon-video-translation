"""Read the archived Seine F session and save unencoded shutters beside Wan 18."""

import json
from pathlib import Path

from presenter import SilverRiverside
from seine_finish import SkinFinish
from treatment import COUNT, SOURCE, START, Session, digest

from wan18_study import SAMPLES, shutter_writer


class SeineReference(SkinFinish, SilverRiverside):
    pass


def main():
    original = json.loads(Path("../london-e5-v25/V25.scene.json").read_text())[
        "profile"
    ]
    ref = json.loads(Path("SeineF.scene.json").read_text())
    profile = ref["profile"]
    assert profile["scale"] == 1 and START == ref["start"] and COUNT == 375
    assert digest("cache/audit.json") == ref["restoration"]["audit_sha256"]
    for name, sha in ref["source_assets"].items():
        assert digest(name) == sha, name
    job = Session(
        Path("."), "SeineF", SOURCE, "cuda", start=START, finish_class=SeineReference
    )
    job.finish.configure_room()
    job.finish.card = job.finish.card.astype("f")
    for i, axis in enumerate(("x", "y")):
        job.finish.card[:, i] = (job.finish.card[:, i] - original[axis]) / original[
            "scale"
        ] + profile[axis]
    with job:
        job.render(Path("study"), START, START + COUNT, output_writer=shutter_writer)
    for k in (
        "analysis",
        "profile",
        "start",
        "detail",
        "windows",
        "plate_sha256",
        "depth_sha256",
    ):
        assert ref[k] == job.audit[k], k
    job.audit.update(stills=SAMPLES, reference=digest("SeineF.scene.json"))
    Path("SeineF-source.json").write_text(json.dumps(job.audit, indent=2))
    print("stills-ready")


if __name__ == "__main__":
    main()
