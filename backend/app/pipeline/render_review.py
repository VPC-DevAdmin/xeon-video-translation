"""Bounded rerenders for discontinuity flags; no whole-video frame replacement."""
import json
from pathlib import Path
import shutil


def severity(audit):
    temporal = audit.get("temporal_diagnostics", {})
    return len(temporal.get("review_frames", []))


def compatible(original, candidate):
    """Same tracked identity, crop and exported core; no texture regression."""
    appearance = lambda value: value.get("appearance_diagnostics", {})
    return (all(original.get(k) == candidate.get(k) for k in
                ("roi", "face_identity", "frames", "output_start_frame", "output_end_frame", "checkpoint_sha256"))
            and candidate.get("audit_available") is True
            and len(appearance(candidate).get("chin_texture_review_frames", []))
                <= len(appearance(original).get("chin_texture_review_frames", []))
            and len(appearance(candidate).get("upper_face_review_frames", []))
                <= len(appearance(original).get("upper_face_review_frames", [])))


def render(run, backend, source, audio, output, overrides, *, quality, retries=1):
    output.with_suffix(".quality.json").unlink(missing_ok=True)
    run(backend, source, audio, output, quality_overrides=overrides)
    audit_path = output.with_suffix(".quality.json")
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    if backend != "tbdub" or not quality or audit is None:
        return audit
    initial = audit
    attempts = [{"seed": overrides.get("seed", 42), "flagged_frames": severity(audit), "selected": True}]
    # One noisy frame is a review flag. Multiple discontinuities get a new
    # complete-window inference with fixed source frames and driving audio.
    if severity(audit) >= 3:
        for attempt in range(retries):
            path = output.with_name(f"{output.stem}.retry-{attempt}.mp4")
            path.with_suffix(".quality.json").unlink(missing_ok=True)
            seed = overrides.get("seed", 42) + 1009*(attempt+1)
            run(backend, source, audio, path, quality_overrides={**overrides, "seed": seed})
            candidate = json.loads(path.with_suffix(".quality.json").read_text())
            accepted = compatible(initial, candidate) and severity(candidate) < severity(audit)
            attempts.append({"seed": seed, "flagged_frames": severity(candidate), "selected": accepted})
            if accepted:
                for row in attempts[:-1]: row["selected"] = False
                shutil.copyfile(path, output)
                trail = path.with_name(path.stem + ".trail.mp4")
                if trail.exists():  # the frames the next window cross-fades from must match the chosen take
                    shutil.copyfile(trail, output.with_name(output.stem + ".trail.mp4"))
                    discs = trail.with_suffix(".discs.json")
                    if discs.exists():
                        shutil.copyfile(discs, output.with_name(output.stem + ".trail.discs.json"))
                audit = candidate
            # Keep alternative files/evidence for review and reproducibility.
            if severity(audit) == 0:
                break
    audit["automatic_retake"] = {"attempts": attempts, "selection_is_perceptual": False,
        "criterion": "fewer source-relative discontinuity flags with unchanged identity/ROI and no additional texture flags",
        "review_required": bool(severity(audit) or audit.get("appearance_diagnostics", {}).get("chin_texture_review_frames"))}
    audit_path.write_text(json.dumps(audit, indent=2))
    return audit
