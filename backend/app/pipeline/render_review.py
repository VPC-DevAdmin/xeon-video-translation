"""Bounded rerenders for discontinuity flags; no whole-video frame replacement."""
import json
from pathlib import Path
import shutil
import math


def learned_ready(audit):
    report=audit.get('learned_diagnostics') or {}
    sync=report.get('sync') or {}
    values=[sync.get(k) for k in ('offset_frames','confidence','min_distance','mouth_motion')]
    return (report.get('policy')=='cuda-video-qc-v1' and report.get('cpu_offload') is False
        and sync.get('reliable') is True and all(type(v) in (int,float) and math.isfinite(v) for v in values)
        and sync['mouth_motion']>.15 and sync['confidence']>=2.5
        and type(report.get('flow_excess_mean')) in (int,float) and math.isfinite(report['flow_excess_mean']))


def learned_better(original,candidate):
    if not learned_ready(original) or not learned_ready(candidate):return False
    # Better measured sync must not buy additional source-relative jumps.
    if severity(candidate) > severity(original):return False
    old,new=original['learned_diagnostics'],candidate['learned_diagnostics']
    a,b=old['sync'],new['sync']
    if (abs(b['offset_frames'])>abs(a['offset_frames']) or b['min_distance']>a['min_distance']+.1
        or b['confidence']<a['confidence']-.5 or new['flow_excess_mean']>old['flow_excess_mean']+.002):return False
    return (abs(b['offset_frames'])<abs(a['offset_frames']) or b['min_distance']<a['min_distance']-.1
        or new['flow_excess_mean']<old['flow_excess_mean']-.002 or severity(candidate)<severity(original))


def severity(audit):
    temporal = audit.get("temporal_diagnostics", {})
    return len(temporal.get("review_frames", []))


def compatible(original, candidate):
    """Same tracked identity, crop and exported core; no texture regression."""
    appearance = lambda value: value.get("appearance_diagnostics", {})
    return (all(original.get(k) == candidate.get(k) for k in
                ("roi", "face_identity", "frames", "output_start_frame", "output_end_frame", "checkpoint_sha256", "frame_rois", "color_mode", "crop_mode", "compositing_policy", "matte_stabilization", "motion_context"))
            and candidate.get("audit_available") is True
            and len(appearance(candidate).get("chin_texture_review_frames", []))
                <= len(appearance(original).get("chin_texture_review_frames", []))
            and len(appearance(candidate).get("upper_face_review_frames", []))
                <= len(appearance(original).get("upper_face_review_frames", [])))


def encoded_better(original,candidate):
    a,b=original.get('encoded_diagnostics'),candidate.get('encoded_diagnostics')
    if not a or not b:return False
    for value in (a,b):
        if (value.get('policy')!='cuda-export-video-qc-v1' or value.get('scope')!='decoded_full_scene'
            or value.get('device')!='cuda' or value.get('cpu_offload') is not False):return False
    if a.get('frames')!=b.get('frames') or severity(candidate)>severity(original):return False
    for key in ('chin_texture_review_frames','upper_face_review_frames'):
        if len(b['appearance_diagnostics'][key])>len(a['appearance_diagnostics'][key]):return False
    old,new=a['appearance_diagnostics'],b['appearance_diagnostics']
    if old.get('chin_texture_assessed') is not True or new.get('chin_texture_assessed') is not True:return False
    for key,direction,tolerance in [('chin_texture_ratio_median',-1,.05),('upper_face_delta_mean',1,.5)]:
        x,y=old.get(key),new.get(key)
        if not all(type(v) in (float,int) and math.isfinite(v) for v in (x,y)):return False
        if direction*(y-x)>tolerance:return False
    if (len(b['background_diagnostics']['review_frames'])>len(a['background_diagnostics']['review_frames'])
        or b['background_diagnostics']['maximum_channel_bias']>a['background_diagnostics']['maximum_channel_bias']+.5):return False
    # Sync/flow evidence is measured on decoded scene crops, not raw generator output.
    return learned_better(a,b)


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
    learned=bool(overrides.get('learned_video_checks'))
    encoded=bool(overrides.get('encoded_video_checks'))
    selection=audit.get('encoded_diagnostics') if encoded else audit
    if encoded and not selection:raise RuntimeError('Encoded retake checks were requested but not produced')
    needs_retake=severity(audit)>=3 or severity(selection)>=3 or (learned_ready(selection) and
        (abs(selection['learned_diagnostics']['sync']['offset_frames'])>1 or selection['learned_diagnostics']['flow_excess_mean']>.04))
    if encoded:needs_retake |= len(selection['background_diagnostics']['review_frames'])>=3
    if needs_retake:
        for attempt in range(retries):
            path = output.with_name(f"{output.stem}.retry-{attempt}.mp4")
            path.with_suffix(".quality.json").unlink(missing_ok=True)
            seed = overrides.get("seed", 42) + 1009*(attempt+1)
            run(backend, source, audio, path, quality_overrides={**overrides, "seed": seed})
            candidate = json.loads(path.with_suffix(".quality.json").read_text())
            accepted = compatible(initial, candidate) and (encoded_better(audit,candidate) if encoded else learned_better(audit,candidate) if learned
                else severity(candidate) < severity(audit))
            attempts.append({"seed": seed, "flagged_frames": severity(candidate), "selected": accepted,
                             **({'learned_diagnostics':candidate.get('learned_diagnostics')} if learned else {})})
            if accepted:
                for row in attempts[:-1]: row["selected"] = False
                shutil.copyfile(path, output)
                if overrides.get("export_speech_patch"):
                    shutil.copyfile(path.with_suffix(".speech.npz"), output.with_suffix(".speech.npz"))
                audit = candidate
            # Keep alternative files/evidence for review and reproducibility.
            if severity(audit) == 0 and not learned and not encoded:
                break
    audit["automatic_retake"] = {"attempts": attempts, "selection_is_perceptual": False,
        "criterion": "decoded-scene sync/flow ranking with nonworsening texture, background and raw generation flags" if encoded else "confidence-gated sync/flow ranking with unchanged identity/ROI and no additional texture flags" if learned else "fewer source-relative discontinuity flags with unchanged identity/ROI and no additional texture flags",
        "review_required": encoded or learned or bool(severity(audit) or audit.get("appearance_diagnostics", {}).get("chin_texture_review_frames"))}
    audit_path.write_text(json.dumps(audit, indent=2))
    return audit
