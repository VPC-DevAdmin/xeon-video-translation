"""Map final-export windows to the exact renderer crops for CUDA review."""
import json
import hashlib
from pathlib import Path
from .speech_candidates import sha256

POLICY='cuda-export-video-qc-v1'


def export_source(root, final, report):
    """Rebuild source cores with the same seek, CFR and context trim as rendering.

    Native inputs can be 59.94 FPS. Reviewing their raw frame indices against a
    25 FPS delivery is invalid. Only the established terminal CFR clone is used.
    """
    from .streaming import _cut_frames,duration,FPS
    from .windowed import run_ffmpeg
    from .delivery_review import video_packets
    source=root/'input.mp4';target=root/'delivery_source.mp4'
    frames=video_packets(final)['frames'];total=duration(source)
    identity={'policy':'delivery-source-grid-v1','source_sha256':sha256(source),'frames':frames,
        'windows':[[row['start'],row['end'],row['audit']['output_start_frame'],row['audit']['output_end_frame']]
            for row in report['windows']]}
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    manifest=root/'delivery_source.cache.json'
    if target.is_file() and manifest.is_file():
        try:
            cached=json.loads(manifest.read_text())
            if cached['fingerprint']==fingerprint and cached['sha256']==sha256(target):return target
        except (ValueError,KeyError):pass
    pieces=[];cursor=0
    folder=root/'delivery-source-pieces';folder.mkdir(exist_ok=True)
    for row in report['windows']:
        start,end=round(row['start']*FPS),round(row['end']*FPS)
        if cursor<start:
            gap=folder/f'gap-{cursor}.mp4';_cut_frames(source,cursor/FPS,start/FPS,total,gap,lossless=True);pieces.append(gap)
        audit=row['audit'];first=audit['output_start_frame'];last=audit['output_end_frame']
        left=start/FPS-first/FPS
        context=folder/f'context-{start}.mp4';part=folder/f'core-{start}.mp4'
        _cut_frames(source,left,end/FPS,total,context,lossless=True)
        from .windowed import encode
        encode(['-i',context,'-an','-vf',f'trim=start_frame={first}:end_frame={last},setpts=PTS-STARTPTS',
            '-r',FPS,'-fps_mode','cfr'],part,lossless=True)
        context.unlink();pieces.append(part);cursor=end
    if cursor<frames:
        gap=folder/f'gap-{cursor}.mp4';_cut_frames(source,cursor/FPS,frames/FPS,total,gap,lossless=True);pieces.append(gap)
    listing=folder/'concat.txt';listing.write_text('\n'.join(f"file '{p.name}'" for p in pieces))
    run_ffmpeg(['-f','concat','-safe','1','-i',listing,'-an','-c:v','copy',target])
    if video_packets(target)['frames']!=frames:raise RuntimeError('Export source grid reconstruction failed')
    temp=manifest.with_suffix('.tmp');temp.write_text(json.dumps({'fingerprint':fingerprint,'sha256':sha256(target),'identity':identity}))
    temp.replace(manifest)
    for piece in pieces:piece.unlink()
    listing.unlink();folder.rmdir()
    return target


def windows_for(report):
    result=[]
    for row in report.get('windows',[]):
        audit=row['audit'];start=round(row['start']*25);end=round(row['end']*25)
        first=audit['output_start_frame'];last=audit['output_end_frame']
        if end-start!=last-first or audit.get('frames')!=end-start:
            raise ValueError('Renderer and exported window frame grids differ')
        tracked=audit.get('frame_rois')
        if tracked is not None:
            tracked=tracked[first:last]
            if len(tracked)!=end-start:raise ValueError('Incomplete exported crop metadata')
        result.append({'start_frame':start,'end_frame':end,'roi':audit['roi'],'frame_rois':tracked})
    if not result:raise ValueError('Final visual checks require renderer crop audits')
    return result


def handoffs_for(report, frames):
    """Review outgoing faces even when another face owns the speech window."""
    result=[]
    for tail in report.get('face_settling_tails',[]):
        start,end=round(tail['start']*25),round(tail['end']*25)
        if not 0<=start<end<=frames or end-start>38:
            raise ValueError('Invalid outgoing face tail frame grid')
        result.append({'start_frame':max(0,start-2),'end_frame':min(frames,end+2),
                       'roi':tail['roi'],'frame_rois':None})
    return sorted(result,key=lambda r:r['start_frame'])


def place_windows(windows, profile):
    def place(roi):
        x, y, side = (round(value * profile["scale"]) for value in roi)
        return [x + profile["x"], y + profile["y"], side]

    for row in windows:
        row["roi"] = place(row["roi"])
        if row["frame_rois"]:
            row["frame_rois"] = [place(roi) for roi in row["frame_rois"]]


def scene_control(root, scene_id, windows, handoffs):
    """Use the original speaker under the identical camera and lighting for final QC."""
    from ..config import settings
    from .watermark import _drawtext_filter
    from scene_render.finish import Profile
    from scene_render.session import Session
    audit = json.loads((root / "scene.json").read_text())
    # Resolve disabled defaults for controls added after an older render.
    audit["profile"] = vars(Profile(**audit["profile"]))
    target = root / "delivery_source.mp4"
    with Session(settings.scene_root, scene_id, root / audit["input_name"], settings.resolved_device) as session:
        for key in ("analysis", "profile", "plate_sha256", "depth_sha256"):
            if audit[key] != session.audit[key]:
                raise RuntimeError("Scene assets changed before final review")
        if audit.get("detail") != session.audit.get("detail"):
            raise RuntimeError("Source detail changed before final review")
        if audit.get("reconstruction") != session.audit.get("reconstruction"):
            raise RuntimeError("Source reconstruction changed before final review")
        place_windows(windows, audit["profile"])
        place_windows(handoffs, audit["profile"])
        badge = _drawtext_filter(settings.watermark_text) if audit["watermark"] else None
        session.render(target, 0, session.total, watermark=badge)
    return target


def review(root, final):
    from ._lipsync.tbdub_client import review_video
    root=Path(root);final=Path(final)
    report=json.loads((root/'quality_report.json').read_text())
    from .delivery_review import video_packets
    windows = windows_for(report)
    handoffs = handoffs_for(report, video_packets(final)["frames"]) if report.get("face_settling_tails") else []
    if report.get("scene_id"):
        source = scene_control(root, report["scene_id"], windows, handoffs)
    else:
        source = export_source(root, final, report)
    audio=root/'delivery_audio.wav'
    boundaries=root/'stream-pieces/source-boundaries.json'
    cuts=report.get('source_cut_frames',[])
    if boundaries.exists():cuts=json.loads(boundaries.read_text()).get('cut_frames',cuts)
    result=review_video(final,source,audio,windows,cut_frames=cuts,handoffs=handoffs)
    if (result.get('policy')!=POLICY or result.get('scope')!='decoded_full_scene'
        or result.get('device')!='cuda' or result.get('cpu_offload') is not False
        or result.get('video_sha256')!=sha256(final) or result.get('source_sha256')!=sha256(source)
        or result.get('audio_sha256')!=sha256(audio)):
        raise RuntimeError('Final visual review did not verify the exact delivery artifacts')
    (root/'delivery_visual.json').write_text(json.dumps(result,indent=2))
    return result
