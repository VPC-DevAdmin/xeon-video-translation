"""Stable single-speaker crops from the GPU identity tracker, on a 25 fps grid."""
import math
import numpy as np


def select_roi(tracks, identity, offset, count, width, height):
    people = tracks.get('people', [])
    if identity is None:
        present = [p['id'] for p in people if p['presence'] >= .15]
        if len(present) != 1:
            raise ValueError('Select a speaker identity for a video containing multiple people')
        identity = present[0]
    if tracks.get('fps') != 25 or not 0 <= identity < len(people):
        raise ValueError('Invalid face identity or tracking frame rate')
    if offset < 0 or count < 1 or offset + count > tracks['frames'] + 1:
        raise ValueError('Face track does not cover the complete render window')
    def window(values):
        # ffmpeg's CFR export may repeat one final frame where the tracker
        # rounded the source duration down. Extend only that grid endpoint.
        values = np.asarray(values)
        if offset + count == tracks['frames'] + 1:
            values = np.concatenate([values, values[-1:]], axis=0)
        return values[offset:offset+count]
    points = window(tracks['landmarks'][identity]).astype(np.float64)
    visible = window(tracks['visible'][identity]) > .5
    if visible.mean() < .85 or not np.isfinite(points).all():
        raise ValueError('Speaker is not reliably visible; review the speaker assignment or use audio-only translation')
    eyes = points[visible, :2].mean(axis=1)
    eye_distance = np.linalg.norm(points[visible, 0] - points[visible, 1], axis=1)
    distance = float(np.quantile(eye_distance, .95))
    if distance < 8:
        raise ValueError('Face is too small for reliable rendering')
    centers = eyes + np.array([0, .55 * distance])
    center = (centers.min(axis=0) + centers.max(axis=0)) / 2
    # The accepted framing is six eye distances across. Once that is more than the
    # model's 512 px render the face comes back upscaled and soft, so larger faces
    # are framed tighter: held at 512 px, then four eye distances across, which
    # still spans forehead to below the jaw.
    span = 6.0 if 6 * distance <= 512 else max(4.0, 512 / distance)
    size = int(math.ceil(max(128, span * distance, np.ptp(centers, axis=0).max() + (span - 1) * distance) / 2) * 2)
    if size > 2 * min(width, height):
        raise ValueError('Face is too close or moves too far for a stable crop; move back or split this shot')
    def place(centre, extent):
        if size <= extent:
            return int(np.clip(round(centre - size/2), 0, extent-size))
        # A close-up needs a crop wider than the frame. Keep the model's framing
        # (the face centred at its trained scale); the renderer pads past the edge.
        return int(round(centre - size/2))
    x, y = place(center[0], width), place(center[1], height)
    # All mouth/eye motion must stay well inside the fixed outer blend border.
    margin = 32  # fixed 24px feather plus an 8px safety margin
    if (points[visible] < np.array([x+margin, y+margin])).any() or (points[visible] > np.array([x+size-margin, y+size-margin])).any():
        raise ValueError('Face reaches the crop border; split the shot or use audio-only translation')
    for other in range(len(people)):
        if other == identity:
            continue
        other_points = window(tracks['landmarks'][other])[:, 2]
        other_visible = window(tracks['visible'][other]) > .5
        inside = ((other_points > [x, y]).all(axis=1) & (other_points < [x+size,y+size]).all(axis=1))
        if (inside & other_visible).any():
            raise ValueError('Crop contains another presenter; review the shot before rendering')
    return [x, y, size], identity, float(visible.mean())


def lower_face(tracks, identity, offset, count):
    """Per-frame (centre x, centre y, radius) of a disc covering mouth and jaw.

    Built from the eyes and nose: the centre sits 1.3 eye distances below the
    eyes along the face's own axis and the radius is 1.1 eye distances, which
    spans mid-nose to below an open jaw. Positions are averaged over five frames
    so the blend edge does not jitter. Frames without a visible face get radius
    zero, meaning "use the whole crop".
    """
    points = np.asarray(tracks['landmarks'][identity], dtype=np.float64)
    visible = np.asarray(tracks['visible'][identity]) > .5
    if offset + count == tracks['frames'] + 1:
        points = np.concatenate([points, points[-1:]], axis=0)
        visible = np.concatenate([visible, visible[-1:]], axis=0)
    points, visible = points[offset:offset+count], visible[offset:offset+count]
    eyes = points[:, :2].mean(axis=1)
    distance = np.linalg.norm(points[:, 0] - points[:, 1], axis=1)
    down = points[:, 2] - eyes
    down /= np.maximum(np.linalg.norm(down, axis=1, keepdims=True), 1e-6)
    discs = np.concatenate([eyes + 1.3 * distance[:, None] * down, 1.1 * distance[:, None]], axis=1)
    discs[~visible] = np.nan
    smoothed = np.zeros_like(discs)
    for i in range(count):
        near = discs[max(0, i-2):i+3]
        near = near[np.isfinite(near).all(axis=1)]
        if visible[i] and len(near):
            smoothed[i] = near.mean(axis=0)
    return smoothed.tolist()
