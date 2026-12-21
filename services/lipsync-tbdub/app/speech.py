"""Export only articulation pixels, before the separate full-head QC encode."""

import numpy as np


def export(path, corrected, lips, source_labels, rois, start):
    """Save lossless native-coordinate RGBA tiles. Never blend two mouths."""
    import torch
    import torch.nn.functional as F

    rectangles, tiles = [], {}
    for i, (x, y, size) in enumerate(rois):
        lip = lips[i]
        rows, cols = torch.where(lip)
        if not len(cols):
            raise ValueError(f"No speech landmarks at frame {start + i}")
        left, right = cols.min(), cols.max()
        top, bottom = rows.min(), rows.max()
        width = (right - left + 1).float()
        if width > lip.shape[1] * 0.55 or width < lip.shape[1] * 0.035:
            raise ValueError(f"Unreliable mouth extent at frame {start + i}")
        # Wider below the mouth to admit chin movement. Keep original nose,
        # eyes, hair and silhouette even when the cheek feather reaches them.
        u = torch.arange(lip.shape[1], device=lip.device)
        v = torch.arange(lip.shape[0], device=lip.device)[:, None]
        dx = torch.maximum(left - u, u - right).clamp_min(0) / (0.36 * width)
        dy = torch.maximum(
            (top - v) / (0.19 * width), (v - bottom) / (0.54 * width)
        ).clamp_min(0)
        t = (1.1 - (dx.square() + dy.square()).sqrt()).clamp(0, 1)
        mask = torch.where(lip, 1.0, t * t * (3 - 2 * t) * (source_labels[i] == 1))
        rgba = torch.cat((corrected[i].float(), (255 * mask)[None]))
        tile = (
            F.interpolate(
                rgba[None],
                (size, size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )[0]
            .round()
            .byte()
        )
        r, c = torch.where(tile[3])
        a, b, d, e = int(c.min()), int(r.min()), int(c.max()) + 1, int(r.max()) + 1
        rectangles.append((x + a, y + b, d - a, e - b))
        tiles[str(i)] = tile[:, b:e, a:d].contiguous().cpu().numpy()
    np.savez(path, version=1, start=start, rectangles=np.asarray(rectangles), **tiles)
