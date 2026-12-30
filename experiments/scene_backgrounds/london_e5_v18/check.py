"""Geometry and time checks for the 15 s London experiment."""

import csv
import json
from pathlib import Path

import numpy as np
from cut import MARKS, action
from plate import tick


def check():
    # Verify that each of the 360 frames seen in the review corresponds to
    # one 24 Hz bird tick. The presenter analysis is unchanged at 25 Hz.
    kept = [n for n in range(375) if n % 25 != 12]
    assert [tick(n) for n in kept] == list(range(360))
    with Path("v18/tracks.csv").open() as stream:
        tracks = list(csv.DictReader(stream))
    audit = {}
    for j, (*_, lift) in enumerate(MARKS):
        rows = [r for r in tracks if int(r["bird"]) == j]
        assert [int(r["tick"]) for r in rows] == list(range(len(rows)))
        boxes = np.array(
            [[int(r[k]) for k in ("left", "top", "right", "bottom")] for r in rows]
        )
        x, y, r, b = boxes.T
        assert (r[:lift] > 0).all() and (x[:lift] < 1920).all()
        assert r[-1] < 0 or b[-1] < 0, (j, "still in frame", boxes[-1])
        for q, row in enumerate(rows):
            name, i, _ = action(j, q)
            assert row["take"] == name and int(row["index"]) == i
            if q and name == rows[q - 1]["take"]:
                assert i == int(rows[q - 1]["index"]) + 1
        # V7b rail envelope. This is a conservative 2D check of the path.
        if j != 3:
            above = b < 582 - 0.061 * r - 8
            first = int(np.flatnonzero(above)[0])
            assert above[first:].all() and x[first] > 400, (j, first, boxes[first])
        else:
            assert r[lift:].max() < 1840 and r[y < 165].max() < 1710, (
                r[lift:].max(),
                r[y < 165].max(),
            )
            first = None
        audit[j] = {
            "takes": list(dict.fromkeys(row["take"] for row in rows)),
            "lift": lift,
            "clear_rail": first,
            "last_in_view": int(np.flatnonzero((r > 0) & (b > 0))[-1]),
        }
    Path("v18/geometry.json").write_text(json.dumps(audit, indent=2))
    print(audit)


if __name__ == "__main__":
    check()
