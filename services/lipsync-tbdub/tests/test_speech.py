import numpy as np
import pytest
import torch
from app.speech import export


def test_union_mask_and_native_tracking(tmp_path):
    corrected = torch.full((2, 3, 128, 128), 130, dtype=torch.uint8)
    labels = torch.ones(2, 128, 128, dtype=torch.uint8)
    labels[:, 25:40] = 4
    lips = torch.zeros_like(labels, dtype=torch.bool)
    lips[:, 65:80, 40:88] = True
    out = tmp_path / "core.speech.npz"
    export(out, corrected, lips, labels, [(100, 60, 128), (120, 66, 128)], 437)
    with np.load(out, allow_pickle=False) as d:
        assert int(d["start"]) == 437
        assert np.array_equal(d["rectangles"][1] - d["rectangles"][0], [20, 6, 0, 0])
        x, y, w, _h = d["rectangles"][0]
        assert y > 100 and w < 128
        assert (d["0"][3, 125 - y : 140 - y, 140 - x : 188 - x] == 255).all()
        assert (d["0"][:3] == 130).all()
    with pytest.raises(ValueError, match="landmarks"):
        export(out, corrected, lips & False, labels, [(100, 60, 128)], 0)
