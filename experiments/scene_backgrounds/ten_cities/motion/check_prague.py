"""Check rail coverage, weir registration and right-side motion in V5."""

import numpy as np

from fifth import Fifth


def check():
    city = Fifth("Prague")
    y, x = city.y, city.x
    lip = (city.d > 0) & (city.d < 10) & (x > 1140) & (x < 1420)
    assert np.min(city.water[lip]) > 0.98
    # The two coordinates must map to the same point on the angled spill.
    source_x = 256 + city.tx * 832 / 896
    source_y = 318 + city.ty * 208 / 224
    np.testing.assert_allclose(
        source_y, 437 + 0.049 * source_x + city.d, rtol=0, atol=0.0002
    )
    # Uniform motion must reach the upper aperture without crossing the iron.
    response = city.surface(np.ones_like(city.strip), 1.96)[:, :, 0]
    for box, visible in [
        ((1260, 559, 1340, 570), True),
        ((1290, 650, 1320, 686), True),
        ((1468, 580, 1571, 737), False),
        ((1250, 536, 1360, 546), False),
        ((1225, 578, 1355, 581), False),
    ]:
        l, t, r, b = box
        mask = (x >= l) & (x < r) & (y >= t) & (y < b)
        values = response[mask]
        err = abs(values - float(visible)).max()
        print(box, visible, "peak coverage error", round(float(err), 3))
        assert err < 0.08
    frames = np.stack([city.draw(n)[:, 1380:, 1] for n in range(235, 315, 4)])
    sd = frames.std(0)
    print("Temporal SD at weir, inside diamond and on stone")
    vals = [
        sd[a:b, l:r].mean()
        for a, b, l, r in [
            (574, 593, 30, 200),
            (727, 792, 90, 147),
            (733, 803, 348, 412),
        ]
    ]
    print(vals)
    assert vals[0] > 2 and vals[1] > 1 and vals[2] < 0.05


if __name__ == "__main__":
    check()
