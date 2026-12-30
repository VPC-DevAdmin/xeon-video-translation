"""Seine D keeps the shot, stone, boat animation and timing of C."""

import numpy as np
import pytest
from seine_c import LAMPS, Evening
from seine_d import Silver, lamp_energy


@pytest.fixture(scope="module")
def plates():
    return Evening(), Silver()


def test_water_gains_and_occlusions(plates):
    c, d = plates
    for attr in ("depth", "water", "cruise", "hull", "barge", "passage"):
        np.testing.assert_array_equal(getattr(c, attr), getattr(d, attr))
    delta = d.base - c.base
    assert not delta[206:][d.water[206:] == 0].any()
    assert delta[408:457, 302:429].mean() > 38
    assert delta[588:655, 182:204].mean() > 28
    assert delta[:62, 655:740].mean() > 15
    assert not delta[395:445, 1377:1450].any()
    # Rows 485–488 are the existing feathered waterline. It receives a
    # static color adjustment but must not inherit the wave displacement.
    assert not delta[489:539].any()
    assert np.max(abs(delta[485:489])) < 24
    for t in [0, 4.96, 6.08, 14.96]:
        frame = d.draw(t)
        assert np.array_equal(frame[485:539], d.base[485:539].round().astype("uint8"))


def test_lamp_output():
    energy = lamp_energy()
    assert energy.shape == (160, 1920, 3) and np.isfinite(energy).all()
    centers = np.array(
        [energy[round(y * 1080 / 941) - 160, round(x * 1920 / 1672)] for x, y in LAMPS]
    )
    assert np.ptp(centers[:, 0]) > 1.1
    assert np.ptp(centers[:, 2] / centers[:, 0]) > 0.1
    assert energy[-1].max() < 0.02 and energy[0].max() < 0.02


def test_bridge_traffic(plates):
    d = plates[1]

    def cars(t):
        f = d.base.copy()
        d.traffic.draw(f, t)
        return f - d.base

    for t in [0, 4, 8, 12, 14.92]:
        change = cars(t)
        assert not change[:227].any() and not change[264:].any()
        assert not change[:, 605:626].any()
        assert not change[:, 1332:1348].any()
        assert change.max() > 155
        assert abs(change - cars(t + 0.04)).max() > 12
    np.testing.assert_array_equal(cars(7.04), cars(7.04))
