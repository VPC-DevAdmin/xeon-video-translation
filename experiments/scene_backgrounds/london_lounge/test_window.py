"""Check the registered plate before the camera pass."""

from pathlib import Path

import cv2 as cv
import numpy as np
from window import View


def test_motion_and_occlusion():
    plate = View(cv.imread(str(Path(__file__).with_name("lounge.png"))))
    a = plate.draw(0)
    b = plate.draw(5.4)
    change = np.max(cv.absdiff(a, b), axis=2)
    assert not change[:537].any()
    assert not change[:, 750:].any()
    assert not change[620:864, :228].any()
    assert not change[701:819, 116:305].any()
    assert not change[537:553, 276:340].any()
    assert not change[537:553, 501:561].any()
    assert change[537:553, 65:738].max() > 10
    assert change[609:840, 382:684].max() > 3
    assert np.array_equal(plate.draw(0), a)


def test_lived_in_window():
    view = View(cv.imread(str(Path(__file__).with_name("lounge_d.png"))), lived_in=True)
    # Only a small part of the reflected shade is visible above and to its right.
    ys, xs = np.nonzero(view.reflection.max(2) > 1)
    assert xs.min() > 110 and xs.max() < 280
    assert ys.min() + 585 > 602 and ys.max() + 585 < 735
    assert 8 < view.reflection.max() < 24
    frames = np.stack([view.draw(t) for t in (0, 0.4, 1.1, 3.5, 6, 12, 14.96)])
    change = np.ptp(frames, axis=0)
    for static in [
        change[:530],
        change[:, 750:],
        change[630:720, 100:215],
        change[754:827, 211:250],
        change[810:827, 274:397],
        change[795:851, 62:130],
        change[542:553, 276:340],
        change[542:553, 502:560],
        change[586:593, 268:336],
    ]:
        assert static.max() == 0
    for moving in [
        change[600:613, 69:153],
        change[594:600, 590:706],
        change[744:785, 169:199],
        change[717:789, 266:368],
        change[704:844, 438:680],
    ]:
        assert moving.mean() > 2
    assert change[538:553, 70:265].max() > 60
    assert np.array_equal(view.draw(0), frames[0])


def test_recess_contains_view_and_preserves_presenter_wall():
    from jamb import PANE_BOTTOM, PANE_RIGHT

    src = cv.imread(str(Path(__file__).with_name("lounge_d.png")))
    old = View(src, optics=True)
    new = View(src, recessed=True)
    glass = new.optics.glass[:, :, 0]
    assert not glass[PANE_BOTTOM:].any()
    assert not glass[:, PANE_RIGHT:].any()
    assert not glass[630:718, 105:213].any()
    assert not glass[755:780, 212:248].any()
    assert not new.water[PANE_BOTTOM - 585 :].any()
    assert not new.water[:, PANE_RIGHT:].any()
    assert new.depth[805, 600] < new.depth[730, 600]
    assert new.depth[508, 742] < new.depth[508, 701]
    for t in (0, 3.4, 11.7):
        assert np.array_equal(old.draw(t)[:, 900:], new.draw(t)[:, 900:])
    a, b = new.draw(0.48), new.draw(9.12)
    diff = cv.absdiff(a, b).max(2)
    assert diff[700:758, 440:690].mean() > 2
    assert diff[803:830, 535:700].max() <= 1
    assert diff[537:553, 724:740].max() < 4
    assert diff[537:553, 85:270].max() > 15


def test_j_reflected_shade_geometry_and_light():
    src = cv.imread(str(Path(__file__).with_name("lounge_d.png")))
    optic = View(src, recessed=True).optics
    projected = optic.reflection(0, 0, 0, 0)
    brighter = optic.reflection(0, 0, 0.03, 0)
    light = (brighter - projected) * optic.glass
    # Image is higher and towards center, behind and to the right of lamp.
    assert light[626:681, 240:291, 0].mean() > 0.001
    assert not light[640:703, 125:211].any()
    # The broad glow can reach the sky, but its variation must stay below 0.02 code levels.
    assert np.abs(light[:480]).max() * 255 * 4.5 < 0.02
    assert not light[785:].any()
    assert np.allclose(optic.transmission + optic.reflectance, 1)


def test_practicals_match_glass_and_protect_exterior():
    src = cv.imread(str(Path(__file__).with_name("lounge_d.png")))
    control = View(src, recessed=True)
    shot = View(src, practicals=True)
    a, b = control.draw(4.2), shot.draw(4.2)
    for r in [
        np.s_[232:264, 1555:1601],
        np.s_[645:700, 137:196],
        np.s_[395:490, 1540:1610],
    ]:
        assert b[r].mean() > a[r].mean() + 25
    np.testing.assert_array_equal(shot.water, control.water)
    # The brighter wall reflects faintly over the unchanged sky.
    np.testing.assert_array_equal(shot.base[:450, :700], control.base[:450, :700])
    assert cv.absdiff(a[:450, :700], b[:450, :700]).mean() < 0.1
    assert np.max(cv.absdiff(a[:, 900:1310], b[:, 900:1310])) == 0
    projected = shot.optics.reflection(0, 0, 0, 0)
    diff = (projected - control.optics.reflection(0, 0, 0, 0)) * shot.optics.glass
    assert diff[632:677, 240:274, 0].mean() > 0.06
    assert not diff[630:711, 116:215].any()
    assert not diff[780:].any()
    assert not diff[:, 719:].any()
