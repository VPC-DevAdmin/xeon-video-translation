from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch
from integration import camera, lamp_return, wall_shadow
from window import View


def test_wall_receives_sway_without_shadow_in_glass():
    profile = SimpleNamespace(x=550, y=162, scale=0.85)
    alpha = torch.zeros((1, 1080, 1920))
    alpha[:, 270:480, 820:1030] = 1
    a = wall_shadow(alpha, profile, (1080, 1920))
    b = wall_shadow(alpha.roll(24, 2), profile, (1080, 1920))
    assert not a[:, :, :870].any()

    def centroid(m):
        yy, xx = torch.meshgrid(torch.arange(1080), torch.arange(1920), indexing="ij")
        return float((m * xx).sum() / m.sum()), float((m * yy).sum() / m.sum())

    x, y = centroid(a)
    assert x < 550 + 0.85 * 925 - 30 and y > 162 + 0.85 * 375 + 25
    assert 19 < centroid(b)[0] - x < 23


def test_sconce_faces_right():
    fg = torch.full((3, 400, 480), 0.11)
    alpha = torch.zeros_like(fg[:1])
    alpha[:, 60:340, 91:320] = 1
    out = lamp_return(
        fg, alpha, torch.arange(480)[None, None, :], torch.arange(400)[None, :, None]
    )
    assert torch.equal(out[:, :, :230], fg[:, :, :230])
    assert torch.equal(out[:, :, 320:], fg[:, :, 320:])
    assert out[0, 270, 305] > out[1, 270, 305] > out[2, 270, 305] > 0.11


def test_camera_bounds():
    zoom, dx, dy = np.array([camera(i / 25) for i in range(375)]).T
    assert 2 < np.ptp(dx) < 4 and 2 < np.ptp(dy) < 4
    assert np.all(np.diff(zoom) > 0)
    assert np.all((zoom - 1) * 540 > abs(dy) + 1)
    assert np.all((zoom - 1) * 960 > abs(dx) + 1)


def test_river_and_flags():
    im = cv.imread(str(Path(__file__).with_name("lounge.png")))
    view = View(im, full_river=True)
    frames = np.stack([view.draw(t) for t in [0, 0.32, 1.1, 2.8, 4.2, 7.4]])
    v = frames.std(0).mean(2)
    for area in [
        v[598:609, 62:176],
        v[592:595, 595:730],
        v[755:785, 169:195],
        v[713:772, 320:370],
        v[780:825, 432:674],
    ]:
        assert area.mean() > 0.4
    for area in [
        v[640:700, 110:218],
        v[755:780, 242:273],
        v[809:840, 263:351],
        v[:, 750:],
        v[:530, :],
        v[586:593, 268:336],
    ]:
        assert area.max() == 0
    for u in [395, 443]:
        sky = frames[0, 419:434, u - 6 : u + 4].astype("f")
        assert abs(np.diff(sky, axis=1)).max() <= 2


def test_e_shadow_placement():
    profile = SimpleNamespace(x=550, y=162, scale=0.85)
    alpha = torch.zeros((1, 1080, 1920))
    alpha[:, 109:350, 805:1030] = 1
    d = wall_shadow(alpha, profile, (1080, 1920))
    e = wall_shadow(alpha, profile, (1080, 1920), offset=(-98, 63), kernel=11)
    assert e[:, 380:435, 1160:1190].mean() > d[:, 380:435, 1160:1190].mean() + 0.3
    assert not e[:, :, :875].any() and not e[:, :, 1775:].any()


def test_e_practicals_and_glass():
    from optics import practicals

    signals = np.array([practicals(i / 25) for i in range(375)])
    assert abs(signals).max() <= 0.03
    assert np.max(abs(np.diff(signals, axis=0))) < 0.004
    assert abs(np.corrcoef(signals.T)[0, 1]) < 0.8
    view = View(cv.imread(str(Path(__file__).with_name("lounge_d.png"))), optics=True)
    glass = view.optics
    assert glass.travel[430, 300] == 1
    assert not glass.glass[:, 20:50].any()
    assert not glass.glass[645:710, 105:220].any()
    assert not glass.glass[756:779, 210:249].any()
    assert not glass.glass[810:830, 285:390].any()
    assert glass.glass[663, 265] == 1
    a, b = view.draw(0), view.draw(12)
    assert np.array_equal(a, view.draw(0))
    assert np.array_equal(a[100:400, 800:1000], b[100:400, 800:1000])
    assert abs(a[388:474, 275:323].astype(float) - b[388:474, 275:323]).mean() > 1


def test_f_shadow_follows_head_and_clears_sconce():
    from integration import F_KERNEL, F_OFFSET, F_SHADOW_EV

    profile = SimpleNamespace(x=550, y=162, scale=0.85)
    alpha = torch.zeros((1, 1080, 1920))
    alpha[:, 108:346, 805:1030] = 1

    def cast(a):
        return wall_shadow(a, profile, (1080, 1920), offset=F_OFFSET, kernel=F_KERNEL)[
            0
        ]

    projected = cast(alpha)
    assert projected[395, 1488] > 0.7
    assert not projected[:, :1200].any()
    assert 0.32 < float(torch.exp2(F_SHADOW_EV * projected[411, 1400])) < 0.35
    # Follow current-frame movement. Thresholds are in native output pixels.
    right = cast(alpha.roll(24, 2))
    edge = lambda row: int((row > 0.5).nonzero()[-1].item())
    assert 18 <= edge(right[410]) - edge(projected[410]) <= 23
    assert (
        49
        <= int(((projected[410, 1400:] > 0.1) & (projected[410, 1400:] < 0.9)).sum())
        <= 57
    )
    # Keep the fixture clear, including for a deliberately oversized matte.
    wood = cast(torch.ones_like(alpha))
    assert not wood[230:410, 1776:1888].any()
    assert not wood[:, :875].any()
    assert wood[850, 1790] > 0.8


def test_g_projection_and_linear_light():
    from integration import (
        F_KERNEL,
        F_OFFSET,
        G_KERNEL,
        G_OFFSET,
        G_OPACITY,
        shadow_transmission,
    )

    profile = SimpleNamespace(x=550, y=162, scale=0.85)
    alpha = torch.zeros((1, 1080, 1920))
    alpha[:, 108:430, 805:1030] = 1

    def cast(offset, kernel):
        return wall_shadow(alpha, profile, (1080, 1920), offset=offset, kernel=kernel)[
            0
        ]

    f = cast(F_OFFSET, F_KERNEL)
    g = cast(G_OFFSET, G_KERNEL)

    def top(m):
        return int((m[:, 1400] > 0.5).nonzero()[0].item())

    assert 68 <= top(g) - top(f) <= 72
    assert G_OFFSET[0] == F_OFFSET[0]
    row = g[505, 1400:]
    assert 95 <= int(((row > 0.1) & (row < 0.9)).sum()) <= 105
    assert not g[:, :875].any() and not g[230:410, 1776:1888].any()
    values = shadow_transmission(torch.tensor([0.0, 0.5, 1.0]), None, G_OPACITY)
    torch.testing.assert_close(values, torch.tensor([1.0, 0.835, 0.67]))


def test_i_halves_f_projection_and_stops_without_widening_the_edge():
    from integration import (
        F_KERNEL,
        F_OFFSET,
        F_SHADOW_EV,
        I_OFFSET,
        I_SCALE,
        I_SHADOW_EV,
        shadow_transmission,
    )

    profile = SimpleNamespace(x=550, y=162, scale=0.85)
    alpha = torch.zeros((1, 1080, 1920))
    alpha[:, 108:430, 805:1030] = 1

    def cast(offset, scale):
        return wall_shadow(
            alpha,
            profile,
            (1080, 1920),
            offset=offset,
            kernel=F_KERNEL,
            projection_scale=scale,
        )[0]

    base = cast((0, 0), 1.0)
    f = cast(F_OFFSET, 1.035)
    i = cast(I_OFFSET, I_SCALE)

    def edges(mask):
        top = int((mask[:, 1370] > 0.5).nonzero()[0].item())
        side = int((mask[412] > 0.5).nonzero()[-1].item())
        return np.array([top, side])

    np.testing.assert_allclose(edges(i), (edges(base) + edges(f)) / 2, atol=1)
    row = i[412, 1390:]
    assert 49 <= int(((row > 0.1) & (row < 0.9)).sum()) <= 57
    cover = torch.linspace(0, 1, 33)
    torch.testing.assert_close(
        shadow_transmission(cover, I_SHADOW_EV) ** 2,
        shadow_transmission(cover, F_SHADOW_EV),
    )
    assert i[412, 1438] > 0.8 and i[412, 1500] < 0.1


def test_mixed_light_material_protection():
    from integration import mixed_light

    fg = torch.tensor(
        [
            [0.4, 0.36, 0.38],
            [0.12, 0.56, 0.72],
            [0.49, 0.21, 0.13],
            [0.014, 0.015, 0.023],
            [0.014, 0.015, 0.023],
        ]
    ).T[:, None, :]
    x = torch.tensor([180.0, 192.0, 210.0, 0.0, 550.0])[None, None, :]
    lit = mixed_light(fg, x, torch.full_like(x, 510.0))
    assert lit[0, 0, 0] > fg[0, 0, 0] and lit[2, 0, 0] < fg[2, 0, 0]
    torch.testing.assert_close(lit[:, :, 1:4], fg[:, :, 1:4])
    assert lit[0, 0, 4] > fg[0, 0, 4] and lit[2, 0, 4] < fg[2, 0, 4]
    torch.testing.assert_close(mixed_light(fg, x, torch.full_like(x, 225.0)), fg)


def test_light_cyan_strap_stays_blue():
    from integration import mixed_light

    fg = torch.tensor([0.44, 0.63, 0.75])[:, None, None]
    lit = mixed_light(fg, torch.tensor(181.0), torch.tensor(525.0))
    assert lit[0, 0, 0] < 0.46 and lit[2, 0, 0] > 0.73


def test_m_preserves_l_shadow_shape_and_increases_light_loss():
    from integration import I_SHADOW_EV, M_SHADOW_GAIN, shadow_transmission

    coverage = torch.linspace(0, 1, 257)
    control = shadow_transmission(coverage, I_SHADOW_EV)
    stronger = shadow_transmission(coverage, I_SHADOW_EV, gain=M_SHADOW_GAIN)
    torch.testing.assert_close(1 - stronger, 1.25 * (1 - control))
    assert stronger[0] == 1 and stronger[-1] > 0
    assert torch.all(stronger[1:] < stronger[:-1])
