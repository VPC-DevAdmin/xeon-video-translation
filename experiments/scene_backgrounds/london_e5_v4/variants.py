"""London E5 V4. Input and gain calculations use linear BGR, BCHW."""
import torch


def variants(p, clean, shaped, a, skin, features, hair, grain, amp, bg,
             nx, ny, nz, side, finish, face=None):
    g = p.blur
    # Apply a low-frequency light field. Protect fine features without a hard boundary.
    guard = 1 - .78 * g(features, 6).clamp(0, 1)
    skin = g(skin, 6).clamp(0, 1)
    fx = g(torch.lerp(side, nx, .38 + .42 * skin), 9)
    front = g(nz.clamp(0, 1), 9)
    # A: river on camera left. Reduce frontal light and favour left-facing planes.
    stops = (-.15 * front - .40 * fx + .055 * ny).clamp(-.40, .27)
    key = torch.exp2(stops * guard)
    original = clean * shaped
    yield 'A', finish(original * key, a)

    # B: use the smoothed wall sample from the V3 lighting pass.
    wall = p.probes[1]
    chroma = (wall / p.luma(wall).clamp_min(.001) - 1).clamp(-.55, .55)
    receive = ((.24 + .84 * fx - .15 * ny).clamp(0, 1)
               * guard * (1 - .44 * skin))
    bounce = 1 + receive * (.082 + .49 * chroma)
    yield 'B', finish(original * bounce, a)

    # C: both lights, finer hair coverage from the source matte, one optical
    # response on the composite, and continuous grain across the silhouette.
    rim = hair * (4 * a * (1 - a))
    matte = (a + .24 * rim * (a - g(a, 1.1))).clamp(0, 1)
    composite = torch.lerp(bg, original * key * bounce, matte)
    optics = torch.lerp(composite, g(composite, .84), .32)
    rgb = p.encode(optics)
    texture = grain * amp * (.75 - .22 * (p.luma(rgb) - .5).abs())
    yield 'C', rgb + texture
    if face is not None:
        # Keep the exact random draw. Taper at the tracked face boundary and
        # leave the source texture, hair, neck, hands and clothing untouched.
        coverage = g(face, 4).clamp(0, 1) * matte
        yield 'H', rgb + texture * (1 - .5 * coverage)
