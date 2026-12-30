"""Source-first lounge, using the original E5 English track and V25 face controls."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from cheek import support
from integration import (
    F_KERNEL,
    F_OFFSET,
    F_SHADOW_EV,
    G_KERNEL,
    G_OFFSET,
    G_OPACITY,
    I_OFFSET,
    I_SCALE,
    I_SHADOW_EV,
    M_SHADOW_GAIN,
    PROJECTION_SCALE,
    lamp_return,
    mixed_light,
    move,
    shadow_transmission,
    wall_shadow,
)
from treatment import COUNT, SOURCE, START, London, Session, blur, digest, direct
from v25 import London25


class Lounge(London25):
    def configure_room(self):
        self.cut = "ABC"
        # V23 presenter controls and shared sensor. No exterior coverage,
        # cloud dimming, plate repairs, falling leaves or terrace geography.
        self.prepare("ABCE")
        self.flags = "AB"
        self.card = np.load("badge.npy")
        self.detail = torch.as_tensor(np.load("aligned.npy"), device=self.device)
        self.mask = torch.as_tensor(support(), device=self.device)

    def frame(self, *args):
        return London.frame(self, *args)

    def light(self, rgb, alpha, bg, *args):
        fg = super().light(rgb, alpha, bg, *args)
        if not self.warm:
            return fg
        # Neutral key plus gentle room-side bounce. The cool glass is on the
        # left. Retain a cooler fill on that side and protect saturated blues.
        r, _g, b = fg.split(1)
        side = ((self.columns - 600) / 640).clamp(0, 1)
        weight = (0.44 + 0.56 * side) * (1 - 0.78 * ((b - r) / 0.17).clamp(0, 1))
        return fg * torch.cat(
            [1 + 0.145 * weight, 1 + 0.006 * weight, 1 - 0.184 * weight]
        )

    def focus_background(self, bg):
        # Mild extra softness in the distance. No E5 paving, haze or sky masks.
        near = blur(blur(bg, 3), 5)
        far = blur(near, 5)
        return torch.lerp(near, far, self.depth)


class IntegratedLounge(Lounge):
    optics = False
    offset = (-42, 36)
    kernel = 9
    shadow_ev = -0.62
    shadow_opacity = None
    shadow_gain = 1.0
    projection_scale = PROJECTION_SCALE

    def light(self, rgb, alpha, bg, *args):
        self.shadow = wall_shadow(
            alpha,
            self.p,
            self.shape,
            offset=self.offset,
            kernel=self.kernel,
            projection_scale=self.projection_scale,
        )
        fg = super().light(rgb, alpha, bg, *args)
        gain = 1.0
        if self.optics:
            from optics import practicals

            gain += practicals((self.frame_id - START) / 25)[1]
        return lamp_return(fg, alpha, *self.coords(), gain=gain)

    def focus_background(self, bg):
        transmission = shadow_transmission(
            self.shadow, self.shadow_ev, self.shadow_opacity, gain=self.shadow_gain
        )
        return super().focus_background(bg * transmission)

    def expose_frame(self, composite, index):
        return move(composite, (index - START) / 25)


class PracticalLounge(IntegratedLounge):
    def light(self, rgb, alpha, bg, *args):
        from optics import practicals

        fg = super().light(rgb, alpha, bg, *args)
        gain = 1 + practicals((self.frame_id - START) / 25)[1]
        return mixed_light(fg, *self.coords(), gain=gain)

    def focus_background(self, bg):
        base = super().focus_background(bg)
        # Only the clear pane has a depth above 0.4. Feather the transition
        # inside it so the extra defocus cannot soften the lamp or casing.
        far = ((self.depth - 0.42) / 0.55).clamp(0, 1)
        return torch.lerp(base, blur(base, 7), far)

    def finish_noise(self, noise, layer_alpha, x, y):
        # Share one signal-dependent field across the entire camera frame.
        # Undo the legacy foreground attenuation without a second noise pass.
        gain = torch.ones_like(noise[:1])
        h, w = layer_alpha.shape[-2:]
        gain[:, y : y + h, x : x + w] -= 0.32 * self.p.shot_calibration * layer_alpha
        return noise / gain


def render(
    warm=False,
    integrated=False,
    lived_in=False,
    optics=False,
    right_shadow=False,
    soft_shadow=False,
    original_height=False,
    half_f_shadow=False,
    recessed=False,
    practicals=False,
    stronger_shadow=False,
):
    practicals = practicals or stronger_shadow
    recessed = recessed or practicals
    half_f_shadow = half_f_shadow or recessed
    soft_shadow = soft_shadow or original_height
    if soft_shadow and half_f_shadow:
        raise ValueError("Choose either the G/H soft shadow or the half-F shadow")
    right_shadow = right_shadow or soft_shadow or half_f_shadow
    optics = optics or right_shadow
    lived_in = lived_in or optics
    integrated = integrated or lived_in
    warm = warm or integrated
    label = "LoungeC" if integrated else ("LoungeB" if warm else "Lounge")
    room = "LoungeC" if integrated else "Lounge"
    if lived_in:
        room = label = "LoungeE" if optics else "LoungeD"
    if right_shadow:
        # Reuse E's lossless moving plate, depth map and unchanged profile.
        label = "LoungeG" if soft_shadow else "LoungeF"
        if original_height:
            label = "LoungeH"
        if half_f_shadow:
            label = "LoungeI"
    if recessed:
        room = label = "LoungeL" if practicals else "LoungeJ"
    if stronger_shadow:
        label = "LoungeM"
    ref = json.loads(Path("../london-e5-v25/V25.scene.json").read_text())
    assert ref["profile"]["scale"] == 0.85 and COUNT == 375
    assert digest("cache/audit.json") == ref["restoration"]["audit_sha256"]
    assert digest("aligned.npy") == ref["trial"]["detail"]
    profile = dict(
        ref["profile"],
        exposure=-0.16,
        key=0.19,
        overhead=0.09,
        daylight_balance=0.15,
        sky_light=0,
        bounce=0.21,
        material_light=0.23,
        plate_detail=0,
        face_light=0.73,
    )
    if practicals:
        profile["grain"] = 1.61
    settings = Path(room) / "scene.json"
    if stronger_shadow or (right_shadow and not recessed):
        assert json.loads(settings.read_text()) == profile, f"Rebuild {room} first"
    else:
        settings.write_text(json.dumps(profile, indent=2))
    scene = Session(
        Path("."),
        room,
        SOURCE,
        "cuda",
        start=START,
        finish_class=PracticalLounge
        if practicals
        else IntegratedLounge
        if integrated
        else Lounge,
    )
    scene.finish.configure_room()
    scene.finish.warm = warm
    if stronger_shadow:
        scene.finish.shadow_gain = M_SHADOW_GAIN
    if optics:
        scene.finish.optics = True
        scene.finish.offset = (-98, 63)
        scene.finish.kernel = 11
        scene.finish.shadow_ev = -1.15
    if soft_shadow:
        scene.finish.offset = F_OFFSET if original_height else G_OFFSET
        scene.finish.kernel = G_KERNEL
        scene.finish.shadow_opacity = G_OPACITY
        scene.finish.shadow_ev = math.log2(1 - G_OPACITY)
    elif right_shadow:
        scene.finish.offset = I_OFFSET if half_f_shadow else F_OFFSET
        scene.finish.kernel = F_KERNEL
        scene.finish.shadow_ev = I_SHADOW_EV if half_f_shadow else F_SHADOW_EV
        if half_f_shadow:
            scene.finish.projection_scale = I_SCALE
    with scene:
        scene.render(Path(label + ".mp4"), START, START + COUNT, output_writer=direct)
    for field in ("analysis", "detail", "start", "windows"):
        assert scene.audit[field] == ref[field]
    scene.audit.update(
        room_bounce=warm,
        restoration=ref["restoration"],
        plate_source=digest("lounge_d.png" if lived_in else "lounge.png"),
        aligned_sha256=digest("aligned.npy"),
        badge_sha256=digest("badge.npy"),
        motion=["river highlights", "deck lights"],
    )
    if integrated:
        scene.audit["motion"].append("shared camera float and push")
        scene.audit["integration"] = {
            "shadow_ev": scene.finish.shadow_ev,
            "offset": list(scene.finish.offset),
            "lamp_return": True,
            "full_river": True,
            "flags_removed": True,
        }
    if lived_in:
        scene.audit["integration"].update(
            shade_scale=0.944,
            shade_return=0.042,
            deck_gain=[1.32, 1.55],
            water="dispersed ripples",
        )
    if optics:
        scene.audit["integration"].update(
            shade_scale=0.886,
            shade_return=0.097,
            shadow_kernel=scene.finish.kernel,
            parallax=0.82,
        )
        scene.audit["motion"].extend(["independent practicals", "window parallax"])
    if soft_shadow:
        scene.audit["integration"].update(
            shadow_opacity=G_OPACITY, shadow_curve="linear key removal"
        )
    if half_f_shadow:
        scene.audit["integration"]["projection_scale"] = I_SCALE
    if recessed:
        from jamb import LAMP_SCALE, PANE_BOTTOM, PANE_RIGHT, RETURN, SECONDARY

        scene.audit["joinery_source"] = digest("joinery_j.png")
        scene.audit["integration"].update(
            shade_scale=LAMP_SCALE,
            shade_return=RETURN,
            secondary_fraction=SECONDARY,
            glass_corner=[PANE_RIGHT, PANE_BOTTOM],
        )
    if practicals:
        from practical_light import SHADE_RADIANCE

        scene.audit["flush_trim_source"] = digest("joinery_k.png")
        scene.audit["integration"].update(
            shade_radiance=SHADE_RADIANCE,
            mixed_light=True,
            window_blur_kernel=7,
            shared_noise=True,
        )
    if stronger_shadow:
        scene.audit["integration"]["shadow_gain"] = scene.finish.shadow_gain
    Path(label + ".scene.json").write_text(json.dumps(scene.audit, indent=2))


if __name__ == "__main__":
    render(
        "--warm" in sys.argv,
        "--integrated" in sys.argv,
        "--lived-in" in sys.argv,
        "--optics" in sys.argv,
        "--right-shadow" in sys.argv,
        "--soft-shadow" in sys.argv,
        "--soft-original-height" in sys.argv,
        "--half-f-shadow" in sys.argv,
        "--recessed" in sys.argv,
        "--practicals" in sys.argv,
        "--stronger-shadow" in sys.argv,
    )
