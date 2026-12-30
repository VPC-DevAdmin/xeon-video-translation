"""Kawaguchi V5. Inputs are linear BGR except raw (display) and masks."""
import torch
import torch.nn.functional as F

from passes import Passes, ramp


class Refinements(Passes):
    def __init__(self, x, y, blur, luma, encode):
        super().__init__(x, y, blur, luma, encode)
        self.x = x[None, None]

    def focus(self, plate):
        # Retain the V4C weight maps. Only the far kernel changes.
        return (self.blur(plate, .8) * self.near + self.blur(plate, 1.6) * self.far
                + self.blur(plate, 1.35) * (1 - self.near - self.far))

    def light(self, f, face, features, skin, normal, alpha):
        # Broad exposure fields follow the tracked face. All original high
        # frequency information stays in f. No resampling or face synthesis.
        left = (face[33] + face[133]) / 2
        right = (face[263] + face[362]) / 2
        mid = (left + right) / 2
        width = float(face[454, 0] - face[234, 0])
        if not 100 < width < 260:
            raise ValueError("Check the C85 face track")
        def ellipse(center, rx, ry):
            dx = (self.x - float(center[0])) / (rx * width)
            dy = (self.y - float(center[1])) / (ry * width)
            return torch.exp(-.5 * (dx.square() + dy.square()))

        sockets = (ellipse(left, .17, .135) + ellipse(right, .17, .135)).clamp_max(1)
        forehead = ellipse(.84 * face[10] + .16 * mid, .28, .13)
        y = self.blur(self.luma(f), 10)
        shadow = 1 - ramp(y, .10, .31)
        bright = ramp(y, .225, .42)
        protect = torch.maximum(features, self.blur(features, 3))
        stops = (.32 * sockets * shadow - .19 * forehead * bright) * skin * (1 - protect)
        # Soft sky fill on dark, upward-facing knit. Avoid cyan straps and badge.
        b, g, r = self.encode(f).split(1, dim=1)
        fabric = ramp(self.y, 495, 570) * (1 - skin) * (1 - ramp(g, .21, .32))
        fabric *= ramp(b-r, .012, .057) * (1 - ramp(b, .28, .42)) * alpha
        up = self.blur(normal[:, 1:2], 10).clamp(0, 1)
        shoulder = 1 - ramp(self.y, 570, 810)
        outboard = ramp((self.x - float(mid[0])).abs(), 85, 175)
        stops += self.blur(fabric, 4) * outboard * (.065 + .15 * up + .13 * shoulder) * fabric
        return f * torch.exp2(stops)

    def despill(self, f, a, skin, face):
        # Estimate local navy chroma inside each sleeve. Work in display
        # space for the blue excess and conserve linear luma on correction.
        b, g, r = self.encode(f).split(1, dim=1)
        x = (self.x - float(face[1, 0])).abs()
        sleeve = ramp(x, 185, 239) * ramp(self.y, 540, 635) * (1 - ramp(self.y, 900, 990))
        knit = ramp(b-r, .02, .055) * (1 - ramp(g, .20, .29)) * (1 - ramp(b, .31, .46))
        valid = sleeve * knit * (1 - skin) * ramp(a, .70, .98)
        # Pool to quarter resolution before estimating distances and means.
        small = F.avg_pool2d(a, 4)
        def inside(radius):
            return -F.max_pool2d(-small, 2*radius+1, 1, radius)
        def full(z):
            return F.interpolate(z, size=a.shape[-2:], mode='bilinear', align_corners=False)
        interior = ramp(inside(8), .90, .99)
        band = interior * (1 - ramp(inside(16), .1, .9))
        excess = b - (g+r)*.5
        weighted = F.avg_pool2d(torch.cat([excess * valid, valid], dim=1), 4)
        num, den = self.blur(weighted * band, 8).split(1, dim=1)
        ref = full(num / den.clamp_min(.001)).clamp(.045, .115)
        confidence = full(ramp(den, .015, .09))
        edge = 1 - full(self.blur(interior, 2.5))
        amount = (self.blur(excess, 2.5) - ref - .003).clamp(0, .045)
        delta = .88 * amount * valid * confidence * edge
        corrected = torch.cat([(b-delta).clamp_min(0).pow(2.2), f[:, 1:]], dim=1)
        corrected *= self.luma(f) / self.luma(corrected).clamp_min(1e-6)
        return torch.where(delta > 0, corrected, f)

    def render(self, plate, raw, fg, alpha, normals, skin, light_w, features,
               hair, wrap, grain, amp, face):
        bg = self.focus(plate)
        gain = self.illumination(plate, normals, skin, light_w, features, fg)
        clean, a = self.refine(raw, alpha, hair, fg, wrap, skin)
        def finish(f):
            o = self.encode(torch.lerp(bg, f, a))
            return o + grain * amp * (1 - (o.mean(1, keepdim=True) - .5).abs()) * (1 - skin)
        c85 = clean * gain
        yield 'A', finish(c85)
        lit = self.light(c85, face, features, skin, normals, a)
        yield 'B', finish(lit)
        yield 'C', finish(self.despill(lit, a, skin, face))
