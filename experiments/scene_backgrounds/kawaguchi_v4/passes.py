"""Cumulative Kawaguchi experiments. BCHW linear BGR unless specified."""
import torch
import torch.nn.functional as F


def ramp(x, low, high):
    u = ((x - low) / (high - low)).clamp(0, 1)
    return u.square() * (3 - 2 * u)


class Passes:
    def __init__(self, x, y, blur, luma, encode):
        if x.shape != (1080, 1920):
            raise ValueError("The layer boundaries are for the locked 1080p V3 plate")
        self.blur, self.luma, self.encode = blur, luma, encode
        # Scene depth proxy. Sloping near bank, reed bed on left, pine at upper left.
        # Sigma in output pixels. Use continuous weights to avoid strips or focus pumping.
        bank = ramp(y - 0.133 * x, 602, 770)
        reeds = (1 - ramp(x, 870, 1110)) * ramp(y, 490, 572)
        pine = (1 - ramp(x, 365, 505)) * (1 - ramp(y, 340, 454))
        distance = 1.0 - ramp(y, 468, 890)
        sigma = 1.14 + 0.93 * distance - 0.34 * bank
        sigma = torch.lerp(sigma, torch.full_like(y, 1.21), reeds * (1 - bank))
        sigma = torch.lerp(sigma, torch.full_like(y, 1.06), pine)
        self.near = ((1.35 - sigma) / 0.55).clamp(0, 1)[None, None]
        self.far = ((sigma - 1.35) / 0.72).clamp(0, 1)[None, None]
        self.y = y[None, None]
        self.probes = None

    def focus(self, plate):
        g = self.blur
        return (g(plate, .80) * self.near + g(plate, 2.07) * self.far
                + g(plate, 1.35) * (1 - self.near - self.far))

    def illumination(self, plate, normals, skin, light_w, features, fg):
        # Sample outside the boat, ducks, pine and skyline. Smooth across time.
        regions = (plate[:, :, 48:238, 620:1620], plate[:, :, 548:756, 1700:1890],
                   plate[:, :, 920:1050, 510:830])
        samples = torch.stack([p.mean((2, 3), keepdim=True) for p in regions])
        self.probes = samples if self.probes is None else torch.lerp(self.probes, samples, .025)
        sky, lake, lawn = self.probes.unbind()
        n = F.normalize(self.blur(normals, 9), dim=1)
        x, y, z = n.split(1, dim=1)
        up = (.42 + .58 * y - .14 * x).clamp(0, 1)
        side = (1 - z.clamp(0, 1)).square()
        down = (-y).clamp(0, 1)
        def chroma(c):
            return (c / self.luma(c).clamp_min(.01) - 1).clamp(-.45, .45)
        tint = .56 * up * chroma(sky) + .32 * side * chroma(lake) + .13 * down * chroma(lawn)
        # Broad open-sky key and reflected fill. Retain V3 highlight suppression.
        sockets = (1 - ramp(self.blur(self.luma(fg), 12), .06, .30)) * light_w
        stops = .19 * up + .12 * side + .08 * down + .16 * sockets
        protect = self.blur(features, 2).clamp(0, 1)
        weight = (1 - protect) * (1 - .28 * skin)
        return 1 + weight * ((1 + tint) * torch.exp2(stops.clamp(0, .30)) - 1)

    def refine(self, raw, alpha, hair, fg, wrap, skin):
        # V3 alpha is already time filtered. Project blue-screen transition
        # pixels onto locally sampled inside/outside colours, only near its edge.
        g = self.blur
        inside = (alpha > .98).float()
        outside = (alpha < .02).float()
        wi, wo = g(inside, 4), g(outside, 4)
        ci = g(raw * inside, 4) / wi.clamp_min(.001)
        co = g(raw * outside, 4) / wo.clamp_min(.001)
        axis = ci - co
        power = axis.square().sum(1, keepdim=True)
        opacity = (((raw - co) * axis).sum(1, keepdim=True) / power.clamp_min(.001)).clamp(0, 1)
        valid = ramp(torch.minimum(wi, wo), .045, .18) * ramp(power, .012, .08)
        valid *= ramp(co[:, :1] - co[:, 2:], .10, .32)
        mix = valid * (.42 + .40 * hair) * (1 - .85 * skin)
        a = alpha + mix * (opacity - alpha).clamp(-.48, .48)
        # Reduce the old bright outline and remove excess blue on dark outer
        # knit. Retain the navy base colour, badge, skin and cyan lanyard.
        f = (fg - wrap * (.46 + .34 * hair) * (1 - skin)).clamp_min(0)
        b, green, r = self.encode(f).split(1, dim=1)
        knit = (1 - ramp(green, .22, .33)) * ramp(self.y, 480, 590)
        edge = (1 - g(alpha, 16)).mul(2.8).clamp(0, 1)
        spill = (b - (green + r) * .5 - .073).clamp(0, .13)
        clean = (b - .78 * spill * knit * edge * (1 - skin)).clamp(0, 1)
        return torch.cat((clean.pow(2.2), f[:, 1:]), dim=1), a.clamp(0, 1)

    def camera(self, composite, grain):
        # One mild optical response, tone curve and noise field on the entire image.
        x = self.encode(torch.lerp(composite, self.blur(composite, .65), .16))
        y = self.luma(x)
        toe = .008 * (1 - ramp(y, .0, .25))
        shoulder = .028 * ramp(y, .68, 1)
        return x + toe - shoulder + grain * (.009 + .003 * (1 - (2*y - 1).abs()))

    def render(self, plate, raw, fg, alpha, normals, skin, light_w, features,
               hair, wrap, grain, amp):
        bg = self.focus(plate)
        def finish(f, a):
            o = self.encode(torch.lerp(bg, f, a))
            return o + grain * amp * (1 - (o.mean(1, keepdim=True) - .5).abs()) * (1 - skin)
        yield 'A', finish(fg, alpha)
        gain = self.illumination(plate, normals, skin, light_w, features, fg)
        yield 'B', finish(fg * gain, alpha)
        clean, a = self.refine(raw, alpha, hair, fg, wrap, skin)
        yield 'C', finish(clean * gain, a)
        yield 'D', self.camera(torch.lerp(bg, clean * gain, a), grain)
