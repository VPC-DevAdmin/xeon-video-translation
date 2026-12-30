"""Separate full-subject lighting diagnostic on top of A. No change to the V4C matte."""
import torch
import torch.nn.functional as F
from refinements import Refinements, ramp


class Balance(Refinements):
    def render(self, plate, raw, fg, alpha, normals, skin, light_w, features,
               hair, wrap, grain, amp, face):
        bg = self.focus(plate)
        gain = self.illumination(plate, normals, skin, light_w, features, fg)
        clean,a = self.refine(raw, alpha, hair, fg, wrap, skin)
        f=clean*gain
        # Use a broad field of light, including eye sockets, rather than
        # tracing individual facial features. Preserve texture and geometry.
        small = F.avg_pool2d(torch.cat([self.luma(f)*a,a,normals*a],1),4)
        field = F.interpolate(self.blur(small,6),size=a.shape[-2:],mode='bilinear',align_corners=False)
        lum = field[:,:1]/field[:,1:2].clamp_min(.02)
        n = F.normalize(field[:,2:],dim=1)
        up = n[:,1:2].clamp(0,1)
        sky, lake, lawn = self.probes.unbind()
        def chroma(c):
            return (c/self.luma(c).clamp_min(.01)-1).clamp(-.42,.42)
        # Use broad shadow fill over fabric, hair and face. The left sky is
        # brighter. Bias the diffuse key slightly towards that side.
        shadow = 1-ramp(lum,.016,.31)
        left = (-n[:,0:1]).clamp(0,1)
        cloth = (1-skin)*ramp(self.y,465,560)
        broad = self.blur(skin,12)
        stops = .04 + .39*shadow + .20*up + .15*left + .15*cloth
        stops -= broad*.32*ramp(lum,.20,.39)
        tint = 1 + (.45+.33*up)*chroma(sky) + .30*left*chroma(lake)
        tint += .12*(-n[:,1:2]).clamp(0,1)*chroma(lawn)
        # Attenuate yellow cast of indoor key without recoloring the face uniformly.
        cool = f.new_tensor([1.075,1.,.969]).view(1,3,1,1)
        tint *= 1+(cool-1)*broad
        tint /= self.luma(tint).clamp_min(.1)
        lit = f*torch.exp2(stops.clamp(-.18,.79))*tint
        o = self.encode(torch.lerp(bg,lit,a))
        yield 'X', o + grain*amp*(1-(o.mean(1,keepdim=True)-.5).abs())*(1-skin)
