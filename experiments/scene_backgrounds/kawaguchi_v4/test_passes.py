import unittest

import torch
import torch.nn.functional as F

from passes import Passes


def gaussian(x, sigma):
    r = int(sigma*3)
    v = torch.arange(-r, r+1).float()
    w = torch.softmax(-v.square()/(2*sigma*sigma), dim=0)
    k = w.expand(x.shape[1],1,1,-1)
    t = F.conv2d(F.pad(x,(r,r,r,r),mode='replicate'),k,groups=x.shape[1])
    return F.conv2d(t,k.transpose(2,3),groups=x.shape[1])


class TestPasses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        y,x=torch.meshgrid(torch.arange(1080.),torch.arange(1920.),indexing='ij')
        cls.fx = Passes(x,y,gaussian,lambda f:f.mean(1,keepdim=True),lambda f:f.clamp(0,1).pow(1/2.2))

    def test_depth(self):
        f=self.fx
        self.assertTrue(((f.near + f.far)<=1).all())
        self.assertGreater(f.far[0,0,455,800],f.far[0,0,670,600])
        self.assertGreater(f.near[0,0,970,260],f.near[0,0,440,600])
        flat=torch.full((1,1,1080,1920),.3)
        torch.testing.assert_close(f.focus(flat),flat)

    def test_full_frame(self):
        f=self.fx
        fg=torch.full((1,3,1080,1920),.25)
        plate=torch.full_like(fg,.55)
        raw=f.encode(fg)
        matte=torch.zeros_like(fg[:,:1])
        matte[:,:,:,900:1500]=1
        zero=torch.zeros_like(matte)
        features=zero.clone()
        features[:,:,320:420,1120:1300]=1
        passes=dict(f.render(plate,raw,fg,matte,torch.ones_like(fg),zero,zero,features,
                             zero,torch.zeros_like(fg),torch.zeros_like(fg),.016))
        self.assertEqual(list(passes),list('ABCD'))
        for img in passes.values():
            self.assertTrue(torch.isfinite(img).all())
        torch.testing.assert_close(passes['A'],f.encode(torch.lerp(plate,fg,matte)))
        for k in 'BC':
            torch.testing.assert_close(passes[k][:,:,360:380,1160:1240],raw[:,:,360:380,1160:1240])
            torch.testing.assert_close(passes[k][:,:,:,:800],passes['A'][:,:,:,:800])
        self.assertGreater(passes['B'][0,0,500,1100],passes['A'][0,0,500,1100])

    def test_source_edge(self):
        f=self.fx
        raw=torch.full((1,3,1080,1920),.12)
        raw[:,:1,:,:960]=.63
        matte=torch.zeros_like(raw[:,:1])
        matte[:,:,:,960:]=1
        a=gaussian(matte,1.7)
        fg=raw.pow(2.2)
        out,refined=f.refine(raw,a,torch.ones_like(a),fg,torch.zeros_like(fg),torch.zeros_like(a))
        self.assertLess((refined-matte).abs().mean(),(a-matte).abs().mean())
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(((refined>=0)&(refined<=1)).all())


if __name__=='__main__':
    unittest.main()
