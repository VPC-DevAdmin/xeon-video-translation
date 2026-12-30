"""CPU checks. Run with the V4 code on PYTHONPATH."""
import unittest
import numpy as np
import torch

from passes import Passes
from test_passes import gaussian
from refinements import Refinements
from balance import Balance


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        y,x=torch.meshgrid(torch.arange(1080.),torch.arange(1920.),indexing='ij')
        cls.args=(x,y,gaussian,lambda f:f.mean(1,keepdim=True),lambda f:f.clamp(0,1).pow(1/2.2))
        cls.fx=Refinements(*cls.args)
        cls.a=torch.zeros(1,1,1080,1920)
        cls.a[:,:,:,940:1660]=1
        cls.zero=torch.zeros_like(cls.a)
        cls.face=np.zeros((478,2),dtype=np.float32)
        cls.face[[33,133,362,263,10,234,454,1]]=[
            [1233,392],[1265,393],[1305,390],[1338,384],[1278,321],[1210,418],[1381,405],[1284,438]]

    def test_only_distant_focus_changes(self):
        v4=Passes(*self.args)
        plate=torch.rand_like(self.a)
        old=v4.focus(plate)
        new=self.fx.focus(plate)
        torch.testing.assert_close(old[v4.far==0],new[v4.far==0])
        self.assertGreater(new[0,0,300:470,600:900].std(),old[0,0,300:470,600:900].std())

    def test_lighting(self):
        skin=self.zero.clone()
        skin[:,:,300:500,1200:1380]=1
        ft=self.zero.clone()
        ft[:,:,385:397,1230:1266]=1
        f=torch.full((1,3,1080,1920),.13)
        f[:,:,300:365]=.45
        result=self.fx.light(f,self.face,ft,skin,torch.zeros_like(f),self.a)
        self.assertTrue(torch.isfinite(result).all())
        self.assertGreater(result[0,0,407,1250],f[0,0,407,1250])
        self.assertLess(result[0,0,340,1280],f[0,0,340,1280])
        torch.testing.assert_close(result[:,:,391,1250],f[:,:,391,1250])

    def test_local_color_and_luma(self):
        f=torch.tensor([.18,.12,.09]).view(1,3,1,1).expand(1,3,1080,1920).clone()
        f[:,0,650:900,940:960]+=.04
        f=f.pow(2.2)
        result=self.fx.despill(f,self.a,self.zero,self.face)
        self.assertLess(result[0,0,760,950],f[0,0,760,950])
        torch.testing.assert_close(result[:,:,:,1010:],f[:,:,:,1010:])
        torch.testing.assert_close(self.fx.luma(result),self.fx.luma(f))
        protected=self.fx.despill(f,self.a,torch.ones_like(self.a),self.face)
        torch.testing.assert_close(protected,f)

    def test_diagnostic(self):
        f=torch.full((1,3,1080,1920),.10)
        z=torch.zeros_like(f)
        fx=Balance(*self.args)
        out=dict(fx.render(f,f,f,self.a,z,self.zero,self.zero,self.zero,self.zero,z,z,.01,self.face))
        self.assertTrue(torch.isfinite(out['X']).all())
        torch.testing.assert_close(out['X'][:,:,:,:850],fx.encode(f[:,:,:,:850]))


if __name__=='__main__':
    unittest.main()
