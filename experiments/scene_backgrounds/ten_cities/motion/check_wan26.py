"""Regression checks for the full-frame camera mask and additive grain."""
from types import SimpleNamespace
import unittest
import torch

from wan26_scene import START, SD, sensor26


class Test26(unittest.TestCase):
    def setUp(self):
        self.job=SimpleNamespace(frame26=START+180,xx=torch.arange(1920)[None,None,:],
                                 yy=torch.arange(1080)[None,:,None],sensor=torch.zeros(1,1080,1920))
        j=self.job
        j.radius=((j.xx-959.5)/1101)**2+((j.yy-539.5)/1101)**2
        self.a=torch.zeros(1,1080,1910)
        self.a[:,150:900,700:1150]=1
        self.shared=torch.ones(3,1080,1920)

    def run_field(self, strength):
        return sensor26(self.job,self.shared,self.a,0,0,strength)-self.shared

    def test_grain(self):
        torch.set_num_threads(2)
        before=torch.get_rng_state()
        for name,sd in SD.items():
            field=self.run_field(sd)
            self.assertAlmostEqual(float(field[0,:,:600].std()),sd,delta=.006)
            self.assertEqual(float(field[:,200:850,750:1100].abs().max()),0.)
            self.assertTrue(torch.equal(field[0],field[2]))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_clock(self):
        a=self.run_field(.6)[0,:,:500]
        b=self.run_field(1.8)[0,:,:500]
        torch.testing.assert_close(a*3,b,atol=1e-6,rtol=1e-5)
        self.job.frame26+=1
        c=self.run_field(.6)[0,:,:500]
        self.assertLess(abs(float((c*a).mean())),.002)
        for index in (174,300):
            self.job.frame26=START+index
            self.assertFalse(self.run_field(1.8).any())
