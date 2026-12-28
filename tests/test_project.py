import unittest
import numpy as np
import torch
from src.data import load
from src.model import build, optimizer
from run_benchmark import BASE
class Tests(unittest.TestCase):
    def test_data(self):
        x,y,xt,yt,a,b,s=load('data/raw')
        self.assertEqual(x.shape,(60000,784))
        self.assertEqual(xt.shape,(10000,784))
        self.assertEqual(len(set(a)&set(b)),0)
        self.assertEqual(len(a),54000)
        self.assertEqual(len(b),6000)
        self.assertTrue(set(s)<=set(a))
        self.assertEqual(len(s),6000)
        self.assertTrue(np.all(np.bincount(y[b])==600))
    def test_model(self):
        m=build(BASE); self.assertEqual(tuple(m(torch.zeros(4,784)).shape),(4,10))
        for name in ['sgd','momentum','adam','rmsprop']:
            opt=optimizer(m,{**BASE,'optimizer':name})
            opt.zero_grad(); m(torch.rand(4,784)).sum().backward(); opt.step()
if __name__=='__main__': unittest.main()
