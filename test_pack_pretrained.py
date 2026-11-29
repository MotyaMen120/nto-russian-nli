import unittest
import numpy as np
from pack_pretrained import quantize,dequantize


class StorageTests(unittest.TestCase):
    def test_shapes_zeros_and_bounds(self):
        for shape in [(3,19),(64,64),(2,768)]:
            x = np.random.RandomState(42).normal(0,.02,shape).astype(np.float16)
            codes,scales = quantize(x)
            y = dequantize(codes,scales,shape,'float16')
            self.assertEqual(y.shape,x.shape)
            self.assertTrue(np.isfinite(y).all())
            relative_mse = np.mean((y.astype(float)-x)**2)/np.mean(x.astype(float)**2)
            self.assertLess(relative_mse,.02)
            self.assertLess(codes.nbytes+scales.nbytes,x.nbytes)
        x = np.zeros((4,64),dtype=np.float16)
        codes,scales = quantize(x)
        np.testing.assert_array_equal(x,dequantize(codes,scales,x.shape,'float16'))


if __name__=='__main__':
    unittest.main()
