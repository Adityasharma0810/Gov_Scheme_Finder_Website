"""Exercise packed 3-bit inference without loading the full checkpoint."""
import unittest
from patram_runtime import torch, kernels, Projection


class ProjectionTest(unittest.TestCase):
    def check_device(self, device):
        torch.manual_seed(43)
        rows, width = 24, 128
        groups = rows * width // 64
        codes = torch.randint(0,8,(groups,64),dtype=torch.int32)
        padded = torch.zeros((10*((groups+9)//10),64),dtype=torch.int32)
        padded[:groups] = codes
        # HQQ packs groups down the first axis, with padding in the last plane.
        packed = sum(plane << (27-i*3) for i,plane in enumerate(padded.chunk(10)))
        scale = torch.rand(groups,1)*0.02
        zero = torch.randn(groups,1)+3
        tensors = {"w.shape":torch.tensor([rows,width]),"w.W_q":packed,
                   "w.scale":scale,"w.zero":zero}
        layer=Projection(tensors.__getitem__,"w",device,kernels(device),(rows,width))
        expected = ((codes.half()-zero.half())*scale.half()).reshape(rows,width)
        torch.testing.assert_close(layer.dense().cpu(),expected,atol=0,rtol=0)
        for batch in (1,5):
            x=torch.randn(batch,width).half()
            reference=torch.nn.functional.linear(x.float(),expected.float())
            torch.testing.assert_close(layer(x.to(device)).cpu().float(),reference,rtol=.002,atol=.001)
        print(f"Verified {device}, fused={bool(layer.ops)}")

    def test_cpu(self):
        self.check_device(torch.device('cpu'))

    @unittest.skipUnless(torch.cuda.is_available(),'No CUDA device')
    def test_gpu(self):
        self.check_device(torch.device('cuda'))


if __name__=='__main__':
    unittest.main()

