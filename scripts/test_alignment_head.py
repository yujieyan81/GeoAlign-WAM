"""Small CPU test of the real alignment head, without checkpoints or full Wan model."""
from pathlib import Path
import sys, unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from geoalign_wam.models.wan22.action_from_4d import ActionFrom4DHead

class AlignmentHeadTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7);torch.set_num_threads(1)
        self.head=ActionFrom4DHead(action_dim=7,latent_dim=4,d_model=32,num_heads=4,num_decoder_layers=1,num_context_layers=1,num_latents=4,freq_dim=8,text_dim=16,max_action_horizon=8).eval()
        self.x=dict(noisy_action=torch.randn(2,5,7),timestep=torch.tensor([0.2,0.7]),obs_latent=torch.randn(2,4,1,2,4),future_latent=torch.randn(2,4,2,2,4),context=torch.randn(2,3,16),context_mask=torch.tensor([[1,1,0],[1,1,0]],dtype=torch.bool))

    def test_shape_and_zero_initialization(self):
        y=self.head(**self.x)
        self.assertEqual(tuple(y.shape),(2,5,7))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.equal(y,torch.zeros_like(y)))

    def test_future_gradient_and_text_padding(self):
        torch.nn.init.normal_(self.head.out_proj.weight,std=0.02)
        self.x['future_latent'].requires_grad_(True)
        y=self.head(**self.x)
        target=torch.randn_like(y)
        torch.nn.functional.mse_loss(y,target).backward()
        grad=self.x['future_latent'].grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(),0)
        with torch.no_grad():
            self.x['context'][:,2]+=10000
            z=self.head(**self.x)
        torch.testing.assert_close(y,z,atol=2e-6,rtol=2e-5)

    def test_invalid_horizon_and_geometry(self):
        self.x['noisy_action']=torch.randn(2,9,7)
        with self.assertRaisesRegex(ValueError,'horizon'):self.head(**self.x)
        self.x['noisy_action']=torch.randn(2,5,7)
        self.x['obs_latent']=torch.randn(2,4,1,2,3)
        self.x['future_latent']=torch.randn(2,4,2,2,3)
        with self.assertRaisesRegex(ValueError,'even'):self.head(**self.x)

if __name__=='__main__':unittest.main(verbosity=2)
