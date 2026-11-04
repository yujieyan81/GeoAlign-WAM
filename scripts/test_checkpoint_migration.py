"""CPU adapter/full-state round trips using tiny modules and the real model API.

No pretrained assets, simulator, model download or GPU is used.
"""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from torch import nn

from geoalign_wam.checkpoint_formats import LORA_FORMAT, LEGACY_LORA_FORMATS
from geoalign_wam.lora_utils import inject_lora, save_lora_checkpoint
from geoalign_wam.models.wan22.geoalign_wam import GeoAlignWAM


def tiny_model():
    torch.manual_seed(17)
    video = nn.Module()
    video.q = nn.Linear(4, 4)
    video.learnable_domain_embeddings = nn.Parameter(torch.randn(2, 4))
    action = nn.Linear(4, 3)
    mot = nn.Module()
    mot.mixtures = nn.ModuleDict({"video": video, "action": action})
    return GeoAlignWAM(
        video_expert=video, action_expert=action, mot=mot,
        vae=nn.Identity(), text_dim=4, proprio_dim=2,
        device="cpu", torch_dtype=torch.float32,
        loss_lambda_align=0.05,
        align_head_config=dict(
            action_dim=3, latent_dim=4, d_model=8, num_heads=2,
            num_decoder_layers=1, num_context_layers=1,
            num_latents=2, freq_dim=4, text_dim=4, max_action_horizon=4,
        ),
    )


class CheckpointMigrationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def assert_tensors_equal(self, expected, actual):
        self.assertEqual(expected.keys(), actual.keys())
        for key, value in expected.items():
            if isinstance(value, dict):
                self.assert_tensors_equal(value, actual[key])
            elif isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, actual[key], rtol=0, atol=0)
            else:
                self.assertEqual(value, actual[key])

    def test_current_and_historical_adapter_round_trips(self):
        source = tiny_model()
        inject_lora(source, {"rank": 2, "alpha": 2,
                             "target_modules": r"mixtures\.video\.q"})
        with torch.no_grad():
            for parameter in source.parameters():
                if parameter.requires_grad:
                    parameter.add_(0.25)
        current_path = self.root / "current.lora.pt"
        save_lora_checkpoint(source, current_path)
        expected = torch.load(current_path, map_location="cpu", weights_only=True)
        self.assertEqual(expected["format"], LORA_FORMAT)
        self.assertIn("action_from_4d_head", expected)

        for tag in [LORA_FORMAT, *sorted(LEGACY_LORA_FORMATS)]:
            with self.subTest(format=tag):
                payload = dict(expected, format=tag)
                path = self.root / "input.lora.pt"
                torch.save(payload, path)
                target = tiny_model()
                loaded = target.load_checkpoint(path)
                self.assertEqual(loaded["format"], tag)
                saved = self.root / "resaved.lora.pt"
                save_lora_checkpoint(target, saved)
                actual = torch.load(saved, map_location="cpu", weights_only=True)
                # Even a legacy input is saved under the new project tag.
                self.assert_tensors_equal(expected, actual)

    def test_full_tensor_checkpoint_round_trip(self):
        source = tiny_model()
        with torch.no_grad():
            for parameter in source.parameters():
                parameter.add_(0.5)
        path = self.root / "full.pt"
        source.save_checkpoint(path, step=12)
        target = tiny_model()
        loaded = target.load_checkpoint(path)
        self.assertEqual(loaded["step"], 12)
        self.assert_tensors_equal(source.state_dict(), target.state_dict())


if __name__ == "__main__":
    unittest.main(verbosity=2)
