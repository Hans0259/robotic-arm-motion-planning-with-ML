"""Offline checks: conditioning, training and checkpoint/sampling compatibility."""

import io
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flow_model import straight_line_middle
from model_factory import build_model, model_from_checkpoint
from train_flow import flow_matching_loss


class UNetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(2)
        self.kwargs = dict(dof=6, num_waypoints=32, channels=16, emb=32, heads=4)
        self.model = build_model('unet_attention', self.kwargs)
        self.x = torch.randn(2, 180)
        self.t = torch.rand(2, 1)
        self.start, self.goal = torch.randn(2, 6), torch.randn(2, 6)
        self.obs = torch.randn(2, 5, 4)
        self.mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0.]])

    def predict(self, obs=None, mask=None):
        return self.model(self.x, self.t, self.start, self.goal,
                          self.obs if obs is None else obs,
                          self.mask if mask is None else mask)

    def test_obstacle_order_padding_and_empty_scene(self):
        self.model.eval()
        with torch.no_grad():
            expected = self.predict()
            self.assertTrue(torch.isfinite(expected).all())
            perm = torch.tensor([4, 1, 0, 3, 2])
            torch.testing.assert_close(expected, self.predict(self.obs[:, perm], self.mask[:, perm]))
            changed = self.obs.clone()
            changed[self.mask == 0] = float('nan')
            torch.testing.assert_close(expected, self.predict(changed))
            changed = self.obs.clone()
            changed[0, 0] += 2
            self.assertGreater((expected[0] - self.predict(changed)[0]).abs().max().item(), 1e-6)
            self.assertEqual(self.predict(self.obs[:, :0], self.mask[:, :0]).shape, (2, 180))

    def test_real_data_backward_and_validation_chunks(self):
        import numpy as np
        path = Path(__file__).resolve().parent / 'data/splits_completed_164/train_dataset.npz'
        with np.load(path) as source:
            data = {key: torch.tensor(source[key][:3], dtype=torch.float32)
                    for key in ('start', 'goal', 'obstacles', 'obstacle_mask', 'trajectory')}
        z = (data['trajectory'][:, 1:-1] - straight_line_middle(data['start'], data['goal'])).flatten(1)
        epsilon, time = torch.randn_like(z), torch.rand(3, 1)
        idx = torch.arange(3)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4)
        loss = flow_matching_loss(self.model, data, z, idx, epsilon, time)
        loss.backward()
        for parameter in self.model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(self.model.obstacle_encoder[0].weight.grad.abs().sum().item(), 0)
        optimizer.step()
        with torch.no_grad():
            full = flow_matching_loss(self.model, data, z, idx, epsilon, time)
            chunked = sum(flow_matching_loss(self.model, data, z, idx[a:b], epsilon[a:b], time[a:b])
                          * (b-a)/3 for a, b in [(0, 2), (2, 3)])
        torch.testing.assert_close(full, chunked)

    def test_checkpoint_and_euler_sampling(self):
        buffer = io.BytesIO()
        torch.save(dict(model_type='unet_attention', model_kwargs=self.kwargs,
                        model=self.model.state_dict(), res_std=torch.ones(30, 6)), buffer)
        buffer.seek(0)
        checkpoint = torch.load(buffer, weights_only=True)
        restored = model_from_checkpoint(checkpoint).eval()
        torch.testing.assert_close(self.predict(), restored(
            self.x, self.t, self.start, self.goal, self.obs, self.mask))
        x = self.x.clone()
        with torch.no_grad():
            for step in range(50):
                x += restored(x, torch.full((2, 1), step / 50), self.start,
                              self.goal, self.obs, self.mask) / 50
        middle = straight_line_middle(self.start, self.goal) + x.reshape(2, 30, 6) * checkpoint['res_std']
        path = torch.cat([self.start[:, None], middle, self.goal[:, None]], dim=1)
        self.assertEqual(path.shape, (2, 32, 6))
        self.assertTrue(torch.isfinite(path).all())
        torch.testing.assert_close(path[:, 0], self.start, rtol=0, atol=0)
        torch.testing.assert_close(path[:, -1], self.goal, rtol=0, atol=0)

    def test_legacy_checkpoint(self):
        kwargs = dict(hidden=32, emb=16, n_blocks=1)
        old = build_model('mlp', kwargs)
        restored = model_from_checkpoint(dict(model_kwargs=kwargs, model=old.state_dict()))
        torch.testing.assert_close(old(self.x, self.t, self.start, self.goal, self.obs, self.mask),
                                   restored(self.x, self.t, self.start, self.goal, self.obs, self.mask))


if __name__ == '__main__':
    unittest.main()
