"""Offline tests. No weights, recordings or GPU required."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dx import agent_io, alignment, boxing, common, ctxcond, data, train
from scripts.boxing_response import metrics
from scripts.compare_controls import score_pong
from scripts.train_control import sample_segment

torch.set_num_threads(2)


class PongTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        common.seed_all(7)
        cls.agent, _ = agent_io.build_agent("Pong", "random", torch.device("cpu"))
        cls.den = cls.agent.denoiser

    def test_no_old_action_path_and_roundtrip(self):
        act = torch.arange(32).reshape(1, -1) % 6
        changed = act.clone()
        changed[:, :28] = -999  # invalid token must never get indexed
        for arm in ("ctx32_a4", "ctx32_mask4"):
            den = ctxcond.action_control(self.den, arm, 3)
            emb = den.inner_model.act_emb
            self.assertTrue(torch.equal(emb(act), emb(changed)))
            self.assertFalse(torch.equal(emb(act), emb((act + 1) % 6)))
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "den.pt"
                torch.save(dict(meta=dict(arm=arm, seed=3), denoiser=den.state_dict()), p)
                model, _ = ctxcond.load_trained_denoiser(self.agent, p)
                self.assertTrue(torch.equal(model.inner_model.act_emb(changed), emb(act)))

    def test_visual_model_starts_as_four_frame_and_can_learn_older_pixels(self):
        state = torch.get_rng_state()
        m = ctxcond.action_control(self.den, "ctx32_a4", 7).inner_model
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        base = self.den.inner_model
        x = torch.randn(1, 99, 8, 8)
        torch.testing.assert_close(m.conv_in(x), base.conv_in(x[:, -15:]), atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.equal(m.act_emb[0].weight, base.act_emb[0].weight))
        m.conv_in(x).sum().backward()
        self.assertGreater(m.conv_in.weight.grad[:, :84].abs().sum().item(), 0)

    def test_masked_model_shares_32_frame_initialization(self):
        a = ctxcond.action_control(self.den, "ctx32_mask4", 5)
        b = ctxcond.long_context_from_official(self.den, 32, 5)
        sa, sb = a.state_dict(), b.state_dict()
        self.assertEqual(set(sa), set(sb))
        for name in sa:
            self.assertTrue(torch.equal(sa[name], sb[name]), name)
        act = torch.randint(0, 6, (3, 32))
        full = b.inner_model.act_emb(act)
        full[:, :224] = 0
        self.assertTrue(torch.equal(a.inner_model.act_emb(act), full))

    def test_matched_training_target_indices(self):
        n = 41
        ep = dict(
            obs=np.arange(n, dtype=np.uint8)[:, None, None, None] * np.ones((n, 64, 64, 3), np.uint8),
            act=np.arange(n) % 6,
            rew=np.zeros(n),
            end=np.zeros(n),
            trunc=np.zeros(n),
        )
        for arm, length in (("ctx32_a4", 6), ("ctx32_mask4", 34)):
            x = data.SegmentSampler([ep], torch.device("cpu"), 13)
            y = data.SegmentSampler([ep], torch.device("cpu"), 13)
            for _ in range(3):
                control = x.sample(8, length).batch
                extra = sample_segment(y, 8, arm).batch
                for key in ("act", "obs", "mask_padding"):
                    self.assertTrue(torch.equal(getattr(control, key), getattr(extra, key)[:, -length:]))

    def test_archived_scores_and_balancing(self):
        with np.load(ROOT / "data/events.npz") as z:
            y = z["off0_delay_true"]
            self.assertEqual([sum(y == i) for i in (16, 17)], [193, 390])
            self.assertEqual(score_pong(y, np.full((len(y), 1), 17))["balanced_exact_pct"], 50)
            for arm, score in [("ft_none", 55.0), ("ctx32", 74.3)]:
                values = [score_pong(y, z["off0_" + arm + s])["on_time_pct"] for s in ("", "_s1", "_s2")]
                self.assertAlmostEqual(np.mean(values), score, places=1)


class BoxingTests(unittest.TestCase):
    def setUp(self):
        x = np.full((6, 64, 64, 3), boxing.BG, dtype=np.uint8)
        x[:, 18:22, 25:29] = 0
        x[:, 30:34, 37:41] = 214
        self.x = x
        self.obs = common.to_float(torch.from_numpy(x[None]))
        self.delta = np.array([[0, 2]])

    def test_no_clipping_and_no_contact(self):
        x = self.x.copy()
        self.assertTrue(alignment.valid_frames(x, 2).all())
        x[0, 18:22, 13:17] = 0
        x[1, 18:22, 31:35] = 214
        x[2, 18:22, 29:33] = 214
        valid = alignment.valid_frames(x, 2)
        self.assertFalse(valid[0, 1])
        self.assertFalse(valid[1, 0])
        self.assertFalse(valid[2].any())
        self.assertFalse(alignment.valid_windows([dict(obs=x)], 6, 2)[0].any())

    def test_direction_and_targets(self):
        xc, yc = alignment.training_pair(self.obs, self.delta, "clean")
        xa, ya = alignment.training_pair(self.obs, self.delta, "aligned")
        xm, ym = alignment.training_pair(self.obs, self.delta, "mismatch")
        self.assertTrue(torch.equal(xa, xm) and torch.equal(ya, xa))
        self.assertTrue(torch.equal(xc, yc) and torch.equal(ym, yc))
        self.assertFalse(torch.equal(xm[:, 4], ym[:, 4]))
        delta = boxing.boxer_centroids(common.to_uint8(xm)) - boxing.boxer_centroids(common.to_uint8(xc))
        np.testing.assert_allclose(delta, np.tile([[[[0, 0], [0, 2]]]], (1, 6, 1, 1)), atol=1e-4)
        self.assertTrue(torch.equal(alignment.translate(self.obs, self.delta * 0), self.obs))

    def test_loss_uses_independent_label_and_context(self):
        obs, labels = alignment.training_pair(self.obs, self.delta, "mismatch")
        observed = []

        class Mock:
            context_len = 4
            device = "cpu"
            cfg = SimpleNamespace(sigma_offset_noise=0.0)

            def sample_sigma_training(self, b, d):
                return torch.ones(b)

            def apply_noise(self, target, sigma, offset):
                return target

            def compute_conditioners(self, sigma):
                return SimpleNamespace(c_skip=0.0, c_out=1.0)

            def compute_model_output(self, x, ctx, act, cs):
                observed.append((x, ctx))
                return x

        batch = SimpleNamespace(
            obs=self.obs,
            act=torch.zeros((1, 6), dtype=torch.long),
            mask_padding=torch.ones((1, 6), dtype=torch.bool),
        )
        loss, _ = train.denoiser_loss(Mock(), batch, "none", context_obs=obs, target_obs=labels)
        self.assertEqual(loss.item(), 0)
        self.assertTrue(torch.equal(observed[0][0], self.obs[:, 4]))
        self.assertTrue(torch.equal(observed[1][1][:, -3:], obs[:, 4]))
        self.assertFalse(torch.equal(observed[1][1][:, -3:], observed[0][0]))

    def test_plan_skips_padding_and_end(self):
        tables = alignment.valid_windows([dict(obs=self.x)], 6, 2)
        args = (tables, [0, 0, 0], [-1, 0, 1], 2, 8, 111, 1.0)
        d, ok = alignment.plan(*args)
        np.testing.assert_array_equal(ok, [False, True, False])
        np.testing.assert_array_equal(d, alignment.plan(*args)[0])
        np.testing.assert_array_equal(np.abs(d).sum(1), [0, 2, 0])

    def test_response_censoring(self):
        c = np.zeros((2, 2))
        d = np.array([[2, 0], [0, -2]])
        good = metrics(c, c + d, c, d, np.ones_like(c, bool))
        self.assertEqual(good["response_median"], 1)
        self.assertEqual(good["follows_all"], 1)
        bad = metrics(c, c, c, d, np.zeros_like(c, bool))
        self.assertIsNone(bad["response_median"])
        self.assertEqual(bad["follows_all"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
