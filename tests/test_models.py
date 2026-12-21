import unittest

import numpy as np
import torch

from features import compact_features, prepare
from fit import select_amplitude
from sky_model import Network, unpack
from small import predict_loaded


class ForecastTests(unittest.TestCase):
    def setUp(self):
        x = np.full((2, 5, 4, 8), np.nan, np.float32)
        x[0, 0, -1, :] = [12, 6, -3, 4, 1012, 16, 0.5, 7]
        self.inputs = prepare(
            x, np.zeros((2, 5, 2)), [1741392000] * 2, [39] * 2, [-84] * 2, [12, np.nan]
        )
        torch.manual_seed(10)

    def test_missing_sensors_preserve_flags(self):
        tok, _, _ = self.inputs
        self.assertEqual(tok[0, 3, 8], 1)
        self.assertEqual(tok[1, 3, 8], 0)
        self.assertTrue(np.isfinite(tok).all())

    def test_observation_head_independent_of_guidance_and_text(self):
        net = Network(text=True).eval()
        inp = [torch.as_tensor(v) for v in self.inputs]
        with torch.no_grad():
            obs0, c0 = net(*inp, torch.zeros(2, 3), None)
            obs1, c1 = net(*inp, torch.ones(2, 3) * 100, torch.ones(2, 1, 384))
        self.assertTrue(torch.equal(obs0, obs1))
        self.assertFalse(torch.equal(c0, c1))
        q = unpack(c0)
        self.assertTrue(
            (q[:, :, 0] < q[:, :, 1]).all() and (q[:, :, 1] < q[:, :, 2]).all()
        )

    def test_missing_discussions_use_null_token(self):
        net = Network(text=True).eval()
        with torch.no_grad():
            res = net(
                *(torch.as_tensor(v) for v in self.inputs),
                torch.full((2, 3), float("nan")),
                torch.full((2, 4, 384), float("nan")),
            )[1]
        self.assertTrue(torch.isfinite(res).all())

    def test_student_preserves_target_order(self):
        x = compact_features(*self.inputs)
        w = {
            "w1": np.zeros((x.shape[1], 2)),
            "b1": np.zeros(2),
            "w2": np.zeros((2, 3)),
            "b2": np.array([1, 2, 3]),
        }
        np.testing.assert_array_equal(
            predict_loaded(x, [1, 2], w), [[2, 3, 4], [3, 4, 5]]
        )

    def test_shrinkage_uses_only_selection_weeks(self):
        q = np.full((3, 3, 3), 20.0)
        base = np.full((3, 3), 10.0)
        actual = np.array([[10, 20, 15], [10, 20, 15], [100, 100, 100]])
        self.assertEqual(
            select_amplitude(
                q, {"nbm": base, "y": actual}, np.array([True, True, False])
            ),
            [0.0, 1.0, 0.5],
        )


if __name__ == "__main__":
    unittest.main()
