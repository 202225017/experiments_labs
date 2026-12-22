"""Lightweight tests that require no assignment data or trained checkpoints."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from pooled_ridge import decode_mode, make_drivers  # noqa: E402
from tcn_model import DilatedTCN  # noqa: E402
from transformer_model import CausalConvTransformer  # noqa: E402


class ModelTests(unittest.TestCase):
    def test_mode_decoding(self):
        command = np.array([[[1.0], [0.0], [-1.0], [0.0], [1.0]]])
        actual = decode_mode(command).reshape(-1)
        np.testing.assert_array_equal(actual, [1.0, 1.0, -1.0, -1.0, 1.0])

    def test_thermodynamic_driver_shape(self):
        x = np.zeros((2, 168, 6), dtype=np.float32)
        x[..., 4] = 1.0
        drivers = make_drivers(x, decode_mode(x[..., 4]), 2)
        self.assertEqual(drivers.shape, (2, 168, 37))
        self.assertTrue(np.isfinite(drivers).all())

    def test_multithermal_tcn_output_shape(self):
        model = DilatedTCN(
            in_channels=25,
            channels=16,
            context_mode="causal",
            thermal_head=True,
            thermal_states=4,
        )
        result = model(torch.zeros((3, 25, 168)))
        self.assertEqual(tuple(result.shape), (3, 96))

    def test_transformer_output_shape(self):
        model = CausalConvTransformer(
            input_channels=25,
            hidden_size=16,
            layers=1,
            heads=4,
            ff_size=32,
        )
        result = model(torch.zeros((2, 168, 25)))
        self.assertEqual(tuple(result.shape), (2, 96))


if __name__ == "__main__":
    unittest.main()

