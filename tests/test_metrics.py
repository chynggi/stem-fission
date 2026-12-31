import math
import unittest

import torch

from benchmarks.metrics import compare, csdr, rms_dbfs, summarize_csdr


class MetricsTests(unittest.TestCase):
    def test_silence_and_missing_truth(self):
        silence = torch.zeros(2, 20)
        noise = torch.full_like(silence, 0.25)
        result = compare(silence, noise, 44100)
        self.assertEqual(result["max_abs_error"], 0.25)
        self.assertEqual(result["rms_error"], 0.25)
        self.assertIsNone(result["si_sdr_db"])
        self.assertEqual(result["reasons"]["si_sdr_db"], "zero_reference_energy")
        self.assertIsNone(result["band_snr_db"])
        self.assertEqual(result["reasons"]["band_snr_db"], "zero_reference_energy")
        self.assertEqual(rms_dbfs(silence), {"value": None, "reason": "zero_signal_energy"})
        self.assertEqual(csdr(None, noise), {"value": None, "reason": "missing_ground_truth"})

    def test_band_snr(self):
        time = torch.arange(44100, dtype=torch.float64) / 44100
        signal = torch.sin(2 * math.pi * 10000 * time).unsqueeze(0)
        out_of_band = 0.5 * torch.sin(2 * math.pi * 1000 * time).unsqueeze(0)
        result = compare(signal, 1.1 * signal + out_of_band, 44100)
        self.assertAlmostEqual(result["band_snr_db"], 20, places=5)

    def test_shape_and_nonfinite_signal(self):
        signal = torch.ones(2, 20)
        with self.assertRaises(ValueError):
            compare(signal, signal[:1], 44100)
        signal[0, 1] = float("nan")
        result = compare(signal, signal, 44100)
        self.assertIsNone(result["max_abs_error"])
        self.assertEqual(result["reasons"]["max_abs_error"], "nonfinite_signal")

    def test_csdr_uses_global_energy_and_equal_weights_per_track(self):
        truth = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
        self.assertAlmostEqual(csdr(truth, 0.9 * truth)["value"], 20, places=4)
        result = summarize_csdr([
            {"vocals": 0.0, "drums": 1.0, "bass": 2.0, "other": 5.0},
            {"vocals": 3.0, "drums": 4.0, "bass": 5.0, "other": 4.0},
            {"vocals": None, "drums": None, "bass": None, "other": None},
        ])
        self.assertEqual(result["four_stem_mean_drop_db"], 3.0)
        self.assertEqual(result["other_mean_drop_db"], 4.5)
        self.assertEqual(result["four_stem_song_count"], 2)
