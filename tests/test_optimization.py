import json
import tempfile
import unittest
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.run import measure, plan_runs
from stem_fission.audio import save_wav
from stem_fission.encoder import AudioEncoder, EncoderConfig
from stem_fission.pipeline import SAMPLE_RATE, StemSeparator
from stem_fission.separator import Separator, SeparatorConfig


class OptimizationTests(unittest.TestCase):
    def test_compile_dispatch(self):
        from stem_fission.optimization import configure_compile

        chunk = 4096
        for compile_mode, scope, batch_size, length, compiled_counts in (
            ("off", "both", 2, 3 * chunk, (0, 0)),
            ("default", "encoder", 2, 3 * chunk, (1, 0)),
            ("max-autotune", "separator", 2, 3 * chunk, (0, 1)),
            ("default", "both", 1, chunk + 500, (1, 1)),
        ):
            with self.subTest(mode=compile_mode, scope=scope, batch_size=batch_size):
                encoder = AudioEncoder(EncoderConfig(dim=128, depth=1, heads=2))
                separator = Separator(SeparatorConfig(
                    stems=1, dim=16, heads=2, bands=6, spectral_dim=8,
                    spectral_heads=2, feature_layers=2, strides=(1,),
                ))
                engine = StemSeparator(encoder, {("vocals",): separator}, ("vocals",),
                                       extend_edges=batch_size == 1, overlap=1, chunk_batch_size=batch_size)
                waveform = torch.zeros(2, length)
                compiled_shapes = {}

                def compiler(function, *, mode, dynamic):
                    self.assertEqual(mode, compile_mode)
                    self.assertFalse(dynamic)
                    compiled_shapes[function.__name__] = []

                    @wraps(function)
                    def compiled(*args):
                        compiled_shapes[function.__name__].append(args[0].shape[0])
                        return function(*args)

                    return compiled

                with (
                    patch("stem_fission.pipeline.CHUNK_LENGTH", chunk),
                    patch("torch.compile", side_effect=compiler) as compile_call,
                ):
                    expected = engine.separate(waveform, SAMPLE_RATE)
                    configure_compile(engine, compile_mode, scope)
                    result = engine.separate(waveform, SAMPLE_RATE)
                    configure_compile(engine, "off", scope)
                    engine.separate(waveform, SAMPLE_RATE)
                torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)
                self.assertEqual(compile_call.call_count, sum(compiled_counts))
                self.assertEqual(
                    [compiled_shapes.get(core, []) for core in ("_encode", "_transform")],
                    [[batch_size] * count for count in compiled_counts],
                )

    def test_bias_backend_failure(self):
        class NoAttention(torch.nn.Linear):
            def forward(self, mixture):
                return None

        class BiasedAttention(torch.nn.Module):
            def __init__(self, fail_on_call):
                super().__init__()
                self.fail_on_call = fail_on_call
                self.calls = 0

            def forward(self, mixture, features, passes):
                return self._estimate(mixture)

            def _estimate(self, mixture):
                self.calls += 1
                estimates = mixture[:, None].expand(-1, 3, -1, -1)
                if self.calls < self.fail_on_call:
                    return estimates
                q = mixture[:, None, :, :8]
                bias = torch.zeros((q.shape[-2], q.shape[-2]))
                attended = torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=bias)
                return estimates * attended.mean()

        config = plan_runs("4070ti")[1] | {"sdpa": "cudnn", "device": "cuda:0"}
        for phase, fail_on_call in (("inference", 1), ("profile", 2)):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as directory:
                separator = BiasedAttention(fail_on_call)
                engine = StemSeparator(
                    NoAttention(1, 1),
                    {("vocals", "drums", "bass"): separator},
                    ("vocals", "drums", "bass", "other"),
                    residual="other",
                )
                root = Path(directory)
                save_wav(root / "input.wav", torch.zeros(2, 200), SAMPLE_RATE)
                manifest = root / "manifest.json"
                manifest.write_text(json.dumps({"songs": [
                    {"id": "probe", "genre": "synthetic", "source": "input.wav"},
                ]}), encoding="utf-8")
                with (
                    patch("benchmarks.run.torch.cuda.is_available", return_value=True),
                    patch("benchmarks.run.torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 4070 Ti"),
                    patch("benchmarks.run.torch.cuda.get_device_capability", return_value=(8, 9)),
                    patch("benchmarks.run.torch.cuda.synchronize"),
                    patch("benchmarks.run._environment", return_value={}),
                    patch("benchmarks.run._weights", return_value={}),
                    patch("benchmarks.run._DeviceMemory"),
                    patch("benchmarks.run._load_model", return_value=engine),
                ):
                    report = measure(config, manifest, root / "out")
                self.assertEqual(separator.calls, fail_on_call)
                self.assertEqual(report["status"], "unsupported", report["error"])
                self.assertEqual(report["quality_status"], "unevaluated")
                self.assertEqual(report["actual_backend"]["sdpa"], "cudnn")
                self.assertIsNone(report["actual_backend"]["sdpa_operators"])
                if phase == "profile":
                    self.assertEqual(report["profile"]["status"], "error")
                    self.assertEqual(report["profile"]["error"], report["error"]["message"])


if __name__ == "__main__":
    unittest.main()
