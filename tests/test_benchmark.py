import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from benchmarks.run import (
    _baseline, _profile, _reference_seconds, baseline_report,
    load_for_run, measure, plan_runs, timing_summary, validate_run,
)
from stem_fission.audio import load_audio, save_wav
from stem_fission.encoder import AudioEncoder, EncoderConfig
from stem_fission.pipeline import StemSeparator
from stem_fission.separator import SpectralAttention


class RunPlanTests(unittest.TestCase):
    def test_local_excludes_original(self):
        runs = plan_runs("5060-laptop")
        self.assertTrue(all(run["quant"] in {"mxfp8", "fp8"} and not run["baseline"] for run in runs))
        self.assertEqual((runs[0]["quant"], runs[0]["chunk_batch_size"]), ("mxfp8", 1))
        self.assertEqual(
            [(run["quant"], run["chunk_batch_size"]) for run in runs],
            [("mxfp8", 1), ("mxfp8", 2), ("fp8", 1), ("fp8", 2)],
        )

    def test_local_rejects_explicit_baseline(self):
        loader = Mock()
        for quant, baseline in (("none", True), ("none", False), ("fp8", True), ("int8", False)):
            with self.subTest(quant=quant, baseline=baseline), self.assertRaises(ValueError):
                load_for_run(
                    {"target": "5060-laptop", "quant": quant, "baseline": baseline},
                    "NVIDIA GeForce RTX 5060 Laptop GPU",
                    (12, 0),
                    loader,
                )
        loader.assert_not_called()

    def test_target_requires_matching_device_name_and_capability(self):
        for target, name, capability in (
            ("4070ti", "NVIDIA GeForce RTX 4070 Ti", (8, 9)),
            ("5060-laptop", "NVIDIA GeForce RTX 5060 Laptop GPU", (12, 0)),
            ("a6000", "NVIDIA RTX A6000", (8, 6)),
        ):
            with self.subTest(target=target):
                config = plan_runs(target)[0]
                loader = Mock()
                for actual_name, actual_capability in ((name, (0, 0)), ("different GPU", capability)):
                    with self.assertRaises(ValueError):
                        load_for_run(config, actual_name, actual_capability, loader)
                loader.assert_not_called()
                self.assertIs(load_for_run(config, name, capability, loader), loader.return_value)
                loader.assert_called_once_with()

    def test_remote_targets_have_one_baseline(self):
        for target, batches, quant in (("4070ti", [1, 2, 4], "fp8"), ("a6000", [1, 2, 4, 8], "int8")):
            with self.subTest(target=target):
                runs = plan_runs(target)
                baselines = [run for run in runs if run["baseline"]]
                self.assertEqual(len(baselines), 1)
                self.assertEqual(
                    {key: baselines[0][key] for key in ("model", "quality", "precision", "stems", "passes", "overlap", "compile")},
                    {
                        "model": "v1-Large",
                        "quality": "highest",
                        "precision": "bf16",
                        "stems": ("vocals", "drums", "bass", "other"),
                        "passes": 3,
                        "overlap": 4,
                        "compile": "off",
                    },
                )
                self.assertEqual(baselines[0]["chunk_batch_size"], 1)
                self.assertEqual([run["chunk_batch_size"] for run in runs if run["quant"] == "none"
                                  and run["compile"] == "off" and run["sdpa"] == "auto"
                                  and (run["precision"], run["passes"], run["overlap"]) == ("bf16", 3, 4)], batches)
                self.assertEqual(
                    [(run["compile"], run["compile_scope"]) for run in runs if run["compile"] != "off"],
                    [(mode, scope) for mode in ("default", "max-autotune") for scope in ("encoder", "separator", "both")],
                )
                self.assertEqual([run["sdpa"] for run in runs if run["sdpa"] != "auto"], ["flash", "cudnn"])
                self.assertEqual({run["quant"] for run in runs}, {"none", quant})

    def test_local_baseline_report_preserves_unmeasured_values(self):
        self.assertEqual(
            baseline_report("5060-laptop"),
            {"status": "skipped", "reason": "user_reported_vram_spill", "note": "수십 분", "seconds": None, "speedup": None},
        )

    def test_invalid_target_and_quant_are_rejected(self):
        with self.assertRaises(ValueError):
            plan_runs("unknown")
        with self.assertRaises(ValueError):
            validate_run("4070ti", "int8", False)
        with self.assertRaises(ValueError):
            validate_run("a6000", "int8", True)


class MeasurementTests(unittest.TestCase):
    def test_timing(self):
        summary = timing_summary(180, [60, 30, 45], baseline_seconds=90)
        self.assertEqual(summary["median_seconds"], 45)
        self.assertEqual(summary["rtf"], 0.25)
        self.assertEqual(summary["realtime_factor"], 4)
        self.assertEqual(summary["speedup"], 2)
        self.assertIsNone(timing_summary(180, [60, 30, 45])["speedup"])

    def test_forbidden_laptop_run_records_skip_before_opening_manifest(self):
        config = plan_runs("5060-laptop")[0] | {"quant": "none"}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            run = measure(config, out / "missing.json", out)
            self.assertEqual(run["status"], "error")
            self.assertEqual(run["baseline"], baseline_report("5060-laptop"))
            self.assertEqual(run["quality_status"], "unevaluated")
            self.assertIn("requires MXFP8 or FP8", run["error"]["message"])
            self.assertEqual(json.loads((out / "run.json").read_text(encoding="utf-8")), run)

    def test_remote_baseline_requires_canonical_configuration(self):
        for override in ({"chunk_batch_size": 2}, {"compile": "default"}, {"compile_scope": "encoder"}, {"sdpa": "flash"}):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as directory:
                config = plan_runs("4070ti")[0] | override
                out = Path(directory)
                run = measure(config, out / "missing.json", out)
                self.assertEqual(run["status"], "error")
                self.assertIn("canonical baseline", run["error"]["message"])

    def test_laptop_baseline_requires_4070_ti_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = plan_runs("5060-laptop")[0] | {"baseline_dir": root}
            run = {"source_commit": "synthetic", "weights": {}}
            for device in ("a6000", "4070ti"):
                record = run | {"status": "ok", "config": plan_runs(device)[0]}
                (root / "run.json").write_text(json.dumps(record), encoding="utf-8")
                if device == "a6000":
                    with self.assertRaisesRegex(ValueError, "4070ti"):
                        _baseline(candidate, run)
                else:
                    _, baseline = _baseline(candidate, run)
                    self.assertEqual(baseline["config"]["target"], "4070ti")

    def test_laptop_baseline_declines_quality_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = plan_runs("5060-laptop")[0] | {"quality": "high", "overlap": 2, "baseline_dir": root}
            run = {"source_commit": "synthetic", "weights": {}}
            record = run | {"status": "ok", "config": plan_runs("4070ti")[0]}
            (root / "run.json").write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "quality"):
                _baseline(candidate, run)

    def test_baseline_defaults_do_not_bypass_source_revision_check(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            canonical, candidate, *_ = plan_runs("4070ti")
            del canonical["compile_scope"], canonical["sdpa"]
            run = {"source_commit": "synthetic", "weights": {}}
            reference = run | {"status": "ok", "config": canonical}
            candidate = candidate | {"baseline_dir": root}
            record = root / "run.json"
            record.write_text(json.dumps(reference), encoding="utf-8")
            self.assertEqual(_baseline(candidate, run)[0], root)
            with self.assertRaisesRegex(ValueError, "source revision"):
                _baseline(candidate, run | {"source_commit": "different"})
            reference["config"]["sdpa"] = "flash"
            record.write_text(json.dumps(reference), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "canonical baseline"):
                _baseline(candidate, run)

    def test_remote_quality_experiment_can_use_baseline_for_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = plan_runs("4070ti")[1] | {"quality": "high", "overlap": 2, "baseline_dir": root}
            run = {"source_commit": "synthetic", "weights": {}}
            record = run | {"status": "ok", "config": plan_runs("4070ti")[0]}
            (root / "run.json").write_text(json.dumps(record), encoding="utf-8")
            reference_root, reference = _baseline(candidate, run)
            self.assertEqual(reference_root, root)
            self.assertEqual(reference["config"]["quality"], "highest")

    def test_remote_speedup_requires_matching_quality_settings(self):
        baseline_config, candidate_config, *_ = plan_runs("4070ti")
        environment = {"gpu": {"uuid": "synthetic"}}
        reference = {"config": baseline_config, "environment": environment}
        track = {"timing": {"median_seconds": 90}}
        candidate = {"config": candidate_config, "environment": environment}
        self.assertEqual(_reference_seconds(candidate, reference, track), 90)
        for key, value in (("quality", "high"), ("passes", 2), ("overlap", 2), ("precision", "fp16")):
            with self.subTest(key=key):
                experiment = candidate | {"config": candidate_config | {key: value}}
                self.assertIsNone(_reference_seconds(experiment, reference, track))

    def test_profile_directory_is_reserved_before_model_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"songs": [
                {"id": "Profile", "genre": "synthetic", "source": "source.wav"},
            ]}), encoding="utf-8")
            with patch("benchmarks.run.torch.cuda.is_available", return_value=False) as cuda_available:
                report = measure(plan_runs("4070ti")[0], manifest, root / "out")
            self.assertRegex(report["error"]["message"], "reserved.*Profile")
            cuda_available.assert_not_called()

    def test_profile_separates_sdpa_projections_and_ffn(self):
        class ProbeSeparator(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = SpectralAttention(8, 1, 2, 2)

            def _estimate(self, mixture):
                result = self.attention(mixture[:, None, :, :8])
                return mixture.unsqueeze(1).expand(-1, 3, -1, -1) * result.mean()

            def forward(self, mixture, features, passes):
                for _ in range(passes):
                    estimate = self._estimate(mixture)
                return estimate

        model = StemSeparator(
            AudioEncoder(EncoderConfig(dim=128, depth=1, heads=8)),
            {("vocals", "drums", "bass"): ProbeSeparator()},
            ("vocals", "drums", "bass", "other"),
            residual="other",
            passes=3,
            overlap=4,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.wav"
            save_wav(source, torch.zeros(2, 200), 44100)
            report = _profile(model, source, root / "profile")
        stages = report["timings"]
        self.assertNotIn("attention", stages)
        self.assertEqual(stages["sdpa"]["calls"], 4)
        self.assertEqual(stages["attention_projection"]["calls"], 8)
        self.assertEqual(stages["ffn"]["calls"], 12)
        self.assertTrue(report["sdpa_by_bias"]["biased"])
        self.assertTrue(report["sdpa_by_bias"]["unbiased"])

    def test_measure_writes_timed_and_boundary_outputs_using_wave_io(self):
        config = plan_runs("4070ti")[0] | {"profile": False}
        model = SimpleNamespace(
            device=torch.device("cpu"), encoder=torch.nn.Linear(1, 1, dtype=torch.bfloat16),
            overlap=4, passes=3, chunk_batch_size=1, _compile_mode="off", _compile_scope="both",
        )
        model.separate = Mock(side_effect=lambda audio, _: {stem: audio / 4 for stem in config["stems"]})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            timed = torch.full((2, 3620), 0.5)
            boundary = torch.full((2, 20), 0.25)
            save_wav(root / "timed.wav", timed, 20)
            save_wav(root / "boundary.wav", boundary, 20)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"songs": [
                {"id": "timed", "genre": "synthetic", "source": "timed.wav", "timing": [20, 3620]},
                {"id": "boundary", "genre": "synthetic", "source": "boundary.wav",
                 "regions": {"silence": [[0, 10]]}},
            ]}), encoding="utf-8")
            out = root / "out"
            with (
                patch("benchmarks.run.torch.cuda.is_available", return_value=True),
                patch("benchmarks.run.torch.cuda.current_device", return_value=0),
                patch("benchmarks.run.torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 4070 Ti"),
                patch("benchmarks.run.torch.cuda.get_device_capability", return_value=(8, 9)),
                patch("benchmarks.run.torch.cuda.synchronize"),
                patch("benchmarks.run._environment", return_value={"gpu": {"uuid": None}}),
                patch("benchmarks.run._weights", return_value={}),
                patch("benchmarks.run._DeviceMemory") as device_memory,
                patch("benchmarks.run._load_model", return_value=model),
            ):
                device_memory.return_value.report.return_value = {"peak_reserved_bytes": 100}
                report = measure(config, manifest, out)
            self.assertEqual(report["status"], "ok", report["error"])
            self.assertEqual(report["quality_status"], "numerical_only")
            timed_report, boundary_report = report["songs"]
            self.assertEqual(timed_report["timing"]["audio_seconds"], 180)
            self.assertEqual(len(timed_report["repeats"]), 3)
            self.assertEqual([args[0].shape[-1] for args, _ in model.separate.call_args_list],
                             [3600, 3600, 3600, 3600, 3620, 20])
            self.assertIsNone(boundary_report["timing"])
            other, rate = load_audio(out / timed_report["outputs"]["other"]["path"])
            self.assertEqual(rate, 20)
            torch.testing.assert_close(other, timed / 4)
            self.assertEqual(timed_report["stems"]["other"]["csdr"]["candidate"]["reason"], "missing_ground_truth")
