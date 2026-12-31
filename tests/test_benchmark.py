import unittest
from unittest.mock import Mock

from benchmarks.run import baseline_report, load_for_run, plan_runs, validate_run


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
                self.assertEqual([run["chunk_batch_size"] for run in runs if run["quant"] == "none"], batches)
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
