import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.listening import listening_status, prepare_pairs, read_reviews
from benchmarks.run import assess_candidate, plan_runs
from stem_fission.audio import load_audio, save_wav


def _review(preference):
    return {"listened_a": True, "listened_b": True, "preference": preference, "notes": "Softer cymbal tail."}


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ListeningTests(unittest.TestCase):
    def test_human_review_required(self):
        ok = _review("same")
        unsure = _review("unsure")
        worse = _review("reference")
        self.assertEqual(listening_status([], {}), "pending")
        self.assertEqual(listening_status(["a", "b"], {"a": ok}), "pending")
        self.assertEqual(listening_status(["new"], {"old": ok}), "pending")
        self.assertEqual(listening_status(["a"], {"a": unsure}), "retry")
        self.assertEqual(listening_status(["a"], {"a": worse}), "rejected")
        self.assertEqual(listening_status(["a"], {"a": ok}), "confirmed")
        self.assertEqual(listening_status(["a", "b"], {"a": unsure}), "pending")
        self.assertEqual(listening_status(["a", "b", "c"], {"a": unsure, "b": worse}), "rejected")
        self.assertEqual(listening_status(["a", "b"], {"a": ok, "b": _review("candidate")}), "confirmed")

    def test_numeric_pass_cannot_approve(self):
        run = {"status": "ok"}
        ok = _review("candidate")
        for reviews in ({}, {"x": ok | {"listened_b": False}},
                        {"x": ok | {"notes": " \t"}}, {"x": ok | {"listened_a": 1}},
                        {"x": ok | {"preference": "A"}}, {"x": []}):
            with self.subTest(reviews=reviews):
                result = assess_candidate(run, ["x"], reviews, criteria_failed=[], evidence_missing=[])
                self.assertEqual(result["status"], "pending")
                self.assertEqual(result["listening_status"], "pending")
        good = assess_candidate(run, ["x"], {"x": ok}, criteria_failed=[], evidence_missing=[])
        self.assertEqual(good["status"], "approved")

    def test_assessment_records_other_gates(self):
        run = {"status": "ok"}
        reviews = {"x": _review("same")}
        result = assess_candidate(run, ["x"], reviews, criteria_failed=["speedup"], evidence_missing=["csdr"])
        self.assertEqual(result, {"status": "rejected", "listening_status": "confirmed",
                                  "criteria_failed": ["speedup"], "evidence_missing": ["csdr"]})
        result = assess_candidate(run, ["x"], reviews, criteria_failed=[], evidence_missing=["csdr"])
        self.assertEqual(result["status"], "pending")
        result = assess_candidate({"status": "error"}, ["x"], reviews, criteria_failed=[], evidence_missing=[])
        self.assertEqual(result["listening_status"], "unevaluated")
        self.assertEqual(result["status"], "unevaluated")


class BlindPairTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "manifest.json"
        self.regions = {"listening": [[1, 4]], "silence": [[0, 1]], "reverb": [[1, 4]]}
        _write_json(self.manifest, {"songs": [
            {"id": "track", "genre": "synthetic", "source": "mix.wav", "regions": self.regions}
        ]})
        self.out = self.root / "review"
        self.reference = self.root / "reference"
        self.candidate = self.root / "candidate"
        for run, samples, batch in ((self.reference, [0.0, 0.5, 2.0, -1.0, 0.25], 1),
                                   (self.candidate, [0.0, 0.25, 1.0, -0.5, 0.125], 2)):
            run.mkdir()
            outputs = {}
            for stem in ("vocals", "drums", "bass", "other"):
                path = run / f"{stem}.wav"
                save_wav(path, torch.tensor([samples]), 8000)
                outputs[stem] = {"path": path.name, "sha256": _sha256(path)}
            config = plan_runs("4070ti")[batch - 1]
            _write_json(run / "run.json", {
                "status": "ok",
                "manifest": {"sha256": _sha256(self.manifest)},
                "source_commit": "test-revision",
                "config": config,
                "environment": {
                    "host": "synthetic", "gpu": {"name": "NVIDIA GeForce RTX 4070 Ti", "device": "cuda:0",
                                                  "capability": [8, 9], "uuid": "GPU-test"},
                    "torch_cuda": "12.8", "packages": {"torch": "2.11.0", "torchaudio": "2.11.0"},
                },
                "actual_backend": {"precision": "torch.bfloat16", "passes": 3, "overlap": 4,
                                   "chunk_batch_size": batch, "compile": "off", "quant": "none"},
                "weights": {"encoder.pt": {"sha256": "test-weight-hash"}},
                "songs": [{"id": "track", "source": {"sha256": "source-a"}, "samples": 5,
                           "sample_rate": 8000, "channels": 1, "timing_range": None, "outputs": outputs}],
            })

    def _record_output_change(self, stem, samples, rate=8000):
        path = self.candidate / f"{stem}.wav"
        save_wav(path, torch.tensor([samples]), rate)
        record = self.candidate / "run.json"
        run = json.loads(record.read_text(encoding="utf-8"))
        run["songs"][0]["outputs"][stem]["sha256"] = _sha256(path)
        _write_json(record, run)

    def test_blind_pairs(self):
        with patch("benchmarks.listening.random.choice", return_value="reference"):
            expected = prepare_pairs(self.reference, self.candidate, self.manifest, self.out)
        self.assertEqual(len(set(expected)), 8)
        packet = self.out / "listen"
        self.assertTrue((self.out / "key.json").is_file())
        self.assertEqual({path.name for path in packet.iterdir()},
                         set(expected) | {"instructions.txt", "review-template.json"})
        template = json.loads((packet / "review-template.json").read_text(encoding="utf-8"))
        self.assertEqual(set(template), set(expected))
        self.assertEqual({(row["stem"], tuple(row["range"])) for row in template.values()}, {
            (stem, bounds) for stem in ("vocals", "drums", "bass", "other") for bounds in ((1, 4), (0, 1))
        })
        blank_review = {"listened_a": None, "listened_b": None, "preference": None, "notes": ""}
        for row in template.values():
            self.assertEqual(row, blank_review | {"song": "track", "stem": row["stem"], "range": row["range"]})
        listening_ids = []
        for pair_id in expected:
            a, rate = load_audio(packet / pair_id / "A.wav")
            b, b_rate = load_audio(packet / pair_id / "B.wav")
            self.assertEqual((rate, b_rate), (8000, 8000))
            self.assertEqual(a.shape, b.shape)
            if a.shape[-1] == 3:
                listening_ids.append(pair_id)
                torch.testing.assert_close(a, torch.tensor([[0.2375, 0.95, -0.475]]))
                torch.testing.assert_close(b, torch.tensor([[0.11875, 0.475, -0.2375]]))
            else:
                self.assertEqual(a.shape[-1], 1)
                self.assertEqual(b.shape[-1], 1)
        self.assertEqual(len(listening_ids), 4)

        submitted = self.root / "reviews.json"
        _write_json(submitted, {pair_id: _review("A") for pair_id in expected})
        ids, normalized = read_reviews(self.reference, self.candidate, self.manifest, self.out, submitted)
        self.assertEqual(ids, expected)
        self.assertEqual(listening_status(ids, normalized), "rejected")

        flipped = self.root / "flipped"
        with patch("benchmarks.listening.random.choice", return_value="candidate"):
            self.assertEqual(prepare_pairs(self.reference, self.candidate, self.manifest, self.out), expected)
            reversed_ids = prepare_pairs(self.reference, self.candidate, self.manifest, flipped)
        self.assertTrue(set(expected).isdisjoint(reversed_ids))
        flipped_folder = flipped / "listen" / reversed_ids[expected.index(listening_ids[0])]
        torch.testing.assert_close(load_audio(flipped_folder / "A.wav")[0], torch.tensor([[0.11875, 0.475, -0.2375]]))
        torch.testing.assert_close(load_audio(flipped_folder / "B.wav")[0], torch.tensor([[0.2375, 0.95, -0.475]]))
        _write_json(submitted, {pair_id: _review("B") for pair_id in reversed_ids})
        ids, normalized = read_reviews(self.reference, self.candidate, self.manifest, flipped, submitted)
        self.assertEqual(listening_status(ids, normalized), "rejected")
        _write_json(submitted, {pair_id: _review("A") for pair_id in reversed_ids})
        ids, normalized = read_reviews(self.reference, self.candidate, self.manifest, flipped, submitted)
        self.assertEqual(listening_status(ids, normalized), "confirmed")

        self._record_output_change("other", [0.0, 0.25, 1.0, -0.25, 0.125])
        with self.assertRaises(ValueError):
            read_reviews(self.reference, self.candidate, self.manifest, flipped, submitted)
        with patch("benchmarks.listening.random.choice", return_value="candidate"):
            changed = prepare_pairs(self.reference, self.candidate, self.manifest, flipped)
        self.assertEqual(len(set(reversed_ids) - set(changed)), 2)
        ids, normalized = read_reviews(self.reference, self.candidate, self.manifest, flipped, submitted)
        self.assertEqual(listening_status(ids, normalized), "pending")

    def test_tampered_listener_audio_cannot_confirm(self):
        ids = prepare_pairs(self.reference, self.candidate, self.manifest, self.out)
        submitted = self.root / "reviews.json"
        _write_json(submitted, {pair_id: _review("same") for pair_id in ids})
        audio = self.out / "listen" / ids[0] / "B.wav"
        save_wav(audio, torch.tensor([[0.1]]), 8000)
        expected, reviews = read_reviews(self.reference, self.candidate, self.manifest, self.out, submitted)
        self.assertEqual(ids, expected)
        self.assertEqual(listening_status(expected, reviews), "pending")
        with self.assertRaises(ValueError):
            prepare_pairs(self.reference, self.candidate, self.manifest, self.out)

    def test_import_revalidates_run_settings(self):
        ids = prepare_pairs(self.reference, self.candidate, self.manifest, self.out)
        submitted = self.root / "reviews.json"
        _write_json(submitted, {pair_id: _review("same") for pair_id in ids})
        record = self.candidate / "run.json"
        run = json.loads(record.read_text(encoding="utf-8"))
        run["actual_backend"]["chunk_batch_size"] = 4
        _write_json(record, run)
        with self.assertRaisesRegex(ValueError, "current run outputs"):
            read_reviews(self.reference, self.candidate, self.manifest, self.out, submitted)

    def test_comparison_requires_real_reference_and_candidate_roles(self):
        ids = prepare_pairs(self.reference, self.candidate, self.manifest, self.out)
        submitted = self.root / "reviews.json"
        _write_json(submitted, {pair_id: _review("same") for pair_id in ids})
        for reference, candidate in ((self.candidate, self.candidate), (self.reference, self.reference),
                                     (self.candidate, self.reference)):
            with self.subTest(reference=reference, candidate=candidate):
                with self.assertRaises(ValueError):
                    prepare_pairs(reference, candidate, self.manifest, self.out)
                with self.assertRaises(ValueError):
                    read_reviews(reference, candidate, self.manifest, self.out, submitted)
        path = self.reference / "run.json"
        reference = json.loads(path.read_text(encoding="utf-8"))
        for field, value in (("config", reference["config"] | {"compile": "whole"}),
                             ("actual_backend", reference["actual_backend"] | {"chunk_batch_size": 2}),
                             ("source_commit", "different-revision"),
                             ("weights", {"encoder.pt": {"sha256": "another-hash"}})):
            with self.subTest(field=field):
                _write_json(path, reference | {field: value})
                with self.assertRaises(ValueError):
                    prepare_pairs(self.reference, self.candidate, self.manifest, self.out)
                with self.assertRaises(ValueError):
                    read_reviews(self.reference, self.candidate, self.manifest, self.out, submitted)

    def test_requires_same_device_reference_except_for_laptop(self):
        path = self.candidate / "run.json"
        candidate = json.loads(path.read_text(encoding="utf-8"))
        environment = candidate["environment"]
        gpu = environment["gpu"] | {"uuid": "GPU-different"}
        _write_json(path, candidate | {"environment": environment | {"gpu": gpu}})
        with self.assertRaisesRegex(ValueError, "same GPU"):
            prepare_pairs(self.reference, self.candidate, self.manifest, self.out)

        gpu |= {"name": "NVIDIA GeForce RTX 5060 Laptop GPU", "capability": [12, 0]}
        _write_json(path, candidate | {"config": plan_runs("5060-laptop")[0],
                                       "environment": environment | {"gpu": gpu}})
        self.assertEqual(len(prepare_pairs(self.reference, self.candidate, self.manifest, self.out)), 8)

        path = self.reference / "run.json"
        reference = json.loads(path.read_text(encoding="utf-8"))
        gpu = reference["environment"]["gpu"] | {"name": "NVIDIA RTX A6000", "capability": [8, 6]}
        _write_json(path, reference | {"config": plan_runs("a6000")[0],
                                       "environment": reference["environment"] | {"gpu": gpu}})
        with self.assertRaisesRegex(ValueError, "4070ti"):
            prepare_pairs(self.reference, self.candidate, self.manifest, self.out)

    def test_versions_change_comparison_identity(self):
        ids = prepare_pairs(self.reference, self.candidate, self.manifest, self.out)
        path = self.candidate / "run.json"
        candidate = json.loads(path.read_text(encoding="utf-8"))
        for environment in (candidate["environment"] | {"torch_cuda": "13.2"},
                            candidate["environment"] | {"packages": {"torch": "2.12.0"}}):
            with self.subTest(environment=environment):
                _write_json(path, candidate | {"environment": environment})
                regenerated = prepare_pairs(self.reference, self.candidate, self.manifest, self.out)
                self.assertTrue(set(ids).isdisjoint(regenerated))

    def test_rendered_audio_changes_comparison_identity(self):
        def changed_render(path, waveform, rate):
            save_wav(path, waveform + 0.01, rate)

        regenerated = self.root / "regenerated"
        with patch("benchmarks.listening.random.choice", return_value="reference"):
            ids = prepare_pairs(self.reference, self.candidate, self.manifest, self.out)
            with patch("benchmarks.listening.save_wav", side_effect=changed_render):
                regenerated_ids = prepare_pairs(self.reference, self.candidate, self.manifest, regenerated)
        self.assertTrue(set(ids).isdisjoint(regenerated_ids))
        submitted = self.root / "reviews.json"
        _write_json(submitted, {pair_id: _review("same") for pair_id in ids})
        expected, reviews = read_reviews(self.reference, self.candidate, self.manifest, regenerated, submitted)
        self.assertEqual(listening_status(expected, reviews), "pending")

    def test_reference_may_cover_more_songs_than_candidate(self):
        record = self.reference / "run.json"
        run = json.loads(record.read_text(encoding="utf-8"))
        run["songs"].append({"id": "unavailable-to-candidate"})
        _write_json(record, run)
        self.assertEqual(len(prepare_pairs(self.reference, self.candidate, self.manifest, self.out)), 8)

    def test_requires_all_four_stems(self):
        record = self.candidate / "run.json"
        run = json.loads(record.read_text(encoding="utf-8"))
        del run["songs"][0]["outputs"]["other"]
        _write_json(record, run)
        with self.assertRaisesRegex(ValueError, "all four"):
            prepare_pairs(self.reference, self.candidate, self.manifest, self.out)

    def test_requires_aligned_current_run_outputs(self):
        path = self.candidate / "other.wav"
        save_wav(path, torch.tensor([[0.1] * 5]), 8000)
        with self.assertRaisesRegex(ValueError, "has changed"):
            prepare_pairs(self.reference, self.candidate, self.manifest, self.out)
        self._record_output_change("other", [0.1] * 5, rate=16000)
        with self.assertRaisesRegex(ValueError, "aligned"):
            prepare_pairs(self.reference, self.candidate, self.manifest, self.out)


if __name__ == "__main__":
    unittest.main()
