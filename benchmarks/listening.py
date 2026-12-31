"""Prepare blind A/B packets and import direct human listening reviews."""

import hashlib
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.metrics import STEMS
from stem_fission.audio import load_audio, save_wav


def _identity(value: dict) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _read_mapping(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


def _write_json(path: Path, value: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def _run_context(run: dict) -> dict:
    environment = run["environment"]
    gpu = environment["gpu"]
    return {
        "config": run["config"],
        "backend": run["actual_backend"],
        "host": environment["host"],
        "gpu": {field: gpu.get(field) for field in ("name", "device", "capability", "uuid", "driver")},
        "torch_cuda": environment["torch_cuda"],
        "packages": environment["packages"],
        "revision": run["source_commit"],
        "weights": {name: entry["sha256"] for name, entry in run["weights"].items()},
    }


def _comparisons(reference: Path, candidate: Path, manifest: Path):
    from benchmarks.run import _range, _songs, _validate_listening_reference

    roots = (reference.resolve(), candidate.resolve())
    if roots[0] == roots[1]:
        raise ValueError("listening comparisons require distinct reference and candidate runs")
    runs = [_read_mapping(root / "run.json") for root in roots]
    if any(run["status"] != "ok" for run in runs):
        raise ValueError("listening comparisons require two successful benchmark runs")
    _validate_listening_reference(*runs)
    if runs[1]["manifest"]["sha256"] != _file_hash(manifest):
        raise ValueError("the candidate run's manifest has changed")

    songs = _songs(manifest)
    song_ids = {song["id"] for song in songs}
    tracks_by_run = [{track["id"]: track for track in run["songs"]} for run in runs]
    if any(len(tracks) != len(run["songs"]) for tracks, run in zip(tracks_by_run, runs)):
        raise ValueError("benchmark runs must not contain duplicate songs")
    if not song_ids <= tracks_by_run[0].keys() or tracks_by_run[1].keys() != song_ids:
        raise ValueError("the reference must cover the manifest songs and the candidate must match them")
    context = dict(zip(("reference", "candidate"), map(_run_context, runs)))

    for song in songs:
        name = song["id"]
        reference_track, candidate_track = (tracks[name] for tracks in tracks_by_run)
        format_keys = ("sample_rate", "channels", "samples")
        audio_format = {field: reference_track[field] for field in format_keys}
        source_hash = reference_track["source"]["sha256"]
        if (source_hash != candidate_track["source"]["sha256"]
                or reference_track["timing_range"] != candidate_track["timing_range"]
                or audio_format != {field: candidate_track[field] for field in format_keys}):
            raise ValueError(f"{name}: reference and candidate tracks are not aligned")

        regions = song.get("regions", {})
        ranges = dict.fromkeys(tuple(_range(bounds, audio_format["samples"]))
                               for kind in ("listening", "silence", "reverb") for bounds in regions.get(kind, []))
        if not ranges:
            raise ValueError(f"{name}: the manifest must specify at least one listening region")
        tracks = (reference_track, candidate_track)
        if any(set(track["outputs"]) != set(STEMS) for track in tracks):
            raise ValueError(f"{name}: both runs must provide all four full-track stems")
        for stem in STEMS:
            paths = []
            hashes = {}
            for role, root, track in zip(("reference", "candidate"), roots, tracks):
                output = track["outputs"][stem]
                path = (root / output["path"]).resolve()
                if not path.is_relative_to(root) or path.suffix.lower() != ".wav":
                    raise ValueError(f"{name}/{stem}: invalid run output path {path}")
                digest = _file_hash(path)
                if digest != output["sha256"]:
                    raise ValueError(f"{name}/{stem}: {role} output has changed: {path}")
                hashes[role] = digest
                paths.append(path)
            for start, end in ranges:
                comparison = {"protocol": 2, "runs": context, "song": name, "source_sha256": source_hash,
                              "range": [start, end], "stem": stem, "input_sha256": hashes, **audio_format}
                yield comparison, paths


def _pair_id(comparison: dict, a_is: str, audio_sha256: dict[str, str]) -> str:
    if a_is not in {"reference", "candidate"}:
        raise ValueError("invalid A/B order in listening key")
    return _identity({"comparison": comparison, "a_is": a_is, "audio_sha256": audio_sha256})


def _pair_hashes(directory: Path) -> dict[str, str]:
    return {side: _file_hash(directory / f"{side}.wav") for side in ("A", "B")}


def _key_index(key: dict) -> dict:
    pairs = {}
    for pair_id, pair in key.items():
        comparison = pair["comparison"]
        content_id = _identity(comparison)
        if pair_id != _pair_id(comparison, pair["a_is"], pair["audio_sha256"]) or content_id in pairs:
            raise ValueError("invalid comparison ID in listening key")
        pairs[content_id] = (pair_id, pair)
    return pairs


def prepare_pairs(reference: Path, candidate: Path, manifest: Path, out: Path) -> list[str]:
    """Build a packet from two run directories. Share only the generated ``listen`` folder."""
    comparisons = list(_comparisons(reference, candidate, manifest))
    key_path = out / "key.json"
    previous = _key_index(_read_mapping(key_path)) if key_path.exists() else {}
    packet = out / "listen"
    packet.mkdir(parents=True, exist_ok=True)
    current = {}
    loaded = None
    for comparison, paths in comparisons:
        content_id = _identity(comparison)
        if content_id in previous:
            pair_id, pair = previous[content_id]
            if _pair_hashes(packet / pair_id) != pair["audio_sha256"]:
                raise ValueError(f"exported listener audio has changed for {pair_id}")
        else:
            shape = (comparison["channels"], comparison["samples"])
            sample_rate = comparison["sample_rate"]
            if loaded != (paths, shape, sample_rate):
                audio = []
                for path in paths:
                    waveform, rate = load_audio(path)
                    if waveform.shape != shape or rate != sample_rate:
                        raise ValueError(f"run output is not aligned with its track: {path}")
                    audio.append(waveform)
                loaded = (paths, shape, sample_rate)
            start, end = comparison["range"]
            clips = [waveform[:, start:end] for waveform in audio]
            peaks = [clip.abs().max().item() for clip in clips]
            if not all(math.isfinite(peak) for peak in peaks):
                raise ValueError(f"nonfinite samples in {comparison['song']}/{comparison['stem']} at {start}:{end}")
            peak = max(peaks)
            gain = 0.95 / peak if peak > 0.95 else 1.0
            a_is = random.choice(("reference", "candidate"))
            ordered = clips if a_is == "reference" else reversed(clips)
            with TemporaryDirectory(dir=out) as directory:
                staged = Path(directory) / "pair"
                staged.mkdir()
                for side, clip in zip(("A", "B"), ordered):
                    save_wav(staged / f"{side}.wav", clip * gain, sample_rate)
                hashes = _pair_hashes(staged)
                pair_id = _pair_id(comparison, a_is, hashes)
                destination = packet / pair_id
                if not destination.exists():
                    staged.rename(destination)
                elif _pair_hashes(destination) != hashes:
                    raise ValueError(f"exported listener audio has changed for {pair_id}")
            pair = {"comparison": comparison, "a_is": a_is, "gain": gain, "audio_sha256": hashes}
        current[pair_id] = pair

    (packet / "instructions.txt").write_text(
        "For each ID in review-template.json, listen to both A.wav and B.wav in its folder.\n"
        "Set listened_a and listened_b to true after hearing each file.\n"
        "Set preference to A or B for the better clip, same for no audible difference, or unsure to listen again.\n"
        "In notes, describe what you heard. Listen for sibilance, cymbal decay, pumping, ringing, or leakage.\n"
        "Save your completed review as a separate JSON file and return it.\n",
        encoding="utf-8",
    )
    _write_json(packet / "review-template.json", {
        pair_id: {field: pair["comparison"][field] for field in ("song", "stem", "range")}
        | {"listened_a": None, "listened_b": None, "preference": None, "notes": ""}
        for pair_id, pair in current.items()
    })
    _write_json(key_path, current)
    return list(current)


def read_reviews(reference: Path, candidate: Path, manifest: Path, out: Path, reviews: Path) -> tuple[list[str], dict]:
    """Validate the saved packet against both live runs and map submitted A/B votes to their roles."""
    comparisons = list(_comparisons(reference, candidate, manifest))
    keys = _key_index(_read_mapping(out / "key.json"))
    submissions = _read_mapping(reviews)
    if {_identity(comparison) for comparison, _ in comparisons} != keys.keys():
        raise ValueError("listening packet does not match the current run outputs")
    expected = []
    accepted = {}
    for comparison, _ in comparisons:
        pair_id, pair = keys[_identity(comparison)]
        expected.append(pair_id)
        review = submissions.get(pair_id)
        if not isinstance(review, dict):
            continue
        try:
            if _pair_hashes(out / "listen" / pair_id) != pair["audio_sha256"]:
                continue
        except FileNotFoundError:
            continue
        a_is = pair["a_is"]
        b_is = "candidate" if a_is == "reference" else "reference"
        vote = review.get("preference")
        if vote == "A":
            vote = a_is
        elif vote == "B":
            vote = b_is
        elif vote not in ("same", "unsure"):
            vote = None
        accepted[pair_id] = review | {"preference": vote}
    return expected, accepted


def listening_status(expected: list[str], reviews: dict) -> str:
    """Summarize mapped reviews, giving any confirmed worsening first priority."""
    votes = []
    for pair_id in expected:
        review = reviews.get(pair_id)
        vote = None
        if isinstance(review, dict) and review.get("listened_a") is True and review.get("listened_b") is True:
            notes = review.get("notes")
            if isinstance(notes, str) and notes.strip():
                preference = review.get("preference")
                if preference in ("reference", "candidate", "same", "unsure"):
                    vote = preference
        votes.append(vote)
    if "reference" in votes:
        return "rejected"
    if not votes or None in votes:
        return "pending"
    if "unsure" in votes:
        return "retry"
    return "confirmed"
