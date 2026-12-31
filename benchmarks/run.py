"""Plan, time, and diagnose isolated GPU benchmark runs."""

import csv
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, is_dataclass
from functools import wraps
from pathlib import Path
from statistics import median
from typing import TypeVar
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmarks.listening import listening_status
from benchmarks.metrics import CSDR_VERSION, STEMS, compare, csdr, rms_dbfs, summarize_csdr
from stem_fission import encoder
from stem_fission.audio import load_audio, save_wav
from stem_fission.models import MODELS
from stem_fission.optimization import COMPILE_MODES, COMPILE_SCOPES, configure_compile
from stem_fission.pipeline import CHUNK_LENGTH, QUALITY, SAMPLE_RATE, StemSeparator


_DEVICES = {
    "4070ti": ("GeForce RTX 4070 Ti", (8, 9)),
    "5060-laptop": ("GeForce RTX 5060 Laptop GPU", (12, 0)),
    "a6000": ("RTX A6000", (8, 6)),
}
_CANDIDATES = {
    "4070ti": (("none", 1), ("none", 2), ("none", 4), ("fp8", 1)),
    "5060-laptop": (("mxfp8", 1), ("mxfp8", 2), ("fp8", 1), ("fp8", 2)),
    "a6000": (("none", 1), ("none", 2), ("none", 4), ("none", 8), ("int8", 1)),
}
_QUALITY_SETTINGS = ("quality", "passes", "overlap")
_SDPA_BACKENDS = {"flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}
_SDPA_OPERATORS = {"flash": "aten::_scaled_dot_product_flash_attention",
                   "cudnn": "aten::_scaled_dot_product_cudnn_attention"}
_OPTIMIZATION_DEFAULTS = {"compile_scope": "both", "sdpa": "auto"}
_T = TypeVar("_T")


def validate_run(target: str, quant: str, baseline: bool) -> None:
    if target not in _CANDIDATES:
        raise ValueError(f"Unknown benchmark target {target!r}")
    if target == "5060-laptop" and (baseline or quant == "none"):
        raise ValueError("The RTX 5060 Laptop skips the original Large baseline and requires MXFP8 or FP8")
    if not any(quant == candidate for candidate, _ in _CANDIDATES[target]):
        raise ValueError(f"Unsupported benchmark quantization {quant!r} for {target}")
    if baseline and quant != "none":
        raise ValueError("The baseline requires quant='none'")


def validate_device(target: str, name: str, capability: tuple[int, int]) -> None:
    if target not in _DEVICES:
        raise ValueError(f"Unknown benchmark target {target!r}")
    expected_name, expected_capability = _DEVICES[target]
    if name.removeprefix("NVIDIA ") != expected_name or capability != expected_capability:
        raise ValueError(
            f"{target} requires {expected_name} (SM {expected_capability[0]}.{expected_capability[1]}), "
            f"got {name} (SM {capability[0]}.{capability[1]})"
        )


def load_for_run(config: dict, device_name: str, capability: tuple[int, int], loader: Callable[[], _T]) -> _T:
    """Validate a planned or manual request before invoking its model loader."""
    target = config["target"]
    validate_run(target, config["quant"], config["baseline"])
    validate_device(target, device_name, capability)
    return loader()


def plan_runs(target: str) -> list[dict]:
    """Return ordered candidates for a target, subject to measured GPU support."""
    if target not in _CANDIDATES:
        raise ValueError(f"Unknown benchmark target {target!r}")
    runs = []
    for quant, batch_size in _CANDIDATES[target]:
        baseline = quant == "none" and batch_size == 1
        validate_run(target, quant, baseline)
        runs.append(
            {
                "target": target,
                "model": "v1-Large",
                "quality": "highest",
                "precision": "bf16",
                "stems": ("vocals", "drums", "bass", "other"),
                "passes": 3,
                "overlap": 4,
                "compile": "off",
                **_OPTIMIZATION_DEFAULTS,
                "chunk_batch_size": batch_size,
                "quant": quant,
                "baseline": baseline,
            }
        )
    if runs[0]["baseline"]:
        candidate = runs[0] | {"baseline": False}
        runs.extend(candidate | {"compile": mode, "compile_scope": scope}
                    for mode in COMPILE_MODES[1:] for scope in COMPILE_SCOPES)
        runs.extend(candidate | {"sdpa": backend} for backend in _SDPA_BACKENDS)
        runs.extend(candidate | changes for changes in ({"precision": "fp16"}, {"passes": 2}, {"overlap": 2}))
    return runs


def _sdpa_context(backend: str):
    return nullcontext() if backend == "auto" else sdpa_kernel(_SDPA_BACKENDS[backend])


def _unsupported_sdpa(backend: str, error: Exception) -> bool:
    return backend in _SDPA_BACKENDS and any(
        text in str(error).lower() for text in
        ("no available kernel", "no viable backend", "no execution plans support the graph")
    )


def baseline_report(target: str) -> dict | None:
    """Return the unmeasured baseline record for the laptop."""
    if target == "5060-laptop":
        return {
            "status": "skipped",
            "reason": "user_reported_vram_spill",
            "note": "수십 분",
            "seconds": None,
            "speedup": None,
        }
    return None


def timing_summary(audio_seconds: float, e2e_seconds: list[float], baseline_seconds: float | None = None) -> dict:
    seconds = median(e2e_seconds)
    return {
        "audio_seconds": audio_seconds,
        "median_seconds": seconds,
        "rtf": seconds / audio_seconds,
        "realtime_factor": audio_seconds / seconds,
        "speedup": None if baseline_seconds is None else baseline_seconds / seconds,
    }


def assess_candidate(
    run: dict, expected: list[str], reviews: dict, *, criteria_failed: list[str], evidence_missing: list[str],
) -> dict:
    """Combine a completed run's performance gates and normalized human reviews."""
    if run.get("status") != "ok":
        listening = status = "unevaluated"
    else:
        listening = listening_status(expected, reviews)
        if listening == "rejected" or criteria_failed:
            status = "rejected"
        elif listening == "confirmed" and not evidence_missing:
            status = "approved"
        else:
            status = "pending"
    return {"status": status, "listening_status": listening,
            "criteria_failed": criteria_failed, "evidence_missing": evidence_missing}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _digest(path: Path) -> dict:
    with path.open("rb") as file:
        return {"path": str(path), "sha256": hashlib.file_digest(file, "sha256").hexdigest()}


def _capture(*args: str, cwd: Path | None = None) -> str | None:
    try:
        return subprocess.check_output(args, cwd=cwd, stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _environment(device: torch.device, name: str, capability: tuple[int, int]) -> dict:
    free, total = torch.cuda.mem_get_info(device)
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid) if getattr(props, "uuid", None) is not None else None
    metadata = _capture("nvidia-smi", "--query-gpu=uuid,driver_version,pstate,power.draw,power.limit",
                        "--format=csv,noheader,nounits")
    rows = [row for row in csv.reader((metadata or "").splitlines(), skipinitialspace=True) if len(row) == 5]
    details = next((row for row in rows if uuid and row[0].removeprefix("GPU-") == uuid.removeprefix("GPU-")), None)
    # With a single visible physical GPU its metadata is unambiguous even on
    # PyTorch builds that do not expose a UUID.
    if details is None and uuid is None and len(rows) == 1:
        details = rows[0]
    return {
        "host": platform.node(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _version(name) for name in
                     ("torch", "torchaudio", "torchcodec", "triton", "triton-windows", "torchao")},
        "torch_cuda": torch.version.cuda,
        "gpu": {
            "device": str(device),
            "name": name,
            "capability": capability,
            "uuid": details[0] if details else uuid,
            "driver": details[1] if details else None,
            "pstate": details[2] if details else None,
            "power_draw_watts": details[3] if details else None,
            "power_limit_watts": details[4] if details else None,
            "free_before_bytes": free,
            "total_bytes": total,
        },
    }


def _weights_path(config: dict) -> Path:
    return Path(config.get("weights_dir") or Path(torch.hub.get_dir()) / "checkpoints").resolve()


def _weights(config: dict, directory: Path) -> dict:
    model = MODELS[config["model"]]
    names = [model.encoder_weights, *(path for stems, path in model.separator_weights.items()
                                     if model.residual in config["stems"] or set(stems).intersection(config["stems"]))]
    return {name: _digest(directory / name) for name in names}


def _validate_config(config: dict) -> None:
    target = config["target"]
    validate_run(target, config["quant"], config["baseline"])
    if config["baseline"]:
        canonical = plan_runs(target)[0]
        values = config | {"stems": tuple(config.get("stems", ()))}
        if any(values.get(key) != value for key, value in canonical.items()):
            raise ValueError("baseline=True requires the canonical baseline configuration")
    preset_passes, preset_overlap = QUALITY[config["quality"]]
    if config["passes"] not in (preset_passes, min(2, preset_passes)):
        raise ValueError("passes must match the selected quality preset or use the two-pass experiment")
    if config["overlap"] not in (preset_overlap, 2):
        raise ValueError("overlap must match the selected quality preset or use the overlap-two experiment")
    if tuple(config["stems"]) != STEMS:
        raise ValueError("the benchmark requires all four stems in canonical order")
    if config["precision"] not in {"bf16", "fp16"}:
        raise ValueError("precision must be bf16 or fp16")
    if config["compile"] not in COMPILE_MODES or config["compile_scope"] not in COMPILE_SCOPES:
        raise ValueError("unsupported compile mode or scope")
    if config["sdpa"] != "auto" and config["sdpa"] not in _SDPA_BACKENDS:
        raise ValueError("sdpa must be auto, flash, or cudnn")
    if type(config["chunk_batch_size"]) is not int or config["chunk_batch_size"] < 1:
        raise ValueError("chunk_batch_size must be a positive integer")
    if config["quant"] != "none":
        raise ValueError("this benchmark loader has not enabled the requested optimization")


def _load_model(config: dict, device: torch.device, weights_dir: Path) -> StemSeparator:
    model = StemSeparator.from_pretrained(
        config["model"],
        quality=config["quality"],
        stems=config["stems"],
        device=device,
        dtype=torch.bfloat16 if config["precision"] == "bf16" else torch.float16,
        weights_dir=weights_dir,
        chunk_batch_size=config["chunk_batch_size"],
    )
    model.passes = config["passes"]
    model.overlap = config["overlap"]
    if config["compile"] != "off":
        configure_compile(model, config["compile"], config["compile_scope"])
    return model


def _actual_backend(model: StemSeparator, sdpa: str) -> dict:
    return {
        "precision": str(next(model.encoder.parameters()).dtype),
        "passes": model.passes,
        "overlap": model.overlap,
        "chunk_batch_size": model.chunk_batch_size,
        "compile": model._compile_mode,
        "compile_scope": model._compile_scope,
        "quant": "none",
        "sdpa": sdpa,
        "sdpa_operators": None,
        "sdpa_by_bias": None,
        "sdpa_device_kernels": None,
    }


class _DeviceMemory:
    """Sample device-wide usage alongside allocator peaks for this run."""

    interval_seconds = 0.1

    def __init__(self, device: torch.device):
        self.device = device
        self.peak = None
        self.sample_error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample_loop, daemon=True)

    def _sample(self) -> None:
        try:
            free, total = torch.cuda.mem_get_info(self.device)
            self.peak = max(self.peak or 0, total - free)
        except (OSError, RuntimeError) as error:
            self.sample_error = str(error)

    def _sample_loop(self) -> None:
        while not self.stop.wait(self.interval_seconds):
            self._sample()

    def __enter__(self):
        torch.cuda.reset_peak_memory_stats(self.device)
        self._sample()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self._sample()

    def report(self) -> dict:
        return {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            "device_peak_sampled_bytes": self.peak,
            "device_sampling_interval_seconds": self.interval_seconds,
            "device_sample_error": self.sample_error,
        }


def _range(value: list[int], samples: int) -> list[int]:
    if (not isinstance(value, list) or len(value) != 2 or any(type(x) is not int for x in value)
            or not 0 <= value[0] < value[1] <= samples):
        raise ValueError(f"invalid sample range {value!r} for {samples} samples")
    return value


def _songs(manifest: Path) -> list[dict]:
    songs = _read_json(manifest)["songs"]
    if not songs:
        raise ValueError("manifest must contain at least one song")
    ids = set()
    for song in songs:
        name = song["id"]
        if name.lower() == "profile":
            raise ValueError(f"reserved song ID {name!r}")
        if not re.fullmatch("[A-Za-z0-9_-]+", name) or name.lower() in ids:
            raise ValueError(f"invalid or duplicate song ID {name!r}")
        ids.add(name.lower())
        if not song["genre"]:
            raise ValueError(f"{name}: missing genre")
        unknown = set(song.get("regions", {})) - {"listening", "silence", "reverb"}
        if unknown:
            raise ValueError(f"{name}: unknown region types {sorted(unknown)}")
        unknown = set(song.get("truth", {})) - set(STEMS)
        if unknown:
            raise ValueError(f"{name}: unknown truth stems {sorted(unknown)}")
    return songs


def _wav_paths(directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    return {stem: directory / f"{stem}.wav" for stem in STEMS}


class _NonfiniteOutput(ValueError):
    def __init__(self, counts: dict):
        super().__init__(f"output contains nonfinite samples: {counts}")
        self.counts = counts


def _compiler_snapshot() -> tuple[int, list]:
    from torch._dynamo.utils import get_compilation_metrics, graph_break_reasons

    return len(graph_break_reasons), get_compilation_metrics()


def _compiler_diagnostics(before: tuple[int, list]) -> dict:
    from torch._dynamo.utils import get_compilation_metrics, graph_break_reasons

    break_count, previous_metrics = before
    previous_ids = {id(metric) for metric in previous_metrics}
    metrics = [metric for metric in get_compilation_metrics() if id(metric) not in previous_ids]
    breaks = Counter(reason.reason for reason in graph_break_reasons[break_count:])
    recompiles = [{"frame": metric.co_name, "reason": metric.recompile_reason}
                  for metric in metrics if metric.recompile_reason]
    return {"compilation_events": len(metrics), "graph_breaks": dict(breaks), "recompiles": recompiles}


def _separate_file(model: StemSeparator, source: Path, paths: dict[str, Path], *, profile: bool = False) -> dict:
    device = model.device
    scope = torch.profiler.record_function if profile else lambda _: nullcontext()

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    compile_before = _compiler_snapshot() if model._compile_mode != "off" else None
    synchronize()
    start = time.perf_counter()
    with scope("benchmark/load_audio"):
        waveform, rate = load_audio(source)
    synchronize()
    separation_start = time.perf_counter()
    with scope("benchmark/separate"):
        outputs = model.separate(waveform, rate)
    synchronize()
    separation_end = time.perf_counter()
    with scope("benchmark/save_wav"):
        for stem, path in paths.items():
            save_wav(path, outputs[stem], rate)
    synchronize()
    end = time.perf_counter()
    invalid = {stem: {"nan": waveform.isnan().sum().item(), "inf": waveform.isinf().sum().item()}
               for stem, waveform in outputs.items() if not waveform.isfinite().all().item()}
    if invalid:
        raise _NonfiniteOutput(invalid)
    return {"e2e_seconds": end - start, "separate_seconds": separation_end - separation_start,
            "compile_diagnostics": _compiler_diagnostics(compile_before) if compile_before is not None else None,
            "nonfinite": {"nan": 0, "inf": 0}}


def _validate_baseline(config: dict, run: dict, reference: dict) -> None:
    reference_config = _OPTIMIZATION_DEFAULTS | reference["config"]
    canonical = plan_runs(reference_config["target"])[0]
    canonical["stems"] = list(canonical["stems"])
    if (reference["status"] != "ok" or not canonical["baseline"]
            or any(reference_config.get(key) != value for key, value in canonical.items())):
        raise ValueError("baseline_dir must point to a successful canonical baseline run")
    laptop = config["target"] == "5060-laptop"
    if laptop and reference_config["target"] != "4070ti":
        raise ValueError("the 5060-laptop requires the 4070ti baseline output")
    candidate = config | {"stems": list(config["stems"])}
    settings = ("model", "stems", *_QUALITY_SETTINGS) if laptop else ("model", "stems")
    for key in settings:
        if reference_config[key] != candidate[key]:
            raise ValueError(f"baseline {key} differs from the candidate")
    if reference["source_commit"] != run["source_commit"]:
        raise ValueError("baseline source revision differs from the candidate")
    for name, weight in run["weights"].items():
        if reference["weights"].get(name, {}).get("sha256") != weight["sha256"]:
            raise ValueError(f"baseline checkpoint differs: {name}")


def _baseline(config: dict, run: dict) -> tuple[Path | None, dict | None]:
    if not config.get("baseline_dir"):
        return None, None
    root = Path(config["baseline_dir"]).resolve()
    reference = _read_json(root / "run.json")
    _validate_baseline(config, run, reference)
    return root, reference


def _same_gpu(environment: dict, reference_environment: dict) -> bool:
    gpu, reference_gpu = environment["gpu"], reference_environment["gpu"]
    if gpu["uuid"] and reference_gpu["uuid"]:
        return gpu["uuid"] == reference_gpu["uuid"]
    return (environment["host"], gpu["device"]) == (reference_environment["host"], reference_gpu["device"])


def _validate_listening_reference(reference: dict, candidate: dict) -> None:
    config = candidate["config"]
    if config.get("baseline") is not False:
        raise ValueError("blind listening requires a non-baseline candidate run")
    target = config["target"]
    validate_run(target, config["quant"], config["baseline"])
    _validate_baseline(config, candidate, reference)

    canonical_backend = {"precision": "torch.bfloat16", "passes": 3, "overlap": 4,
                         "chunk_batch_size": 1, "compile": "off", "quant": "none"}
    backend = _OPTIMIZATION_DEFAULTS | reference["actual_backend"]
    canonical_backend |= _OPTIMIZATION_DEFAULTS
    if any(backend.get(key) != value for key, value in canonical_backend.items()):
        raise ValueError("baseline runtime settings differ from the canonical baseline")
    if not candidate["source_commit"] or not candidate["weights"] or candidate["weights"].keys() != reference["weights"].keys():
        raise ValueError("listening comparisons require the common source revision and checkpoint hashes")
    for run in (reference, candidate):
        gpu = run["environment"]["gpu"]
        validate_device(run["config"]["target"], gpu["name"], tuple(gpu["capability"]))
    if target != "5060-laptop" and (reference["config"]["target"] != target
            or not _same_gpu(candidate["environment"], reference["environment"])):
        raise ValueError("the listening reference must be a canonical baseline on the same GPU as the candidate")


def _matching_track(reference: dict | None, track: dict) -> dict | None:
    if reference is None:
        return None
    for entry in reference["songs"]:
        if entry["id"] == track["id"]:
            if (entry["source"]["sha256"], entry["timing_range"]) != (
                track["source"]["sha256"], track["timing_range"],
            ):
                raise ValueError(f"{track['id']}: baseline source or timing range differs")
            return entry
    raise ValueError(f"{track['id']}: baseline song is missing")


def _reference_seconds(run: dict, reference: dict | None, track: dict | None) -> float | None:
    config = run["config"]
    if config["target"] == "5060-laptop" or reference is None or track is None:
        return None
    reference_config = reference["config"]
    if any(config[key] != reference_config[key] for key in ("target", "precision", *_QUALITY_SETTINGS)):
        return None
    if not _same_gpu(run["environment"], reference["environment"]):
        return None
    return track["timing"]["median_seconds"] if track["timing"] else None


def _aligned_audio(path: Path, expected_rate: int):
    audio, rate = load_audio(path)
    if rate != expected_rate:
        raise ValueError(f"{path}: expected {expected_rate} Hz, got {rate} Hz")
    return audio


def _diagnostics(
    track: dict, paths: dict[str, Path], truth_paths: dict[str, Path], reference_root: Path | None,
    reference_track: dict | None,
) -> None:
    rate = track["sample_rate"]
    for stem, path in paths.items():
        candidate = _aligned_audio(path, rate)
        if reference_track is not None:
            reference_path = reference_root / reference_track["outputs"][stem]["path"]
            expected_hash = reference_track["outputs"][stem]["sha256"]
            if _digest(reference_path)["sha256"] != expected_hash:
                raise ValueError(f"baseline output has changed: {reference_path}")
            reference = _aligned_audio(reference_path, rate)
        else:
            reference = None
        truth = _aligned_audio(truth_paths[stem], rate) if stem in truth_paths else None
        candidate_score = csdr(truth, candidate)
        baseline_score = csdr(truth, reference) if reference is not None else {
            "value": None, "reason": "missing_baseline_output"
        }
        base_value, candidate_value = baseline_score["value"], candidate_score["value"]
        track["stems"][stem] = {
            "comparison": compare(reference, candidate, rate, band=stem == "other") if reference is not None else None,
            "csdr": {
                "implementation": CSDR_VERSION,
                "baseline": baseline_score,
                "candidate": candidate_score,
                "drop_db": (base_value - candidate_value) if base_value is not None and candidate_value is not None else None,
            },
            "rms_dbfs": {
                key: [
                    {
                        "range": [start, end],
                        "candidate": rms_dbfs(candidate[..., start:end]),
                        "baseline": rms_dbfs(reference[..., start:end]) if reference is not None else None,
                    }
                    for start, end in track["regions"].get(key, [])
                ]
                for key in ("silence", "reverb")
            },
        }


def _measure_song(
    model: StemSeparator, source: Path, out: Path, track: dict,
    waveform: torch.Tensor, baseline_seconds: float | None,
) -> None:
    timing = track["timing_range"]
    full_paths = _wav_paths(out / "full")
    if timing is None:
        track["first"] = _separate_file(model, source, full_paths)
    else:
        start, end = timing
        whole_song = timing == [0, waveform.shape[-1]]
        timing_source = source
        if not whole_song:
            timing_source = out / "timing-input.wav"
            save_wav(timing_source, waveform[..., start:end], track["sample_rate"])
        track["timing_input"] = _digest(timing_source)
        timing_paths = _wav_paths(out / "timing")
        track["first"] = _separate_file(model, timing_source, timing_paths)
        repeats = track["repeats"]
        for _ in range(3):
            repeats.append(_separate_file(model, timing_source, timing_paths))
        track["timing"] = timing_summary(
            (end - start) / track["sample_rate"],
            [repeat["e2e_seconds"] for repeat in repeats],
            baseline_seconds,
        ) | {
            "median_separate_seconds": median(repeat["separate_seconds"] for repeat in repeats),
        }
        if whole_song:
            for stem in STEMS:
                shutil.copyfile(timing_paths[stem], full_paths[stem])
        else:
            track["full_execution"] = _separate_file(model, source, full_paths)
        track["timing_outputs"] = _outputs(timing_paths, out.parent)
    track["outputs"] = _outputs(full_paths, out.parent)


def _outputs(paths: dict[str, Path], root: Path) -> dict:
    return {stem: _digest(path) | {"path": path.relative_to(root).as_posix()} for stem, path in paths.items()}


def _track(song: dict, source: Path, waveform: torch.Tensor, rate: int) -> dict:
    samples = waveform.shape[-1]
    if not samples:
        raise ValueError(f"{song['id']}: empty source audio")
    timing = song.get("timing")
    if timing is None:
        if samples > 8 * rate:
            raise ValueError(f"{song['id']}: a song longer than 8 seconds requires a timing range")
    else:
        timing = _range(timing, samples)
        if timing[1] - timing[0] != 180 * rate:
            raise ValueError(f"{song['id']}: the timing range must span exactly 180 seconds")
    return {
        "id": song["id"],
        "genre": song["genre"],
        "source": _digest(source),
        "sample_rate": rate,
        "samples": samples,
        "channels": waveform.shape[0],
        "timing_range": timing,
        "timing": None,
        "repeats": [],
        "regions": {name: [_range(value, samples) for value in ranges]
                    for name, ranges in song.get("regions", {}).items()},
        "stems": {},
    }


def _profile_excerpt(model: StemSeparator, waveform: torch.Tensor, rate: int, track: dict, out: Path) -> Path:
    start = track["timing_range"][0] if track["timing_range"] else 0
    batch_samples = CHUNK_LENGTH + (model.chunk_batch_size - 1) * (CHUNK_LENGTH // model.overlap)
    input_samples = (batch_samples * rate + SAMPLE_RATE - 1) // SAMPLE_RATE
    end = min(start + input_samples, waveform.shape[-1])
    track["profile_range"] = [start, end]
    directory = out / "profile"
    directory.mkdir()
    path = directory / "input.wav"
    save_wav(path, waveform[..., start:end], rate)
    return path


def _mark(stack: ExitStack, obj, attribute: str, name: str) -> None:
    original = getattr(obj, attribute)

    @wraps(original)
    def marked(*args, **kwargs):
        with torch.profiler.record_function(f"benchmark/{name}"):
            return original(*args, **kwargs)

    stack.enter_context(patch.object(obj, attribute, marked))


def _mark_separator(stack: ExitStack, separator, name: str) -> None:
    forward, estimate = separator.forward, separator._estimate
    pass_number = 0

    @wraps(forward)
    def marked_forward(*args, **kwargs):
        nonlocal pass_number
        pass_number = 0
        with torch.profiler.record_function(f"benchmark/{name}"):
            return forward(*args, **kwargs)

    @wraps(estimate)
    def marked_estimate(*args, **kwargs):
        nonlocal pass_number
        pass_number += 1
        with torch.profiler.record_function(f"benchmark/{name}/pass/{pass_number}"):
            return estimate(*args, **kwargs)

    stack.enter_context(patch.object(separator, "forward", marked_forward))
    stack.enter_context(patch.object(separator, "_estimate", marked_estimate))


def _module_info(roots: dict) -> list[dict]:
    inventory = []
    for prefix, root in roots.items():
        for name, module in root.named_modules():
            parameters = list(module.named_parameters(recurse=not name))
            config = getattr(module, "config", None)
            inventory.append({
                "fqn": f"{prefix}.{name}" if name else prefix,
                "type": type(module).__name__,
                "parameter_count": sum(parameter.numel() for _, parameter in parameters),
                "dtypes": sorted({str(parameter.dtype) for _, parameter in parameters}),
                "shapes": {key: list(parameter.shape) for key, parameter in parameters} if name else {},
                "config": asdict(config) if is_dataclass(config) else None,
            })
    return inventory


def _profile(model: StemSeparator, source: Path, directory: Path) -> dict:
    roots = {"encoder": model.encoder} | {f"separators.{'+'.join(names)}": separator
                                        for names, separator in model.separators.items()}
    activities = [torch.profiler.ProfilerActivity.CPU]
    if model.device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with ExitStack() as stack:
        _mark(stack, model, "_resample", "resample/output_rate")
        _mark(stack, model, "_separate_song", "song_chunks")
        for method in ("_separate_chunk", "_separate_batch", "_window"):
            if hasattr(model, method):
                _mark(stack, model, method, method.removeprefix("_"))
        _mark(stack, encoder, "resample", "resample/encoder_rate")
        _mark(stack, encoder, "log_mel_spectrogram", "log_mel")
        _mark(stack, model.encoder, "forward", "encoder")
        for name, separator in roots.items():
            if name != "encoder":
                _mark_separator(stack, separator, name)
        for root in roots.values():
            # Keep profiler hooks out of compiled cores to preserve the timed graph.
            if (getattr(root, "_compiled_encode", None) is not None
                    or getattr(root, "_compiled_transform", None) is not None):
                continue
            for name, module in root.named_modules():
                parent, _, leaf = name.rpartition(".")
                if leaf.startswith("feed_forward"):
                    _mark(stack, module, "forward", "ffn")
                elif (leaf in {"qkv", "attention_out", "key_value"}
                      or (parent.rsplit(".", 1)[-1] == "attention" and leaf in {"out", "gate"})):
                    _mark(stack, module, "forward", "attention_projection")
        paths = _wav_paths(directory / "stems")
        with torch.profiler.profile(activities=activities, record_shapes=True) as profiler:
            execution = _separate_file(model, source, paths, profile=True)
    trace = directory / "trace.json"
    profiler.export_chrome_trace(str(trace))
    operators = profiler.key_averages()
    operator_stages = {
        "aten::scaled_dot_product_attention": "sdpa",
        "aten::stft": "aten::stft",
        "aten::istft": "aten::istft",
        "aten::convolution": "aten::convolution",
    }
    stages = {operator_stages.get(event.key, event.key.removeprefix("benchmark/")): {
        "calls": event.count,
        "cpu_seconds": event.cpu_time_total / 1e6,
        "device_seconds": event.device_time_total / 1e6,
    } for event in operators if event.key.startswith("benchmark/") or event.key in operator_stages}
    events = profiler.events()
    # Keep attribution to direct operators in the song/chunk scopes. Nested
    # encoder or separator operations have their own scopes in the same trace.
    for stage, parent, keys in (
        ("overlap_add_and_normalize_ops", "benchmark/song_chunks", {"aten::add_", "aten::div", "aten::to"}),
        ("residual_ops", "benchmark/separate", {"aten::add", "aten::sub"}),
    ):
        relevant = [event for event in events if event.name in keys and event.cpu_parent is not None
                    and event.cpu_parent.name == parent]
        stages[stage] = {"calls": len(relevant), "cpu_seconds": sum(event.cpu_time_total for event in relevant) / 1e6}
    sdpa = sorted({event.key for event in operators if event.key.startswith("aten::_scaled_dot_product")})
    by_bias = {"biased": set(), "unbiased": set(), "unknown": set()}
    for event in events:
        if event.name not in sdpa:
            continue
        parent = event.cpu_parent
        while parent is not None and parent.name != "aten::scaled_dot_product_attention":
            parent = parent.cpu_parent
        if parent is None or len(parent.input_shapes) <= 3:
            bias = "unknown"
        else:
            bias = "biased" if parent.input_shapes[3] else "unbiased"
        by_bias[bias].add(event.name)
    kernel_names = sorted({event.name for event in events if event.device_type.name == "CUDA"
                           and any(term in event.name.lower() for term in ("attention", "flash", "fmha", "sdpa"))})
    return {
        "status": "ok",
        "trace": trace.relative_to(directory.parent).as_posix(),
        "input": _digest(source),
        "timings": stages,
        "module_inventory": _module_info(roots),
        "execution": execution,
        "sdpa_operators": sdpa or None,
        "sdpa_by_bias": {bias: sorted(names) or None for bias, names in by_bias.items()},
        "sdpa_device_kernels": kernel_names or None,
    }


def measure(config: dict, manifest: Path, out: Path) -> dict:
    """Run one configuration in the current benchmark worker process."""
    config = _OPTIMIZATION_DEFAULTS | config
    manifest, out = manifest.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    record = out / "run.json"
    if record.exists():
        raise FileExistsError(f"benchmark results already exist in {out}")
    run = {
        "schema_version": 1,
        "status": "error",
        "quality_status": "unevaluated",
        "config": config,
        "source_commit": _capture("git", "rev-parse", "HEAD", cwd=Path(__file__).resolve().parents[1]),
        "manifest": None,
        "environment": None,
        "weights": None,
        "baseline": baseline_report(config.get("target")),
        "actual_backend": None,
        "quality_experiments": [key for key, baseline_value in
                                (("precision", "bf16"), ("passes", 3), ("overlap", 4))
                                if config.get(key) != baseline_value],
        "nonfinite": None,
        "model_load_seconds": None,
        "cold_first_song_seconds": None,
        "memory": None,
        "profile": None,
        "songs": [],
        "csdr": summarize_csdr([]),
        "error": None,
    }
    memory = None
    try:
        _validate_config(config)
        songs = _songs(manifest)
        run["manifest"] = _digest(manifest)
        device = torch.device(config.get("device", "cuda"))
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("this benchmark requires the specified CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        name, capability = torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device)
        validate_device(config["target"], name, capability)
        run["environment"] = _environment(device, name, capability)
        weights_dir = _weights_path(config)
        run["weights"] = _weights(config, weights_dir)
        reference_root, reference = _baseline(config, run)
        memory = _DeviceMemory(device)
        profile_source = None
        sdpa = config["sdpa"]
        with memory, _sdpa_context(sdpa):
            torch.cuda.synchronize(device)
            load_start = time.perf_counter()
            model = load_for_run(config, name, capability, lambda: _load_model(config, device, weights_dir))
            torch.cuda.synchronize(device)
            run["model_load_seconds"] = time.perf_counter() - load_start
            run["actual_backend"] = _actual_backend(model, sdpa)
            for song in songs:
                source = (manifest.parent / song["source"]).resolve()
                waveform, rate = load_audio(source)
                track = _track(song, source, waveform, rate)
                run["songs"].append(track)
                reference_track = _matching_track(reference, track)
                truth_paths = {stem: (manifest.parent / path).resolve() for stem, path in song.get("truth", {}).items()}
                track["truth"] = {stem: _digest(path) for stem, path in truth_paths.items()}
                _measure_song(model, source, out / track["id"], track, waveform,
                              _reference_seconds(run, reference, reference_track))
                if run["cold_first_song_seconds"] is None:
                    run["cold_first_song_seconds"] = run["model_load_seconds"] + track["first"]["e2e_seconds"]
                    if sdpa != "auto" or config.get("profile", True):
                        profile_source = _profile_excerpt(model, waveform, rate, track, out)
                del waveform
        run["memory"] = memory.report()
        if profile_source is not None:
            try:
                with _sdpa_context(sdpa):
                    run["profile"] = _profile(model, profile_source, out / "profile")
                for key in ("sdpa_operators", "sdpa_by_bias", "sdpa_device_kernels"):
                    run["actual_backend"][key] = run["profile"][key]
            except (OSError, RuntimeError, ValueError) as error:
                run["profile"] = {"status": "error", "error": str(error)}
                if isinstance(error, _NonfiniteOutput) or _unsupported_sdpa(sdpa, error):
                    raise
        run["nonfinite"] = {"nan": 0, "inf": 0}
        if sdpa != "auto":
            by_bias = run["actual_backend"]["sdpa_by_bias"] or {}
            expected = [_SDPA_OPERATORS[sdpa]]
            if any(by_bias.get(bias) != expected for bias in ("biased", "unbiased")):
                run["status"] = "unverified"
                raise ValueError(f"could not verify {sdpa} SDPA for both biased and unbiased attention")
        for track in run["songs"]:
            truth_paths = {stem: Path(file["path"]) for stem, file in track["truth"].items()}
            full_paths = {stem: out / output["path"] for stem, output in track["outputs"].items()}
            _diagnostics(track, full_paths, truth_paths, reference_root, _matching_track(reference, track))
        run["csdr"] = summarize_csdr([{stem: result["csdr"]["drop_db"] for stem, result in track["stems"].items()}
                                      for track in run["songs"]])
        run["status"] = "ok"
        run["quality_status"] = "numerical_only"
    except Exception as error:
        run["error"] = {"type": type(error).__name__, "message": str(error)}
        if isinstance(error, _NonfiniteOutput):
            run["nonfinite"] = error.counts
        if _unsupported_sdpa(config["sdpa"], error):
            run["status"] = "unsupported"
        if memory is not None and run["memory"] is None:
            run["memory"] = memory.report()
    payload = json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False, default=str)
    temporary = record.with_suffix(".json.tmp")
    temporary.write_text(payload + "\n", encoding="utf-8")
    temporary.replace(record)
    return json.loads(payload)
