"""Numerical diagnostics for aligned waveforms."""

import math
from statistics import mean

import torch
from torch import Tensor


STEMS = ("vocals", "drums", "bass", "other")
CSDR_VERSION = "stem-fission/whole-track-concatenated-sdr-v1"
BAND_RATE = 44100


def _result(value: float | None, reason: str | None = None) -> dict:
    if value is not None and not math.isfinite(value):
        value, reason = None, "nonfinite_result"
    return {"value": value, "reason": reason}


def _pair(reference: Tensor, candidate: Tensor) -> tuple[Tensor, Tensor]:
    if reference.shape != candidate.shape or reference.ndim != 2 or not reference.numel():
        raise ValueError("audio must have matching nonempty [channels, samples] shapes")
    return reference.detach().to(dtype=torch.float64), candidate.detach().to(
        device=reference.device, dtype=torch.float64
    )


def _finite(*signals: Tensor) -> bool:
    return all(torch.isfinite(signal).all().item() for signal in signals)


def _energy(signal: Tensor) -> float:
    flattened = signal.flatten()
    return float(flattened.dot(flattened))


def _ratio_db(signal_energy: float, error_energy: float) -> dict:
    if not math.isfinite(signal_energy) or not math.isfinite(error_energy):
        return _result(None, "nonfinite_energy")
    if signal_energy == 0:
        return _result(None, "zero_reference_energy")
    if error_energy == 0:
        return _result(None, "zero_error_energy")
    return _result(10 * (math.log10(signal_energy) - math.log10(error_energy)))


def _si_sdr(reference: Tensor, candidate: Tensor) -> dict:
    reference = reference - reference.mean(dim=-1, keepdim=True)
    candidate = candidate - candidate.mean(dim=-1, keepdim=True)
    energy = _energy(reference)
    if not math.isfinite(energy):
        return _result(None, "nonfinite_energy")
    if energy == 0:
        return _result(None, "zero_reference_energy")
    scale = float(reference.flatten().dot(candidate.flatten())) / energy
    target = scale * reference
    return _ratio_db(_energy(target), _energy(candidate - target))


def _band_snr(reference: Tensor, error: Tensor, rate: int) -> dict:
    if rate != BAND_RATE:
        from torchaudio.functional import resample

        reference = resample(reference, rate, BAND_RATE)
        error = resample(error, rate, BAND_RATE)
    samples = reference.shape[-1]
    # These bins are strictly between DC and Nyquist. Their common one-sided
    # FFT energy multiplier cancels in the ratio.
    first = math.ceil(8000 * samples / BAND_RATE)
    stop = math.floor(20000 * samples / BAND_RATE) + 1
    if first >= stop:
        return _result(None, "no_frequency_bins_in_band")
    signal_band = torch.fft.rfft(reference)[..., first:stop]
    error_band = torch.fft.rfft(error)[..., first:stop]
    return _ratio_db(_energy(torch.view_as_real(signal_band)), _energy(torch.view_as_real(error_band)))


def compare(reference: Tensor, candidate: Tensor, rate: int, *, band: bool = True) -> dict:
    """Compare equal-length aligned stems, optionally evaluating the 8–20 kHz band."""
    if rate <= 0:
        raise ValueError("sample rate must be positive")
    reference, candidate = _pair(reference, candidate)
    names = ["max_abs_error", "rms_error", "si_sdr_db"]
    if band:
        names.append("band_snr_db")
    if not _finite(reference, candidate):
        return dict.fromkeys(names) | {"reasons": dict.fromkeys(names, "nonfinite_signal")}
    error = candidate - reference
    results = {
        "max_abs_error": _result(float(error.abs().max())),
        "rms_error": _result(math.sqrt(_energy(error) / error.numel())),
        "si_sdr_db": _si_sdr(reference, candidate),
    }
    if band:
        results["band_snr_db"] = _band_snr(reference, error, rate)
    return {key: result["value"] for key, result in results.items()} | {
        "reasons": {key: result["reason"] for key, result in results.items() if result["reason"] is not None}
    }


def rms_dbfs(waveform: Tensor) -> dict:
    if not waveform.numel():
        return _result(None, "empty_region")
    if not _finite(waveform):
        return _result(None, "nonfinite_signal")
    energy = _energy(waveform.to(dtype=torch.float64))
    if energy == 0:
        return _result(None, "zero_signal_energy")
    return _result(10 * (math.log10(energy) - math.log10(waveform.numel())))


def csdr(truth: Tensor | None, estimate: Tensor) -> dict:
    """Evaluate scale-dependent SDR over the concatenated full-track channels."""
    if truth is None:
        return _result(None, "missing_ground_truth")
    truth, estimate = _pair(truth, estimate)
    if not _finite(truth, estimate):
        return _result(None, "nonfinite_signal")
    return _ratio_db(_energy(truth), _energy(estimate - truth))


def summarize_csdr(drops: list[dict]) -> dict:
    four_stem = [mean(drop[stem] for stem in STEMS) for drop in drops
                 if all(drop.get(stem) is not None for stem in STEMS)]
    other = [drop["other"] for drop in drops if drop.get("other") is not None]
    return {
        "implementation": CSDR_VERSION,
        "four_stem_mean_drop_db": mean(four_stem) if four_stem else None,
        "four_stem_song_count": len(four_stem),
        "other_mean_drop_db": mean(other) if other else None,
        "other_song_count": len(other),
    }
