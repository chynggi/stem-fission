"""Plan GPU benchmark runs and validate requests before model loading."""

from collections.abc import Callable
from typing import TypeVar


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
                "chunk_batch_size": batch_size,
                "quant": quant,
                "baseline": baseline,
            }
        )
    return runs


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
