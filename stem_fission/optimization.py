"""Opt-in fixed-shape model optimizations."""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from stem_fission.pipeline import StemSeparator


COMPILE_MODES = ("off", "default", "max-autotune")
COMPILE_SCOPES = ("encoder", "separator", "both")


def configure_compile(engine: "StemSeparator", mode: str, scope: str) -> None:
    """Compile the selected neural cores for complete song batches."""
    if mode not in COMPILE_MODES:
        raise ValueError(f"unknown compile mode {mode!r}; choose from {', '.join(COMPILE_MODES)}")
    if scope not in COMPILE_SCOPES:
        raise ValueError(f"unknown compile scope {scope!r}; choose from {', '.join(COMPILE_SCOPES)}")
    encoder = engine.encoder
    compiled_encoder = None
    compiled_separators = {}
    if mode != "off":
        if scope in ("encoder", "both"):
            compiled_encoder = torch.compile(encoder._encode, mode=mode, dynamic=False)
        if scope in ("separator", "both"):
            compiled_separators = {
                names: torch.compile(separator._transform, mode=mode, dynamic=False)
                for names, separator in engine.separators.items()
            }
    encoder._compiled_encode = compiled_encoder
    for names, separator in engine.separators.items():
        separator._compiled_transform = compiled_separators.get(names)
    engine._compile_mode = mode
    engine._compile_scope = scope
