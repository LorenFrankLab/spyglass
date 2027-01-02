"""LFP pipeline, version 2: raw data to LFP, artifacts and frequency bands.

Start with ``pipeline``, which runs the three steps for you, or with the tables:

- ``lfp``: raw data to ``LFPV2``.
- ``lfp_artifact``: an LFP to ``LFPArtifactDetection``.
- ``lfp_band``: an LFP and its artifacts to ``LFPBandV2``.

Each ``make_compute`` calls these in turn. They work on arrays, not on tables:

- ``sources``: read electrodes in microvolts, subtract references and draw a
  line across artifacts.
- ``time_segments``: find time gaps, and choose the samples to keep.
- ``filtering``: design a filter and apply it within segments.
- ``artifacts``: find artifacts.
- ``valid_times``: find which samples can be trusted.
- ``analytic``: phase and power of a band.
- ``plotting``: figures of filters and bands.

The tables and the preflight share ``table_checks``, with checks and lookups,
and ``stored_lfp``, which finds an LFP from any source of ``LFPOutput``.

The tables and the functions of ``pipeline`` can be imported from here. They
load on first use, because the merge table ``LFPOutput`` imports this package.
"""

from importlib import import_module

_MODULES = {
    "LFPParams": "lfp",
    "LFPSelection": "lfp",
    "LFPV2": "lfp",
    "LFPArtifactParams": "lfp_artifact",
    "LFPArtifactSelection": "lfp_artifact",
    "LFPArtifactDetection": "lfp_artifact",
    "LFPBandElectrodeGroup": "lfp_band",
    "LFPBandParams": "lfp_band",
    "LFPBandSelection": "lfp_band",
    "LFPBandV2": "lfp_band",
    "describe_lfp_electrodes": "pipeline",
    "find_lfp_results": "pipeline",
    "initialize_lfp_v2_defaults": "pipeline",
    "preflight_lfp_v2": "pipeline",
    "run_lfp_v2": "pipeline",
}

__all__ = list(_MODULES)


def __getattr__(name: str):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{_MODULES[name]}"), name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
