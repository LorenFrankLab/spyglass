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

This file imports nothing: the merge table ``LFPOutput`` imports the tables in
this package, so importing them here would create an import cycle.
"""
