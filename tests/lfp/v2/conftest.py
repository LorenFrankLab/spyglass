from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pynwb import NWBHDF5IO
from pynwb.ecephys import LFP, ElectricalSeries
from pynwb.testing.mock.file import mock_NWBFile, mock_Subject
from scipy.signal import oaconvolve

RAW_RATE = 30_000
UV_PER_COUNT = 0.195


@pytest.fixture(scope="session")
def v2(lfp):
    """Modules under test, imported once the test database is running."""
    from spyglass.lfp.v2 import (
        analytic,
        artifacts,
        filtering,
        sources,
        time_segments,
        valid_times,
    )

    return SimpleNamespace(
        analytic=analytic,
        artifacts=artifacts,
        filtering=filtering,
        sources=sources,
        segments=time_segments,
        valid=valid_times,
    )


@pytest.fixture(scope="session")
def design_reference():
    """Filter design written out from the vendored functions."""
    from spyglass.common import _fir_filter as fir

    def design(edges, rate):
        width = min(edges[-1] - edges[-2], edges[1] - edges[0])
        gains = {2: [1, 0], 4: [0, 1, 1, 0]}[len(edges)]
        return fir.firdesign(
            fir.estimate_taps(rate, width),
            edges,
            gains,
            sampling_freq=rate,
            spline_power=2,
        )

    return design


@pytest.fixture(scope="session")
def filter_with_padding():
    """Filter one segment on its own with its edge samples repeated."""

    def run(x, coefficients):
        half = len(coefficients) // 2
        padded = np.pad(x, ((half, half), (0, 0)), mode="edge")
        return oaconvolve(padded, coefficients[:, None], mode="valid", axes=0)

    return run


@pytest.fixture(scope="session")
def make_lfp_like():
    """Random signal with a 1/f spectrum and an offset, in microvolts."""

    def make(seed, n_time, n_electrodes, rate=RAW_RATE, std=150.0):
        rng = np.random.default_rng(seed)
        freq = np.fft.rfftfreq(n_time, 1 / rate)
        amplitude = np.where(freq > 0, 1 / np.maximum(freq, 0.5), 0)[:, None]
        shape = (len(freq), n_electrodes)
        spectrum = amplitude * (
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        )
        x = np.fft.irfft(spectrum, n_time, axis=0)
        return std * x / x.std(axis=0) + 300

    return make


@pytest.fixture(scope="session")
def as_source(v2):
    """Wrap an array that is already in microvolts."""

    def wrap(data, electrode_ids=None):
        n = data.shape[1]
        ids = np.arange(n) if electrode_ids is None else electrode_ids
        return v2.sources.MicrovoltSource(
            data=data,
            electrode_ids=np.asarray(ids),
            columns=np.arange(n),
            gain=np.ones(n),
            offset=0.0,
        )

    return wrap


@pytest.fixture(scope="session")
def make_segments(v2):
    """Segments and timestamps from segment lengths, one second apart."""

    def make(lengths, rate=1000.0):
        stops = np.cumsum(lengths)
        starts = stops - lengths
        times = np.concatenate(
            [
                i + np.arange(a, b) / rate
                for i, (a, b) in enumerate(zip(starts, stops))
            ]
        )
        bounds = np.column_stack([starts, stops])
        segments = v2.segments.TimeSegments(
            bounds=bounds,
            times=np.column_stack([times[starts], times[stops - 1]]),
            sampling_rate=rate,
        )
        return times, segments

    return make


# --------------------------------- Database ---------------------------------


@pytest.fixture(scope="session")
def tables(lfp):
    """Tables under test, with the shipped parameters."""
    from spyglass.common import AnalysisNwbfile, IntervalList
    from spyglass.lfp.v2.lfp import LFPV2, LFPParams, LFPSelection

    LFPParams.insert_default()
    return SimpleNamespace(
        params=LFPParams,
        selection=LFPSelection,
        lfp=LFPV2,
        group=lfp.LFPElectrodeGroup,
        output=lfp.LFPOutput,
        intervals=IntervalList,
        files=AnalysisNwbfile,
    )


@pytest.fixture(scope="module")
def ingest_recording(common, verbose_context):
    """Write and ingest a recording, and delete it after the module."""
    from spyglass.data_import import insert_sessions
    from spyglass.settings import raw_dir
    from spyglass.utils.nwb_helper_fn import (
        close_nwb_files,
        get_nwb_copy_filename,
    )

    made = []

    def make(name, uv, electrode_ids, *, offset=0.0, bad=(), lfp=None, **times):
        """Store microvolts as int16 counts. Returns the database name.

        The electrode table is in increasing order, whatever the column order.
        ``lfp`` has the arguments of an LFP series on the same electrodes.
        """
        nwbf = mock_NWBFile(
            identifier=name,
            session_description=name,
            session_start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
        nwbf.subject = mock_Subject()
        group = nwbf.create_electrode_group(
            name="0",
            description="d",
            location="CA1",
            device=nwbf.create_device(name="p"),
        )
        nwbf.add_electrode_column("bad_channel", "d")
        table_ids = sorted(electrode_ids)
        for e in table_ids:
            nwbf.add_electrode(
                id=e, location="CA1", group=group, bad_channel=e in bad
            )

        def make_series(**kwargs):
            return ElectricalSeries(
                electrodes=nwbf.create_electrode_table_region(
                    region=[table_ids.index(e) for e in electrode_ids],
                    description="d",
                ),
                **kwargs,
            )

        nwbf.add_acquisition(
            make_series(
                name="e-series",
                data=np.round((uv - offset) / UV_PER_COUNT).astype(np.int16),
                conversion=UV_PER_COUNT * 1e-6,
                offset=offset * 1e-6,
                **times,
            )
        )
        if lfp is not None:
            nwbf.create_processing_module("ecephys", "d").add(
                LFP(electrical_series=make_series(name="stored lfp", **lfp))
            )
        path = Path(raw_dir) / f"{name}.nwb"
        with NWBHDF5IO(path, "w") as io:
            io.write(nwbf)
        copy_name = get_nwb_copy_filename(path.name)
        made.append((path, copy_name))
        insert_sessions([str(path)], raise_err=True)
        return copy_name

    yield make

    close_nwb_files()
    with verbose_context:
        for path, copy_name in made:
            (common.Nwbfile & {"nwb_file_name": copy_name}).delete(
                safemode=False
            )
            path.unlink()
            path.with_name(copy_name).unlink(missing_ok=True)
