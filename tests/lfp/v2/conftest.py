from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import h5py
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
    """Tables under test, with the shipped parameters and "mad half".

    "mad half" only finds artifacts that are on more than half the electrodes.
    """
    from spyglass.common import AnalysisNwbfile, IntervalList
    from spyglass.lfp.v2.lfp import LFPV2, LFPParams, LFPSelection
    from spyglass.lfp.v2.lfp_artifact import (
        LFPArtifactDetection,
        LFPArtifactParams,
        LFPArtifactSelection,
    )
    from spyglass.lfp.v2.lfp_band import (
        LFPBandElectrodeGroup,
        LFPBandParams,
        LFPBandSelection,
        LFPBandV2,
    )

    for params in (LFPParams, LFPArtifactParams, LFPBandParams):
        params.insert_default()
    LFPArtifactParams.insert1(
        {
            "lfp_artifact_params_name": "mad half",
            "algorithm": "mad",
            "params": {
                "mad_thresh": 6,
                "proportion_above_thresh": 0.5,
                "removal_window_ms": 50,
            },
        }
    )
    return SimpleNamespace(
        params=LFPParams,
        selection=LFPSelection,
        lfp=LFPV2,
        artifact_params=LFPArtifactParams,
        artifact_selection=LFPArtifactSelection,
        artifacts=LFPArtifactDetection,
        band_group=LFPBandElectrodeGroup,
        band_params=LFPBandParams,
        band_selection=LFPBandSelection,
        band=LFPBandV2,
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


@pytest.fixture(scope="module")
def waves(ingest_recording):
    """A recording with a known theta and ripple wave on each electrode.

    Two pulses are added: one on every electrode, and one on electrode 9 only.
    The file also holds an LFP in millivolts, to be imported. Electrode 11 is
    marked as bad.
    """
    start, duration, rate = 50.0, 30.0, 10_000
    hz = {"theta": 8.0, "ripple": 200.0}
    # Amplitude in uV and phase of each sine wave, as a complex number.
    waves = {
        "theta": {2: 200, 5: 100j, 9: -300, 11: 150j},
        "ripple": {2: 40j, 5: 60, 9: 30, 11: -50j},
    }
    pulses = {"all": 60.0, "electrode 9": 70.0}
    stored_order = [9, 2, 11, 5]

    def analytic(band, electrode, reference, t):
        """Analytic signal of a band in microvolts, shape of ``t``."""
        wave = waves[band][electrode]
        if reference is not None:
            wave = wave - waves[band][reference]
        return -1j * wave * np.exp(2j * np.pi * hz[band] * t)

    def signal(t):
        uv = np.zeros((len(t), len(stored_order)))
        for column, electrode in enumerate(stored_order):
            for band in hz:
                uv[:, column] += analytic(band, electrode, None, t).real
        for name, pulse_start in pulses.items():
            hit = (t >= pulse_start) & (t < pulse_start + 0.02)
            uv[hit, 0 if name == "electrode 9" else slice(None)] += 4000
        return uv

    raw_times = start + np.arange(int(duration * rate)) / rate
    lfp_times = start + np.arange(int(duration * 1000)) / 1000
    name = ingest_recording(
        "lfpv2waves",
        signal(raw_times),
        stored_order,
        timestamps=raw_times,
        bad=[11],
        lfp=dict(
            data=(signal(lfp_times) / 1000).astype(np.float32),
            conversion=1e-3,
            rate=1000.0,
            starting_time=start,
        ),
    )
    return SimpleNamespace(
        name=name,
        electrodes=sorted(stored_order),
        analytic=analytic,
        pulses=pulses,
    )


@pytest.fixture(scope="module")
def second_session(ingest_recording):
    """Another recording with the same electrodes as ``waves``."""
    times = np.arange(100_000) / 10_000
    wave = 100 * np.sin(2 * np.pi * 8 * times)[:, None]
    return ingest_recording(
        "lfpv2second", wave * [1, 2, 3, 4], [2, 5, 9, 11], timestamps=times
    )


@pytest.fixture(scope="module")
def make_lfp(tables, lfp, firfilters_table, ingest_recording, verbose_context):
    """Make an LFP of any source and register it.

    Returns its ``lfp_merge_id`` and the name of its electrode group.
    """
    made = set()

    def make(
        source,
        nwb_file_name,
        group_name,
        electrodes,
        target="raw data valid times",
    ):
        if source == "ImportedLFP":
            key = (lfp.ImportedLFP & {"nwb_file_name": nwb_file_name}).fetch1(
                "KEY"
            )
            if not tables.output.ImportedLFP & key:
                tables.output.insert1(key, part_name="ImportedLFP")
        else:
            key = {
                "nwb_file_name": nwb_file_name,
                "lfp_electrode_group_name": group_name,
                "target_interval_list_name": target,
            }
            if not tables.group & key:
                tables.group.create_lfp_electrode_group(
                    nwb_file_name, group_name, electrodes
                )
        if source == "LFPV2":
            key["lfp_params_name"] = "lowpass_400_1khz"
            tables.selection.insert_selection(key)
            tables.lfp.populate(key)
        if source == "LFPV1":
            key["filter_name"] = "LFP v2 test 0-400 Hz"
            key["filter_sampling_rate"] = 10_000
            if not firfilters_table & key:
                firfilters_table.add_filter(
                    key["filter_name"], 10_000, "lowpass", [400, 425], "test"
                )
            lfp.v1.LFPSelection.insert1(key, skip_duplicates=True)
            lfp.v1.LFPV1.populate(key)
        merge_id = (getattr(tables.output, source) & key).fetch1("merge_id")
        made.add(merge_id)
        return merge_id, key["lfp_electrode_group_name"]

    yield make

    # Deleting a session with LFPs from several sources only deletes the merge
    # entries of one, and the others would block the next registration.
    with verbose_context:
        for merge_id in made:
            entry = tables.output & {"merge_id": merge_id}
            entry.super_delete(warn=False, safemode=False)


@pytest.fixture(scope="module")
def add_target(tables):
    """Store an interval list. Returns its name."""

    def add(nwb_file_name, name, times):
        tables.intervals.insert1(
            {
                "nwb_file_name": nwb_file_name,
                "interval_list_name": name,
                "valid_times": np.array(times, dtype=float),
            },
            skip_duplicates=True,
        )
        return name

    return add


@pytest.fixture(scope="module")
def detect_in(tables):
    """Search an LFP for artifacts. Returns the key of the detection."""

    def detect(nwb_file_name, lfp_merge_id, params="mad_default"):
        key = tables.artifact_selection.insert_selection(
            {
                "nwb_file_name": nwb_file_name,
                "lfp_merge_id": lfp_merge_id,
                "lfp_artifact_params_name": params,
            }
        )
        tables.artifacts.populate(key)
        return key

    return detect


@pytest.fixture(scope="module")
def make_band_key(tables, make_lfp, detect_in):
    """Make everything a band needs. Returns the key of its selection."""

    def make(
        name,
        electrodes=(2, 5),
        references=None,
        *,
        source="LFPV2",
        lfp_group="band lfp",
        lfp_electrodes=(2, 5, 9, 11),
        lfp_target="raw data valid times",
        band_group="group",
        artifacts="mad_default",
        params="theta_5_11",
        target="raw data valid times",
    ):
        merge_id, lfp_group = make_lfp(
            source, name, lfp_group, list(lfp_electrodes), lfp_target
        )
        return {
            **detect_in(name, merge_id, artifacts),
            **tables.band_group.create_group(
                name, lfp_group, band_group, electrodes, references
            ),
            "lfp_band_params_name": params,
            "target_interval_list_name": target,
        }

    return make


@pytest.fixture(scope="module")
def populate_band(tables):
    """Select and populate. Returns the restricted table."""

    def run(key):
        key = tables.band_selection.insert_selection(key)
        tables.band.populate(key)
        return tables.band & key

    return run


@pytest.fixture
def move_away():
    """Take files off the disk until the test ends, or they are put back."""
    from spyglass.utils.nwb_helper_fn import close_nwb_files

    moved = {}

    def put_back():
        close_nwb_files()
        while moved:
            path, away = moved.popitem()
            away.rename(path)

    def move(path):
        # An open file could still be read.
        close_nwb_files()
        moved[str(path)] = Path(path).rename(f"{path}.moved")
        return put_back

    yield move
    put_back()


@pytest.fixture
def only_remote(monkeypatch, move_away):
    """Take a file off the disk, so that only a remote source has it."""
    from spyglass.utils import nwb_helper_fn
    from spyglass.utils.file_backends import FileBackend, LocalBackend

    class Remote(FileBackend):
        name = "test remote"
        supports_streaming = True

        def has(self, path):
            return Path(f"{path}.moved").exists()

        def stream(self, path):
            io = NWBHDF5IO(f"{path}.moved", "r", load_namespaces=True)
            return io, io.read()

    monkeypatch.setattr(
        nwb_helper_fn, "get_backends", lambda: [LocalBackend(), Remote()]
    )
    return move_away


@pytest.fixture
def record_queries(tables, monkeypatch):
    """Run a function and return the queries it sends to the database."""
    connection = tables.lfp.connection

    def run(use):
        run_query = connection.query
        queries = []

        def record(query, *args, **kwargs):
            queries.append(query)
            return run_query(query, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(connection, "query", record)
            use()
        return queries

    return run


@pytest.fixture
def signal_reads(monkeypatch):
    """List the shape of every read of signal values from an NWB file."""
    read = h5py.Dataset.__getitem__
    shapes = []

    def record(self, *args, **kwargs):
        values = read(self, *args, **kwargs)
        if self.ndim == 2 and self.name.endswith("/data"):
            shapes.append(values.shape)
        return values

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record)
    return shapes


@pytest.fixture
def exported_sessions():
    """Find the sessions that an export would take from each table.

    Returns the sessions of the rows logged while a function runs, by table.
    Tables without a session are left out.
    """
    from datajoint import FreeTable, conn

    from spyglass.common.common_usage import ExportSelection

    paper = {"paper_id": "lfp v2"}
    number = count()

    def run(use):
        key = {**paper, "analysis_id": str(next(number))}
        ExportSelection().start_export(**key)
        try:
            use()
        finally:
            ExportSelection().stop_export()
        log = ExportSelection.Table & (ExportSelection & key).fetch("KEY")
        sessions = {}
        for name, restriction in zip(*log.fetch("table_name", "restriction")):
            rows = FreeTable(conn(), name) & restriction
            if "nwb_file_name" in rows.heading.names:
                sessions.setdefault(name, set()).update(
                    rows.fetch("nwb_file_name")
                )
        return sessions

    yield run

    (ExportSelection & paper).super_delete(warn=False, safemode=False)
