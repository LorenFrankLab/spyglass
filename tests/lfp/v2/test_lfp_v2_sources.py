from datetime import datetime, timezone

import h5py
import numpy as np
import pytest
from pynwb import NWBHDF5IO, NWBFile, TimeSeries
from pynwb.ecephys import ElectricalSeries
from pynwb.testing.mock.file import mock_NWBFile


@pytest.fixture(scope="module")
def make_series():
    """Build an electrical series on electrodes with ids 10, 11, 12, 13."""

    def make(data, rows, **kwargs):
        nwbf = NWBFile(
            session_description="d",
            identifier="i",
            session_start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
        group = nwbf.create_electrode_group(
            name="g",
            description="d",
            location="l",
            device=nwbf.create_device(name="p"),
        )
        for i in range(10, 14):
            nwbf.add_electrode(id=i, location="l", group=group)
        region = nwbf.create_electrode_table_region(
            region=rows, description="r"
        )
        return ElectricalSeries(
            name="s", data=data, electrodes=region, rate=1000.0, **kwargs
        )

    return make


def test_scaling_to_microvolts(v2, make_series):
    """Uses conversion, channel_conversion and offset, for int16 data."""
    data = np.array([[1, 2, 3], [-4, 5, 30_000]], dtype=np.int16)
    series = make_series(
        data,
        [3, 0, 2],  # electrodes 13, 10, 12
        conversion=2e-7,
        channel_conversion=np.array([1.0, 2.0, 0.5]),
        offset=1e-6,
    )
    everything = v2.sources.make_source(series)
    np.testing.assert_array_equal(everything.electrode_ids, [13, 10, 12])
    np.testing.assert_allclose(
        everything.read(0, 2), [[1.2, 1.8, 1.3], [0.2, 3.0, 3001.0]]
    )
    # Volts by pynwb's own rule.
    np.testing.assert_allclose(
        everything.read(0, 2), series.get_data_in_units() * 1e6
    )
    chosen = v2.sources.make_source(series, [12, 13])
    np.testing.assert_allclose(chosen.read(1, 2), [[3001.0, 0.2]])
    np.testing.assert_allclose(chosen.select([13]).read(1, 2), [[0.2]])


def test_stored_microvolts_are_unchanged(v2, make_series):
    data = np.array([[1.25, -7.5]], dtype=np.float32)
    source = v2.sources.make_source(make_series(data, [0, 1], conversion=1e-6))
    np.testing.assert_array_equal(source.read(0, 1), data)


def test_v1_lfp_takes_its_scaling_from_raw(v2, make_series):
    """v1 stores raw counts with a conversion of 1, on fewer electrodes."""
    raw = make_series(
        np.zeros((5, 4), dtype=np.int16),
        [3, 2, 1, 0],  # electrodes 13, 12, 11, 10
        conversion=1e-7,
        channel_conversion=[4.0, 3.0, 2.0, 1.0],
        offset=5e-6,
    )
    lfp = make_series(np.array([[100, 200]], dtype=np.int16), [0, 2])
    source = v2.sources.make_source(lfp, scaling_series=raw)
    np.testing.assert_allclose(
        source.read(0, 1), [[100 * 0.1 * 1 + 5, 200 * 0.1 * 3 + 5]]
    )
    with pytest.raises(ValueError, match=r"\[12\] are not in the series"):
        v2.sources.make_source(
            lfp, scaling_series=make_series(np.zeros((5, 1)), [0])
        )


@pytest.mark.parametrize("chunks", [None, (4, 1), (4, 3), (10, 8)])
def test_unordered_columns_on_disk(v2, tmp_path, chunks):
    """Electrodes come back in the requested order, however they are stored."""
    data = np.arange(80.0).reshape(10, 8)
    columns = [7, 0, 2, 1, 6]
    with h5py.File(tmp_path / "x.h5", "w") as f:
        source = v2.sources.MicrovoltSource(
            f.create_dataset("x", data=data, chunks=chunks),
            np.arange(5),
            np.array(columns),
            np.ones(5),
            0.0,
        )
        np.testing.assert_array_equal(source.read(2, 5), data[2:5][:, columns])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_bad_values_are_named(v2, as_source, bad):
    data = np.zeros((10, 2))
    data[6, 1] = bad
    with pytest.raises(ValueError, match="Electrode 5 .* sample 6"):
        as_source(data, [4, 5]).read(3, 9)


def test_data_must_be_time_by_electrode(v2, make_series):
    with pytest.warns(UserWarning):
        series = make_series(np.zeros((2, 50)), [0, 1])
    with pytest.raises(ValueError, match="shape"):
        v2.sources.make_source(series)


def test_referencing(v2, as_source, make_segments):
    """A reference may serve several electrodes, or be one of them."""
    x = np.random.default_rng(0).normal(size=(50, 4))
    _, segments = make_segments([50])
    band = v2.sources.make_band_source(
        as_source(x, [10, 11, 12, 13]),
        {13: 11, 10: None, 11: 12, 12: 11},
        np.empty((0, 2), dtype=int),
        segments,
    )
    expected = np.stack(
        [x[:, 3] - x[:, 1], x[:, 0], x[:, 1] - x[:, 2], x[:, 2] - x[:, 1]], 1
    )
    np.testing.assert_array_equal(band.read(5, 40), expected[5:40])
    with pytest.raises(ValueError, match=r"\[99\] are not in the series"):
        v2.sources.make_band_source(
            as_source(x, [10, 11, 12, 13]),
            {10: 99},
            np.empty((0, 2), dtype=int),
            segments,
        )


def test_bridging(v2, as_source, make_segments):
    """Lines join the good neighbours and never look across a gap."""
    _, segments = make_segments([20, 20, 5])
    x = np.random.default_rng(1).normal(size=(45, 2))
    artifacts = np.array([[4, 8], [17, 20], [20, 22], [30, 31], [40, 45]])
    band = v2.sources.make_band_source(
        as_source(x), {0: 1, 1: None}, artifacts, segments
    )
    expected = np.stack([x[:, 0] - x[:, 1], x[:, 1]], 1)
    good = expected.copy()
    for i, sample in enumerate(range(4, 8)):
        expected[sample] = good[3] + (i + 1) / 5 * (good[8] - good[3])
    expected[17:20] = good[16]  # ends its segment
    expected[20:22] = good[22]  # starts its segment
    expected[30] = (good[29] + good[31]) / 2
    expected[40:45] = 0  # fills its segment
    np.testing.assert_allclose(band.read(0, 45), expected, atol=1e-12)
    # Blocks that start or stop inside an artifact, or lie within one.
    for start, stop in ((6, 18), (5, 7), (18, 21), (19, 20), (42, 45)):
        np.testing.assert_allclose(
            band.read(start, stop), expected[start:stop], atol=1e-12
        )


def test_filtering_a_bridged_signal_in_chunks(
    v2, as_source, make_lfp_like, make_segments, filter_with_padding
):
    """Chunk edges that land on, beside and inside an artifact do not matter."""
    x = make_lfp_like(4, 9000, 2, rate=1000)
    times, segments = make_segments([5000, 4000])
    x[2000:2100] += 5000
    x[4990:5000] += 5000
    artifacts = np.array([[1990, 2110], [4980, 5000]])
    band = v2.sources.make_band_source(
        as_source(x), {0: 1}, artifacts, segments
    )
    coefficients = v2.filtering.design_filter((140, 150, 250, 260), 1000)
    grid = v2.segments.plan_output(times, segments, [[0, 99]], 1)
    bridged = band.read(0, 9000)
    expected = np.concatenate(
        [
            filter_with_padding(bridged[a:b], coefficients)
            for a, b in segments.bounds
        ]
    )
    for chunk in (995, 1990, 2000, 2110, 10**6):
        found = v2.filtering.filter_and_decimate(
            band, coefficients, grid, chunk_samples=chunk
        )
        np.testing.assert_allclose(found, expected, atol=1e-5, rtol=0)


def test_first_electrode_as_reference(v2, as_source, make_segments):
    x = np.random.default_rng(0).normal(size=(50, 2))
    _, segments = make_segments([50])
    band = v2.sources.make_band_source(
        as_source(x), {1: 0}, np.empty((0, 2), dtype=int), segments
    )
    np.testing.assert_array_equal(band.read(0, 50)[:, 0], x[:, 1] - x[:, 0])


def test_file_that_was_replaced(v2, tmp_path):
    """The new one is read, although the path is the same."""
    path = tmp_path / "x.nwb"
    for value in (1.0, 2.0):
        nwbfile = mock_NWBFile()
        series = TimeSeries(name="s", data=[value], unit="V", rate=1.0)
        nwbfile.add_acquisition(series)
        path.unlink(missing_ok=True)
        with NWBHDF5IO(path, "w") as io:
            io.write(nwbfile)
        with v2.sources.open_series(str(path), series.object_id) as found:
            assert found.data[0] == value


@pytest.mark.parametrize("is_damaged", [True, False])
def test_file_that_cannot_be_opened(v2, tmp_path, monkeypatch, is_damaged):
    """Only a damaged one should be replaced."""
    path = tmp_path / "x.nwb"
    path.write_bytes(b"incomplete")
    expected = ValueError, "complete copy"
    if not is_damaged:
        expected = PermissionError, "denied"

        def refuse(*args, **kwargs):
            raise PermissionError(13, "denied")

        monkeypatch.setattr(v2.sources.pynwb, "NWBHDF5IO", refuse)
    with pytest.raises(expected[0], match=expected[1]):
        with v2.sources.open_series(str(path), "id"):
            pass
