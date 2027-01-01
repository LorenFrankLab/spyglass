"""Read electrode signals block by block, in microvolts."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pynwb

from spyglass.lfp.v2.time_segments import TimeSegments
from spyglass.utils.nwb_helper_fn import (
    _acquire_nwb_file,
    _release_nwb_file,
    get_nwb_file,
)

_MICROVOLTS_PER_VOLT = 1e6


@dataclass(frozen=True)
class MicrovoltSource:
    """Selected electrodes of a stored series, scaled when read.

    Parameters
    ----------
    data : array-like, shape (n_time, n_channels)
        Stored values. May be an h5py dataset.
    electrode_ids : np.ndarray of int, shape (n_electrodes,)
        Electrode of each output column.
    columns : np.ndarray of int, shape (n_electrodes,)
        Column of ``data`` that holds each electrode.
    gain : np.ndarray, shape (n_electrodes,)
        Microvolts per stored unit.
    offset : float
        Microvolts added after the gain.
    """

    data: np.ndarray
    electrode_ids: np.ndarray
    columns: np.ndarray
    gain: np.ndarray
    offset: float

    @property
    def n_time(self) -> int:
        """Number of samples."""
        return self.data.shape[0]

    @property
    def n_electrodes(self) -> int:
        """Number of electrodes."""
        return len(self.electrode_ids)

    def read(self, start: int, stop: int) -> np.ndarray:
        """Read consecutive samples.

        Parameters
        ----------
        start, stop : int
            First sample and one past the last.

        Returns
        -------
        np.ndarray of float64, shape (stop - start, n_electrodes)
            Signal in microvolts.

        Raises
        ------
        ValueError
            If a value is NaN or infinite, which filtering would spread.
        """
        # h5py is slow for a list of columns. A slice within each chunk of the
        # file is fast and reads no chunk that is not needed.
        chunks = getattr(self.data, "chunks", None)
        width = chunks[1] if chunks else self.data.shape[1]
        # Electrodes that are read one by one are placed faster if each is
        # contiguous. For wider chunks that is slower.
        order = "F" if width == 1 else "C"
        block = np.empty((stop - start, self.n_electrodes), order=order)
        for chunk in np.unique(self.columns // width):
            here = np.flatnonzero(self.columns // width == chunk)
            columns = self.columns[here]
            first = columns.min()
            values = self.data[start:stop, first : columns.max() + 1]
            # Selecting or assigning a list of columns can take longer than
            # reading the file, so do neither without need.
            if not np.array_equal(columns - first, np.arange(values.shape[1])):
                values = np.take(values, columns - first, axis=1)
            if here[-1] - here[0] == len(here) - 1:
                here = slice(here[0], here[-1] + 1)
            block[:, here] = values
        block *= self.gain
        block += self.offset
        if not np.all(np.isfinite(block)):
            row, column = np.argwhere(~np.isfinite(block))[0]
            raise ValueError(
                f"Electrode {self.electrode_ids[column]} has a NaN or infinite "
                f"value at sample {start + row}"
            )
        return block

    def select(self, electrode_ids: Sequence[int]) -> MicrovoltSource:
        """Return a source with only the given electrodes, in that order."""
        index = _find(electrode_ids, self.electrode_ids)
        return MicrovoltSource(
            data=self.data,
            electrode_ids=self.electrode_ids[index],
            columns=self.columns[index],
            gain=self.gain[index],
            offset=self.offset,
        )


@dataclass(frozen=True)
class BandSource:
    """Referenced signal with a straight line drawn across each artifact.

    Build it with ``make_band_source``.

    Parameters
    ----------
    lfp : MicrovoltSource
        Signal of the band electrodes and their references.
    signal_index : np.ndarray of int, shape (n_electrodes,)
        Position in ``lfp`` of each output column.
    reference_index : np.ndarray of int, shape (n_electrodes,)
        Position in ``lfp`` of the electrode to subtract, or -1 for none.
    artifact_bounds : np.ndarray, shape (n_artifacts, 2)
        Bounds of the artifacts, separate and in order.
    has_before, has_after : np.ndarray of bool, shape (n_artifacts,)
        Whether the segment has a good sample on that side of the artifact.
    """

    lfp: MicrovoltSource
    signal_index: np.ndarray
    reference_index: np.ndarray
    artifact_bounds: np.ndarray
    has_before: np.ndarray
    has_after: np.ndarray

    @property
    def n_electrodes(self) -> int:
        """Number of electrodes."""
        return len(self.signal_index)

    def read(self, start: int, stop: int) -> np.ndarray:
        """Read consecutive samples, as ``MicrovoltSource.read`` does.

        Parameters
        ----------
        start, stop : int
            First sample and one past the last.

        Returns
        -------
        np.ndarray of float64, shape (stop - start, n_electrodes)
            Signal in microvolts.
        """
        block = self._read_referenced(start, stop)

        def read_one(i: int) -> np.ndarray:
            if start <= i < stop:
                return block[i - start]
            return self._read_referenced(i, i + 1)[0]

        overlapping = (self.artifact_bounds[:, 0] < stop) & (
            self.artifact_bounds[:, 1] > start
        )
        for i in np.flatnonzero(overlapping):
            a, b = self.artifact_bounds[i]
            # Good samples beside the artifact may lie outside this block.
            before = read_one(a - 1) if self.has_before[i] else 0
            after = read_one(b) if self.has_after[i] else 0
            if not self.has_before[i]:
                before = after
            if not self.has_after[i]:
                after = before
            inside = np.arange(max(a, start), min(b, stop))
            weight = ((inside - (a - 1)) / (b - (a - 1)))[:, None]
            block[inside - start] = before + weight * (after - before)
        return block

    def _read_referenced(self, start: int, stop: int) -> np.ndarray:
        """Signal minus reference, shape (stop - start, n_electrodes)."""
        lfp = self.lfp.read(start, stop)
        has_reference = self.reference_index >= 0
        block = np.take(lfp, self.signal_index, axis=1)
        block[:, has_reference] -= np.take(
            lfp, self.reference_index[has_reference], axis=1
        )
        return block


@contextmanager
def open_series(
    path: str, object_id: str
) -> Iterator[pynwb.ecephys.ElectricalSeries]:
    """Open an NWB file and find a series in it.

    Parameters
    ----------
    path : str
        NWB file. If it is not on disk, the shared sources of Spyglass are
        tried, as in ``fetch_nwb``.
    object_id : str
        Object id of the series.

    Yields
    ------
    pynwb.ecephys.ElectricalSeries
        Its data can be read inside the block.

    Raises
    ------
    ValueError
        If the file is damaged or does not hold the series.
    FileNotFoundError
        If the file is not on disk and no shared source has it.
    """
    # Not from the shared cache, which keeps a file that was replaced since.
    if Path(path).exists():
        try:
            io = pynwb.NWBHDF5IO(path, "r", load_namespaces=True)
        except OSError as err:
            # A damaged file has no errno. One without permission has.
            if err.errno is not None:
                raise
            raise ValueError(
                f"{path} cannot be read: {err}. Replace it with a complete "
                "copy, or if it holds a result, delete that and make it again"
            ) from err
        with io:
            yield _get_series(io.read(), path, object_id)
        return
    nwbfile = get_nwb_file(path)
    _acquire_nwb_file(path)
    try:
        yield _get_series(nwbfile, path, object_id)
    finally:
        _release_nwb_file(path)


def _get_series(
    nwbfile: pynwb.NWBFile, path: str, object_id: str
) -> pynwb.ecephys.ElectricalSeries:
    """Return a series of an open file, or raise if it is not there."""
    if object_id not in nwbfile.objects:
        raise ValueError(
            f"{path} does not hold the series with object id {object_id}. If "
            "it was in a linked file, such as the original of a raw file, put "
            "that file back"
        )
    return nwbfile.objects[object_id]


def make_source(
    series, electrode_ids: Sequence[int] | None = None, *, scaling_series=None
) -> MicrovoltSource:
    """Read an electrical series in microvolts.

    Applies the ``conversion``, ``channel_conversion`` and ``offset`` stored
    with the series.

    Parameters
    ----------
    series : pynwb.ecephys.ElectricalSeries
        Series with data of shape (n_time, n_channels).
    electrode_ids : sequence of int, optional
        Electrodes to read, in this order. By default all, in stored order.
    scaling_series : pynwb.ecephys.ElectricalSeries, optional
        Series to take the scaling from instead. ``LFPV1`` files hold the raw
        series' units but label them as volts, so for those pass the raw
        series.

    Returns
    -------
    MicrovoltSource

    Raises
    ------
    ValueError
        If an electrode is not in a series, or the data are not
        (n_time, n_channels).
    """
    stored_ids = series_electrode_ids(series)
    if len(series.data.shape) != 2 or series.data.shape[1] != len(stored_ids):
        raise ValueError(
            f"Expected data of shape (n_time, {len(stored_ids)}) in series "
            f"'{series.name}', got {series.data.shape}"
        )
    if electrode_ids is None:
        electrode_ids = stored_ids
    if scaling_series is None:
        scaling_series = series
    gain, offset = _microvolt_scaling(scaling_series, electrode_ids)
    return MicrovoltSource(
        data=series.data,
        electrode_ids=np.asarray(electrode_ids),
        columns=_find(electrode_ids, stored_ids),
        gain=gain,
        offset=offset,
    )


def make_band_source(
    lfp: MicrovoltSource,
    references: Mapping[int, int | None],
    artifact_bounds: np.ndarray,
    segments: TimeSegments,
) -> BandSource:
    """Prepare the signal that a band filter is applied to.

    The reference is subtracted first. Each artifact is then replaced by a
    straight line between the good samples beside it. An artifact at the edge
    of a segment has one such sample, whose value is repeated, and one that
    fills its segment becomes zero.

    Parameters
    ----------
    lfp : MicrovoltSource
        Signal that holds the band electrodes and their references.
    references : mapping of int to int or None
        Reference electrode of each band electrode, in output order. None
        leaves the electrode unreferenced.
    artifact_bounds : np.ndarray, shape (n_artifacts, 2)
        Bounds of the artifacts from ``intervals_to_bounds``: in order, and
        neither overlapping nor touching within a segment.
    segments : TimeSegments
        Segments of ``lfp``.

    Returns
    -------
    BandSource

    Raises
    ------
    ValueError
        If a band electrode or reference is not in ``lfp``.
    """
    signal_ids = list(references)
    reference_ids = [r for r in references.values() if r is not None]
    needed = lfp.select(np.unique(signal_ids + reference_ids))
    starts, stops = segments.bounds.T
    return BandSource(
        lfp=needed,
        signal_index=_find(signal_ids, needed.electrode_ids),
        reference_index=np.array(
            [
                -1 if r is None else _find([r], needed.electrode_ids)[0]
                for r in references.values()
            ]
        ),
        artifact_bounds=artifact_bounds,
        has_before=~np.isin(artifact_bounds[:, 0], starts),
        has_after=~np.isin(artifact_bounds[:, 1], stops),
    )


def series_electrode_ids(series) -> np.ndarray:
    """Electrode of each channel of a series, shape (n_channels,)."""
    return np.asarray(series.electrodes.table.id[:])[series.electrodes.data[:]]


def _microvolt_scaling(
    series, electrode_ids: Sequence[int]
) -> tuple[np.ndarray, float]:
    """Gain of each electrode, shape (n_electrodes,), and common offset."""
    columns = _find(electrode_ids, series_electrode_ids(series))
    gain = np.full(len(columns), series.conversion * _MICROVOLTS_PER_VOLT)
    if series.channel_conversion is not None:
        gain *= np.asarray(series.channel_conversion[:])[columns]
    return gain, series.offset * _MICROVOLTS_PER_VOLT


def _find(wanted: Sequence[int], stored: np.ndarray) -> np.ndarray:
    """Position of each wanted electrode among the stored ones."""
    position = {int(electrode): i for i, electrode in enumerate(stored)}
    missing = [int(e) for e in wanted if int(e) not in position]
    if missing:
        raise ValueError(
            f"Electrodes {missing} are not in the series, which has "
            f"{sorted(position)}"
        )
    return np.array([position[int(e)] for e in wanted], dtype=int)
