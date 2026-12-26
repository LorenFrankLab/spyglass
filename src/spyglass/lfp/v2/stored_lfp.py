"""Find and read an LFP from any source of ``LFPOutput``, in microvolts."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from uuid import UUID

import numpy as np
import pynwb

from spyglass.common.common_ephys import Raw
from spyglass.common.common_interval import IntervalList
from spyglass.common.common_nwbfile import AnalysisNwbfile, Nwbfile
from spyglass.lfp.lfp_merge import LFPOutput
from spyglass.lfp.v2.sources import MicrovoltSource, make_source
from spyglass.lfp.v2.table_checks import (
    check_electrode_group,
    is_same_name,
    leftover_entry_message,
)
from spyglass.lfp.v2.time_segments import (
    TimeSegments,
    find_segments,
    get_timestamps,
    segments_from_times,
    split_at_breaks,
)


@dataclass(frozen=True)
class StoredLFP:
    """What the database says about one LFP. ``open`` reads it without queries.

    Parameters
    ----------
    source : str
        ``LFPV1``, ``LFPV2`` or ``ImportedLFP``.
    lfp_electrode_group_name : str
        Electrode group that the LFP was made from.
    valid_times : np.ndarray, shape (n_valid, 2)
        Valid times of the LFP in seconds.
    path : str
        NWB file that holds the LFP.
    object_id : str
        Object id of the LFP series in that file.
    analysis_file_name : str or None
        Name of that file in ``AnalysisNwbfile``. None for an imported LFP,
        which is in the raw file.
    segment_times : np.ndarray, shape (n_segments, 2), or None
        Stretches without gaps that were stored with the LFP, in seconds.
        None if they must be found from the timestamps and ``valid_times``.
    sampling_rate : float or None
        True rate stored with ``segment_times``, in Hz.
    scaling_path, scaling_object_id : str or None
        File and object id of the raw series, for an LFP whose own scaling is
        wrong.
    """

    source: str
    lfp_electrode_group_name: str
    valid_times: np.ndarray
    path: str
    object_id: str
    analysis_file_name: str | None = None
    segment_times: np.ndarray | None = None
    sampling_rate: float | None = None
    scaling_path: str | None = None
    scaling_object_id: str | None = None

    @contextmanager
    def open(
        self,
    ) -> Iterator[tuple[MicrovoltSource, np.ndarray, TimeSegments]]:
        """Open the file of the LFP. Its data can be read inside the block.

        Yields
        ------
        lfp : MicrovoltSource
            Every electrode of the LFP, of shape (n_time, n_electrodes).
        timestamps : np.ndarray, shape (n_time,)
            Sample times in seconds.
        segments : TimeSegments
            Stretches of the LFP without time gaps.
        """
        with open_series(self.path, self.object_id) as series:
            if self.scaling_path is None:
                lfp = make_source(series)
            else:
                with open_series(
                    self.scaling_path, self.scaling_object_id
                ) as raw:
                    lfp = make_source(series, scaling_series=raw)
            stored_times = get_timestamps(series)
            timestamps = stored_times[:]
            if self.segment_times is None:
                segments = split_at_breaks(
                    timestamps, find_segments(stored_times), self.valid_times
                )
            else:
                segments = segments_from_times(
                    timestamps, self.segment_times, self.sampling_rate
                )
            yield lfp, timestamps, segments


def fetch_stored_lfp(nwb_file_name: str, lfp_merge_id: UUID | str) -> StoredLFP:
    """Look up an LFP and check that it can be used.

    An imported LFP is only found after it is registered, with
    ``LFPOutput.insert1(key, part_name="ImportedLFP")``.

    Parameters
    ----------
    nwb_file_name : str
        Session the LFP should belong to.
    lfp_merge_id : UUID or str
        ``merge_id`` of the LFP in ``LFPOutput``.

    Returns
    -------
    StoredLFP

    Raises
    ------
    ValueError
        If the LFP does not exist, is from the unsupported ``CommonLFP`` or
        from another session, or if its electrode group changed after it was
        made.
    """
    entry = LFPOutput & {"merge_id": lfp_merge_id}
    if not entry:
        raise ValueError(
            "LFPOutput has no entry with this lfp_merge_id. Choose a merge_id "
            "from LFPOutput. Register an imported LFP with "
            "LFPOutput.insert1(key, part_name='ImportedLFP')"
        )
    source = entry.fetch1("source")
    if source == "CommonLFP":
        raise ValueError(
            "the LFP is from CommonLFP, which has no LFPElectrodeGroup and is "
            "not supported. Make the LFP again with LFPV2"
        )
    part = getattr(LFPOutput, source) & entry.fetch1("KEY")
    if not part:
        raise ValueError(leftover_entry_message(source, lfp_merge_id))
    row = (LFPOutput().merge_get_parent_class(source) & part.fetch1()).fetch1()
    session_key = {"nwb_file_name": row["nwb_file_name"]}
    if not is_same_name(row["nwb_file_name"], nwb_file_name):
        raise ValueError(
            f"the LFP belongs to session '{row['nwb_file_name']}', not to "
            f"'{nwb_file_name}'. Use the nwb_file_name of the LFP, or choose "
            "an LFP of this session"
        )

    if source == "ImportedLFP":
        file = {"path": Nwbfile.get_abs_path(nwb_file_name)}
    else:
        file = {
            "path": AnalysisNwbfile.get_abs_path(row["analysis_file_name"]),
            "analysis_file_name": row["analysis_file_name"],
        }
    if source == "LFPV1":
        # Its files hold raw counts but label them as volts.
        file["scaling_path"] = Nwbfile.get_abs_path(nwb_file_name)
        file["scaling_object_id"] = (Raw & session_key).fetch1("raw_object_id")
    if source == "LFPV2":
        file["segment_times"] = row["segment_times"]
        file["sampling_rate"] = row["lfp_sampling_rate"]

    with open_series(file["path"], row["lfp_object_id"]) as series:
        check_electrode_group(row, series)

    return StoredLFP(
        source=source,
        lfp_electrode_group_name=row["lfp_electrode_group_name"],
        valid_times=(
            IntervalList
            & {**session_key, "interval_list_name": row["interval_list_name"]}
        ).fetch1("valid_times"),
        object_id=row["lfp_object_id"],
        **file,
    )


@contextmanager
def open_series(
    path: str, object_id: str
) -> Iterator[pynwb.ecephys.ElectricalSeries]:
    """Open an NWB file and find a series in it.

    Parameters
    ----------
    path : str
        NWB file.
    object_id : str
        Object id of the series.

    Yields
    ------
    pynwb.ecephys.ElectricalSeries
        Its data can be read inside the block.
    """
    with pynwb.NWBHDF5IO(path, "r", load_namespaces=True) as io:
        yield io.read().objects[object_id]
