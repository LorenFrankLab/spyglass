import uuid
from typing import List, Union

import datajoint as dj
import h5py
import numpy as np
import spikeinterface as si
import spikeinterface.extractors as se
from spikeinterface.core.job_tools import ChunkRecordingExecutor, ensure_n_jobs

from spyglass.common.common_interval import Interval, IntervalList
from spyglass.common.common_nwbfile import AnalysisNwbfile
from spyglass.spikesorting.utils import (
    _artifact_frames,
    _check_artifact_thresholds,
    _compute_artifact_chunk,
    _init_artifact_worker,
)
from spyglass.spikesorting.v1.recording import (
    SpikeSortingRecording,
    SpikeSortingRecordingSelection,
)
from spyglass.utils import SpyglassMixin, logger

schema = dj.schema("spikesorting_v1_artifact")


@schema
class ArtifactDetectionParameters(SpyglassMixin, dj.Lookup):
    """Parameters for detecting artifacts (non-neural high amplitude events).

    Attributes
    ----------
    artifact_param_name : str
        Name of the artifact detection parameters.
    artifact_params : dict
        Dictionary of parameters for artifact detection, which may include:
        zscore_thresh: float, optional
            Stdev threshold for exclusion, should be >=0, defaults to None
        amplitude_thresh_uV: float, optional
            Amplitude threshold for exclusion, should be >=0, defaults to None
        proportion_above_thresh: float, optional, should be>0 and <=1
            Proportion of electrodes that need to have threshold crossings,
            defaults to 1
        removal_window_ms: float, optional
            Width of the window in milliseconds to mask out per artifact
            (window/2 removed on each side of threshold crossing),
            defaults to 1 ms
        chunk_duration: str, optional
            Duration of chunks to process in seconds, defaults to "10s"
        n_jobs: int, optional
            Number of parallel jobs to use, defaults to 4
        progress_bar: bool, optional
            Whether to show a progress bar, defaults to True
    """

    definition = """
    # Parameters for detecting artifacts (non-neural high amplitude events).
    artifact_param_name : varchar(200)
    ---
    artifact_params : blob
    """

    contents = [
        [
            "default",
            {
                "zscore_thresh": None,
                "amplitude_thresh_uV": 3000,
                "proportion_above_thresh": 1.0,
                "removal_window_ms": 1.0,
                "chunk_duration": "10s",
                "n_jobs": 4,
                "progress_bar": "True",
            },
        ],
        [
            "none",
            {
                "zscore_thresh": None,
                "amplitude_thresh_uV": None,
                "chunk_duration": "10s",
                "n_jobs": 4,
                "progress_bar": "True",
            },
        ],
    ]

    @classmethod
    def insert_default(cls):
        """Insert default parameters into ArtifactDetectionParameters."""
        cls.insert(cls.contents, skip_duplicates=True)


@schema
class ArtifactDetectionSelection(SpyglassMixin, dj.Manual):
    definition = """
    # Processed recording/artifact detection parameters. See `insert_selection`.
    artifact_id: uuid
    ---
    -> SpikeSortingRecording
    -> ArtifactDetectionParameters
    """

    @classmethod
    def insert_selection(cls, key: dict):
        """Insert a row into ArtifactDetectionSelection.

        Automatically generates a unique artifact ID as the sole primary key.

        Parameters
        ----------
        key : dict
            primary key of SpikeSortingRecording and ArtifactDetectionParameters

        Returns
        -------
        artifact_id : str
            the unique artifact ID serving as primary key for
            ArtifactDetectionSelection
        """
        query = cls & key
        if query:
            logger.warning("Similar row(s) already inserted.")
            return query.fetch(as_dict=True)
        key["artifact_id"] = uuid.uuid4()
        cls.insert1(key, skip_duplicates=True)
        return key


@schema
class ArtifactDetection(SpyglassMixin, dj.Computed):
    definition = """
    # Detected artifacts (e.g. large transients from movement).
    # Intervals are stored in IntervalList with `artifact_id` as `interval_list_name`.
    -> ArtifactDetectionSelection
    """

    def make(self, key):
        """Populate ArtifactDetection with detected artifacts.

        1. Fetches...
            - Artifact parameters from ArtifactDetectionParameters
            - Recording analysis NWB file from SpikeSortingRecording
            - Valid times from IntervalList
        2. Load the recording from the NWB file with spikeinterface
        3. Detect artifacts using module-level `_get_artifact_times`
        4. Insert result into IntervalList with `artifact_id` as
            `interval_list_name`
        """
        # FETCH:
        # - artifact parameters
        # - recording analysis nwb file
        artifact_params, recording_analysis_nwb_file = (
            ArtifactDetectionParameters
            * SpikeSortingRecording
            * ArtifactDetectionSelection
            & key
        ).fetch1("artifact_params", "analysis_file_name")
        sort_interval_valid_times = (
            IntervalList
            & {
                "nwb_file_name": (
                    SpikeSortingRecordingSelection * ArtifactDetectionSelection
                    & key
                ).fetch1("nwb_file_name"),
                "interval_list_name": (
                    SpikeSortingRecordingSelection * ArtifactDetectionSelection
                    & key
                ).fetch1("interval_list_name"),
            }
        ).fetch_interval()

        # DO:
        # - load recording
        recording_analysis_nwb_file_abs_path = AnalysisNwbfile.get_abs_path(
            recording_analysis_nwb_file
        )
        recording = se.read_nwb_recording(
            recording_analysis_nwb_file_abs_path, load_time_vector=True
        )

        # - detect artifacts
        artifact_removed_valid_times, _ = _get_artifact_times(
            recording,
            sort_interval_valid_times,
            **artifact_params,
        )

        # INSERT
        # - into IntervalList
        IntervalList.insert1(
            dict(
                nwb_file_name=(
                    SpikeSortingRecordingSelection * ArtifactDetectionSelection
                    & key
                ).fetch1("nwb_file_name"),
                interval_list_name=str(key["artifact_id"]),
                valid_times=artifact_removed_valid_times,
                pipeline="spikesorting_artifact_v1",
            ),
            skip_duplicates=True,
        )
        # - into ArtifactRemovedInterval
        self.insert1(key)

    def check_1692(
        self,
        restriction: Union[
            dict, str, bool, dj.expression.QueryExpression
        ] = True,
    ) -> List[dict]:
        """Find rows that keep artifact time the #1692 subtract fix removes.

        An artifact running across a gap in the sort interval was removed
        before the gap only. For each gap where a row's stored times end
        before the gap but keep the start after it, the samples around the
        gap are read to find the artifact crossing it. Nothing is written.

        Parameters
        ----------
        restriction : dict, str, bool or query expression, optional
            Restriction on this table joined with ArtifactDetectionSelection
            and SpikeSortingRecordingSelection, so it can name
            ``nwb_file_name``. Default True checks every row.

        Returns
        -------
        list of dict
            One per row that keeps time the fixed detection removes: its key,
            ``nwb_file_name`` and ``seconds_kept``, that time in seconds. Rows
            whose recording cannot be read are logged and left out.
        """
        rows = (
            self
            * ArtifactDetectionSelection
            * SpikeSortingRecordingSelection
            * SpikeSortingRecording
            * ArtifactDetectionParameters
            & restriction
        ).proj(
            "nwb_file_name",
            "interval_list_name",
            "analysis_file_name",
            "artifact_params",
        )
        sort_times = dict(
            zip(
                *(IntervalList.proj("valid_times") * rows).fetch(
                    "artifact_id", "valid_times"
                )
            )
        )
        rows = rows.fetch(as_dict=True)
        if not rows:
            logger.warning("check_1692: the restriction matches no rows.")
        stored_names = [
            {
                "nwb_file_name": row["nwb_file_name"],
                "interval_list_name": str(row["artifact_id"]),
            }
            for row in rows
        ]
        stored_times = dict(
            zip(
                *(IntervalList & stored_names).fetch(
                    "interval_list_name", "valid_times"
                )
            )
        )

        changed, unreadable = [], []
        n_read = 0
        for row in rows:
            stored = Interval(stored_times[str(row["artifact_id"])]).times
            gaps = _flagged_gaps(
                Interval(sort_times[row["artifact_id"]]).times, stored
            )
            if not len(gaps):
                continue
            n_read += 1
            path = AnalysisNwbfile.get_abs_path(row["analysis_file_name"])
            try:
                with h5py.File(path, "r") as f:
                    series = f["acquisition/ProcessedElectricalSeries"]
                    seconds_kept = _seconds_kept(
                        series["data"],
                        series["timestamps"],
                        gaps,
                        stored,
                        row["artifact_params"],
                    )
            except Exception as err:  # one unreadable file shouldn't end it
                logger.warning(f"check_1692: cannot read {path}: {err}")
                unreadable.append(row["artifact_id"])
                continue
            if seconds_kept > 0:
                changed.append(
                    dict(
                        artifact_id=row["artifact_id"],
                        nwb_file_name=row["nwb_file_name"],
                        seconds_kept=seconds_kept,
                    )
                )
        logger.info(
            f"check_1692: checked {len(rows)} rows, read {n_read} recordings, "
            + f"{len(changed)} keep artifact time, "
            + f"{len(unreadable)} could not be read."
        )
        return changed


def _flagged_gaps(
    sort_times: np.ndarray, valid_times: np.ndarray
) -> np.ndarray:
    """Return the sort interval gaps where stored times may hide an artifact.

    An artifact crossing a gap that was subtracted from the earlier sort
    interval row only cuts that row at its end and leaves the next row's
    start. Other causes give the same pattern, so a gap is only a candidate.

    Parameters
    ----------
    sort_times : np.ndarray, shape (n_rows, 2)
        Sort interval rows sorted by start, in seconds.
    valid_times : np.ndarray, shape (n_valid, 2)
        Stored artifact-removed valid times, in seconds.

    Returns
    -------
    np.ndarray, shape (n_gaps, 2)
        End of the earlier row and start of the next, for each flagged gap.
    """
    sort_times = np.reshape(sort_times, (-1, 2))
    gaps = np.stack([sort_times[:-1, 1], sort_times[1:, 0]], axis=1)
    valid_times = np.reshape(valid_times, (-1, 2))  # an empty list is 1-D
    valid_start, valid_end = valid_times[:, :1], valid_times[:, 1:]
    ends, starts = gaps[:, 0], gaps[:, 1]
    end_kept = ((valid_start < ends) & (valid_end >= ends)).any(axis=0)
    start_kept = ((valid_start <= starts) & (valid_end > starts)).any(axis=0)
    return gaps[start_kept & ~end_kept]


def _first_index_at_or_after(times, t: float) -> int:
    """Bisect sorted times, reading one sample per step from a dataset."""
    lo, hi = 0, len(times)
    while lo < hi:
        mid = (lo + hi) // 2
        if times[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _crossing_removal(
    data, times, gap: np.ndarray, artifact_params: dict, before: int = 256
) -> Union[List[float], None]:
    """Return the removal interval running across a gap, or None.

    A sample's artifact status depends only on that sample, so detection runs
    on the samples around the gap, reading further forward until the removal
    ends where no later artifact window could reach it.

    Parameters
    ----------
    data : array-like, shape (n_samples, n_channels)
        Raw traces; an h5py dataset is read one slice at a time.
    times : array-like, shape (n_samples,)
        Timestamps in seconds.
    gap : np.ndarray, shape (2,)
        End of the earlier sort interval row and start of the next.
    artifact_params : dict
        The row's ArtifactDetectionParameters.
    """
    amplitude_thresh, zscore_thresh, proportion_above_thresh = (
        _check_artifact_thresholds(
            amplitude_thresh=artifact_params.get("amplitude_thresh_uV"),
            zscore_thresh=artifact_params.get("zscore_thresh"),
            proportion_above_thresh=artifact_params.get(
                "proportion_above_thresh", 1.0
            ),
        )
    )
    removal_window_ms = artifact_params.get("removal_window_ms", 1.0)
    half_win = removal_window_ms / 1000 * 0.5
    gap_end, gap_start = gap
    i_after = _first_index_at_or_after(times, gap_start)
    lo = max(i_after - before, 0)
    after = 1024
    while True:
        hi = min(i_after + after, len(times))
        local_times = np.asarray(times[lo:hi], dtype=float)
        frames = _artifact_frames(
            np.asarray(data[lo:hi]),
            zscore_thresh,
            amplitude_thresh,
            proportion_above_thresh,
        )
        if not len(frames):
            return None
        removals = Interval(frames, from_inds=True).add_removal_window(
            removal_window_ms, local_times
        )
        removals = np.reshape(removals.times, (-1, 2))
        crossing = removals[
            (removals[:, 0] <= gap_end) & (removals[:, 1] > gap_start)
        ]
        if not len(crossing):
            return None
        end = crossing[:, 1].max()
        # Done once no later sample's window could reach back to `end`
        if hi == len(times) or end + 2 * half_win < local_times[-1]:
            return [float(crossing[:, 0].min()), float(end)]
        after *= 4


def _seconds_kept(
    data, times, gaps: np.ndarray, stored: np.ndarray, artifact_params: dict
) -> float:
    """Return the artifact time stored valid times keep across these gaps.

    Parameters
    ----------
    data, times : array-like
        As for `_crossing_removal`.
    gaps : np.ndarray, shape (n_gaps, 2)
        Flagged gaps, from `_flagged_gaps`.
    stored : np.ndarray, shape (n_valid, 2)
        Stored artifact-removed valid times, in seconds.
    artifact_params : dict
        The row's ArtifactDetectionParameters.
    """
    crossings = [
        removal
        for gap in gaps
        if (removal := _crossing_removal(data, times, gap, artifact_params))
        is not None
    ]
    if not crossings:
        return 0.0
    stored = np.reshape(stored, (-1, 2))
    fixed = Interval(stored).subtract(crossings, min_length=1)
    if len(fixed.times):  # matches make, which consolidates after subtract
        fixed = fixed.union_consolidate()
    return float(np.diff(stored).sum() - np.diff(fixed.times).sum())


def _get_artifact_times(
    recording: si.BaseRecording,
    sort_interval_valid_times: Interval,
    zscore_thresh: Union[float, None] = None,
    amplitude_thresh_uV: Union[float, None] = None,
    proportion_above_thresh: float = 1.0,
    removal_window_ms: float = 1.0,
    verbose: bool = False,
    **job_kwargs,
):
    """Detects times during which artifacts do and do not occur.

    Artifacts are defined as periods where the absolute value of the recording
    signal exceeds one or both specified amplitude or z-score thresholds on the
    proportion of channels specified, with the period extended by the
    removal_window_ms/2 on each side. Z-score and amplitude threshold values of
    None are ignored.

    Parameters
    ----------
    recording : si.BaseRecording
    sort_interval_valid_times : Interval
        The sort interval for the recording, unit: seconds
    zscore_thresh : float, optional
        Stdev threshold for exclusion, should be >=0, defaults to None
    amplitude_thresh_uV : float, optional
        Amplitude threshold for exclusion, should be >=0, defaults to None
    proportion_above_thresh : float, optional, should be>0 and <=1
        Proportion of electrodes that need to have threshold crossings, defaults to 1
    removal_window_ms : float, optional
        Width of the window in milliseconds to mask out per artifact
        (window/2 removed on each side of threshold crossing), defaults to 1 ms

    Returns
    -------
    artifact_removed_valid_times : np.ndarray
        Intervals of valid times where artifacts were not detected, unit: seconds
    artifact_intervals : np.ndarray
        Intervals in which artifacts are detected (including removal windows), unit: seconds
    """

    # CB: V0 checks num segments. Is that no longer necessary?

    valid_timestamps = recording.get_times()

    # if both thresholds are None, we skip artifract detection
    if amplitude_thresh_uV is zscore_thresh is None:
        if verbose:
            logger.info(
                "Amplitude and zscore thresholds are both None, "
                + "skipping artifact detection"
            )
        return np.asarray(
            [valid_timestamps[0], valid_timestamps[-1]]
        ), np.asarray([])

    # verify threshold parameters
    (
        amplitude_thresh_uV,
        zscore_thresh,
        proportion_above_thresh,
    ) = _check_artifact_thresholds(
        amplitude_thresh=amplitude_thresh_uV,
        zscore_thresh=zscore_thresh,
        proportion_above_thresh=proportion_above_thresh,
    )

    # detect frames that are above threshold in parallel
    n_jobs = ensure_n_jobs(recording, n_jobs=job_kwargs.get("n_jobs", 1))
    logger.info(f"Using {n_jobs} jobs...")

    if n_jobs == 1:
        init_args = (
            recording,
            zscore_thresh,
            amplitude_thresh_uV,
            proportion_above_thresh,
        )
    else:
        init_args = (
            recording.to_dict(),
            zscore_thresh,
            amplitude_thresh_uV,
            proportion_above_thresh,
        )

    executor = ChunkRecordingExecutor(
        recording=recording,
        func=_compute_artifact_chunk,
        init_func=_init_artifact_worker,
        init_args=init_args,
        verbose=verbose,
        handle_returns=True,
        job_name="detect_artifact_frames",
        **job_kwargs,
    )

    artifact_frames = executor.run()
    artifact_frames = np.concatenate(artifact_frames)

    # turn ms to remove total into s to remove from either side of each
    # detected artifact

    if len(artifact_frames) == 0:
        recording_interval = np.asarray(
            [[valid_timestamps[0], valid_timestamps[-1]]]
        )
        artifact_times_empty = np.asarray([])
        logger.warning("No artifacts detected.")
        return recording_interval, artifact_times_empty

    # convert indices to intervals
    artifact_intervals_s = Interval(
        artifact_frames, from_inds=True
    ).add_removal_window(removal_window_ms, valid_timestamps)

    # find non-artifact intervals in timestamps
    artifact_removed_valid_times = sort_interval_valid_times.subtract(
        artifact_intervals_s, min_length=1
    ).union_consolidate()

    return artifact_removed_valid_times.times, artifact_intervals_s


def merge_intervals(intervals):
    """Takes a list of intervals each of which is [start_time, stop_time]
    and takes union over intervals that are intersecting

    Parameters
    ----------
    intervals : _type_
        _description_

    Returns
    -------
    _type_
        _description_
    """
    # TODO: Migrate to common_interval.py

    if len(intervals) == 0:
        return []

    # Sort the intervals based on their start times
    intervals.sort(key=lambda x: x[0])

    merged = [intervals[0]]

    for i in range(1, len(intervals)):
        current_start, current_stop = intervals[i]
        last_merged_start, last_merged_stop = merged[-1]

        if current_start <= last_merged_stop:
            # Overlapping intervals, merge them
            merged[-1] = [
                last_merged_start,
                max(last_merged_stop, current_stop),
            ]
        else:
            # Non-overlapping intervals, add the current one to the list
            merged.append([current_start, current_stop])

    return np.asarray(merged)
