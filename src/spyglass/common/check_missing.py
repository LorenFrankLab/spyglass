"""Declarations and disk scanning for paths a table stores as a varchar.

The declarations are data, not code: a scan reads each table through
`dj.FreeTable`, so no declaring module is imported and the scan runs in an
environment without deeplabcut or spikeinterface. A new tracked path is a
`TrackedPath` entry in `TRACKED`, with no table-side declaration.
"""

import os
import pwd
import stat as stat_mod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import md5
from typing import Dict, List, Optional, Tuple

import datajoint as dj
from tqdm import tqdm

from spyglass.utils import logger

STATES = (
    "ok",  # present and whole
    "partial",  # directory holds files but no marker
    "empty",  # directory present and emptied
    "missing",  # absent, containing directory present
    "parent_missing",  # containing directory absent too
    "broken_link",  # symlink outlived its target
    "not_a_dir",  # a file where a directory is declared
    "not_a_file",  # a directory where a file is declared
    "denied",  # unreadable, so presence is unknown
)

# 'denied' is not a loss: it says the scan could not look.
LOST_STATES = tuple(s for s in STATES if s not in ("ok", "denied"))


def path_hash(path: str) -> str:
    """Return the md5 of a path, used as a fixed-width key."""
    return md5(str(path).encode()).hexdigest()


@dataclass(frozen=True)
class TrackedPath:
    """One path-bearing attribute of one table.

    Parameters
    ----------
    full_table_name : str
        Backtick-quoted table holding the attribute.
    attr : str
        Attribute holding the path. Values must be absolute.
    kind : str, optional
        'dir' or 'file'. Default 'dir'.
    markers : tuple of str, optional
        Files that mark a directory whole. A directory holding files but
        none of these is 'partial'. Directories only.
    exclude : tuple of str, optional
        `(full_table_name, restriction)` naming entries whose absence is
        intended. Its key must extend the tracked table's.
    """

    full_table_name: str
    attr: str
    kind: str = "dir"
    markers: Tuple[str, ...] = field(default=())
    exclude: Optional[Tuple[str, str]] = None

    def __post_init__(self):
        if self.kind not in ("dir", "file"):
            raise ValueError(f"kind must be 'dir' or 'file': {self.kind}")
        if self.markers and self.kind != "dir":
            raise ValueError(f"markers need kind='dir': {self.attr}")
        if "`" not in self.full_table_name:
            raise ValueError(f"name must be quoted: {self.full_table_name}")

    @property
    def label(self) -> str:
        """Return `table.attr`, for a progress bar or a log line."""
        table = self.full_table_name.replace("`", "").split(".")[-1]
        return f"{table.lstrip('_')}.{self.attr}"

    @property
    def table(self) -> dj.FreeTable:
        """Return the declaring table, without importing its module."""
        return dj.FreeTable(dj.conn(), self.full_table_name)

    @property
    def reachable(self) -> bool:
        """Return whether the declaring table exists for this connection.

        A site that never ran the pipeline has no schema for it, which makes
        the declaration inapplicable here rather than a failure.
        """
        database, table = self.full_table_name.replace("`", "").split(".")

        return (
            database in dj.list_schemas()
            and table in dj.Schema(database).list_tables()
        )


# Every varchar path a table stores. Verified against information_schema:
# `moseq_v1`.`__moseq_model` also exists and is not the live table.
TRACKED = (
    TrackedPath(
        "`spikesorting_sorting`.`__spike_sorting`",
        "sorting_path",
        kind="dir",
        # Pre-2022 sortings carry cached.json instead, and are whole
        markers=("si_folder.json", "cached.json"),
    ),
    TrackedPath(
        "`spikesorting_recording`.`__spike_sorting_recording`",
        "recording_path",
        kind="dir",
        # Recordings the v0 recompute workflow pruned once a recompute
        # matched. Their absence is intended. v1 recompute is keyed on
        # recording_id and describes a different table's paths.
        exclude=(
            "`spikesorting_recompute_v0`.`__recording_recompute`",
            "deleted=1",
        ),
    ),
    TrackedPath(
        "`spikesorting_curation`.`__waveforms`",
        "waveform_extractor_path",
        kind="dir",
    ),
    TrackedPath(
        "`spikesorting_curation`.`__quality_metrics`",
        "quality_metrics_path",
        kind="file",
    ),
    TrackedPath(
        "`position_v1_dlc_pose_estimation`.`d_l_c_pose_estimation_selection`",
        "video_path",
        kind="file",
    ),
    TrackedPath(
        "`position_v1_dlc_pose_estimation`.`d_l_c_pose_estimation_selection`",
        "pose_estimation_output_dir",
        kind="dir",
    ),
    TrackedPath(
        "`position_v1_dlc_project`.`d_l_c_project`",
        "config_path",
        kind="file",
    ),
    TrackedPath(
        "`position_v1_dlc_model`.`__d_l_c_model`",
        "project_path",
        kind="dir",
    ),
    TrackedPath(
        "`behavior_v1_moseq`.`__moseq_model`",
        "project_dir",
        kind="dir",
    ),
)


class PathScanner:
    """Classify paths on disk against one `TrackedPath` declaration.

    Parameters
    ----------
    tracked : TrackedPath
        Declaration supplying `kind` and `markers`.
    """

    # Per-path ceiling on the recursive walk
    WALK_CAP = 50_000

    def __init__(self, tracked: TrackedPath):
        self.kind = tracked.kind
        self.markers = tracked.markers

    def _lstat(self, path: str) -> Tuple[Optional[os.stat_result], str]:
        """Stat a path without following symlinks.

        Returns
        -------
        tuple
            `(stat_result, "")`, or `(None, state)` naming why it failed.
        """
        try:
            return os.lstat(path), ""
        except FileNotFoundError:
            return None, "missing"
        except OSError:  # PermissionError, NotADirectoryError, ELOOP
            return None, "denied"

    def _owner(self, st: os.stat_result) -> str:
        """Return the unix owner name, or the bare uid when unresolvable."""
        try:
            return pwd.getpwuid(st.st_uid).pw_name
        except KeyError:
            return str(st.st_uid)

    def _walk(self, path: str) -> Tuple[int, int, bool]:
        """Return the file count, total bytes, and whether listing failed.

        `os.walk` swallows a listing error and yields nothing for that
        directory, so without `onerror` an unreadable directory is
        indistinguishable from an empty one.
        """
        n_files = size = 0
        failures = []

        for root, _, files in os.walk(path, onerror=failures.append):
            for name in files:
                st, _ = self._lstat(os.path.join(root, name))
                if st is None:
                    continue
                n_files += 1
                size += st.st_size
                if n_files >= self.WALK_CAP:
                    return n_files, size, bool(failures)

        return n_files, size, bool(failures)

    def _is_whole(self, path: str) -> bool:
        """Return whether a directory holds one of its markers."""
        return not self.markers or any(
            os.path.isfile(os.path.join(path, name)) for name in self.markers
        )

    def scan(self, path: str) -> Dict:
        """Classify one path.

        Parameters
        ----------
        path : str
            Absolute path.

        Returns
        -------
        dict
            `state`, `n_files`, `size_bytes`, `mtime`, `owner`.
        """
        st, failure = self._lstat(path)

        if st is None:
            state = failure
            if failure == "missing" and not os.path.isdir(
                os.path.dirname(path)
            ):
                state = "parent_missing"
            return dict(
                state=state, n_files=0, size_bytes=0, mtime=None, owner=None
            )

        found = dict(
            n_files=0,
            size_bytes=0,
            mtime=datetime.fromtimestamp(st.st_mtime),
            owner=self._owner(st),
        )

        if stat_mod.S_ISLNK(st.st_mode) and not os.path.exists(path):
            return dict(found, state="broken_link")

        if self.kind == "file":
            if not os.path.isfile(path):
                return dict(found, state="not_a_file")
            return dict(found, state="ok", n_files=1, size_bytes=st.st_size)

        if not os.path.isdir(path):
            return dict(found, state="not_a_dir", size_bytes=st.st_size)

        n_files, size, unlistable = self._walk(path)

        if unlistable:
            # An unreadable directory reads as empty, so classify by the
            # listing failure rather than by the count it produced
            state = "denied"
        elif n_files == 0:
            state = "empty"
        elif not self._is_whole(path):
            state = "partial"
        else:
            state = "ok"

        return dict(found, state=state, n_files=n_files, size_bytes=size)


def declarations(only: Optional[List[str]] = None) -> List[TrackedPath]:
    """Return the tracked declarations, optionally filtered.

    Parameters
    ----------
    only : list of str, optional
        Keep declarations whose `label` or table name contains one of these.
        Default all.

    Returns
    -------
    tracked : list of TrackedPath
    """
    if not only:
        return list(TRACKED)

    return [
        tracked
        for tracked in TRACKED
        if any(
            name in tracked.label or name in tracked.full_table_name
            for name in only
        )
    ]


def _attr_key(tracked: TrackedPath) -> dict:
    """Return the `MissingPath` restriction for one declaration."""
    return dict(full_table_name=tracked.full_table_name, attr=tracked.attr)


def _excluded_keys(tracked: TrackedPath, pk: List[str]) -> set:
    """Return the key tuples this declaration's exclusion skips.

    Reports none rather than failing: the excluding table may be unreachable
    for the account running the scan, and an exclusion that cannot be read
    costs findings that are explained elsewhere rather than a lost run.
    """
    if tracked.exclude is None:
        return set()

    full_table_name, restriction = tracked.exclude

    try:
        rows = (dj.FreeTable(dj.conn(), full_table_name) & restriction).fetch(
            *pk, as_dict=True
        )
    except Exception as err:
        logger.warning(
            f"Could not read exclusions for {tracked.label} from "
            f"{full_table_name}: {type(err).__name__}: {err}"
        )
        return set()

    return {tuple(row[k] for k in pk) for row in rows}


def _update_states(tracked: TrackedPath, by_path: Dict[str, Dict]) -> int:
    """Correct the recorded state of findings whose scan state changed.

    A path can move between absences, from `missing` to `empty` once its
    parent is restored, say. The insert skips the row it already has, so the
    state has to be written separately. `run_id` is left alone: it names the
    run that first recorded the path, which is what `last_covered_run`
    bounds the absence with.

    Parameters
    ----------
    tracked : TrackedPath
        Declaration being scanned.
    by_path : dict
        This run's findings, keyed by path hash.

    Returns
    -------
    n_updated : int
        Rows whose state was corrected.
    """
    from spyglass.common.common_file_tracking import MissingPath

    if not by_path:
        return 0

    attr_key = _attr_key(tracked)
    # One fetch of the attribute's findings, compared in python. A
    # restriction naming every hash would be a 17k-term IN clause.
    recorded = (MissingPath() & attr_key).fetch(
        "path_hash", "state", as_dict=True
    )

    n_updated = 0
    for row in recorded:
        finding = by_path.get(row["path_hash"])
        if finding is None or finding["state"] == row["state"]:
            continue
        MissingPath().update1(
            dict(attr_key, path_hash=row["path_hash"], state=finding["state"])
        )
        n_updated += 1

    return n_updated


def check_one(
    tracked: TrackedPath,
    run_id: int,
    max_workers: int = 16,
    verbose: bool = False,
) -> int:
    """Scan one declaration and record what is absent.

    Parameters
    ----------
    tracked : TrackedPath
        Declaration to scan.
    run_id : int
        Run to attribute the findings to.
    max_workers : int, optional
        Threads used to stat paths. Default 16.
    verbose : bool, optional
        Show a progress bar. Default False.

    Returns
    -------
    n_missing : int
        Paths recorded absent, one row per path.
    """
    from spyglass.common.common_file_tracking import CheckMissingRun
    from spyglass.common.common_file_tracking import MissingPath

    table = tracked.table
    pk = list(table.primary_key)
    rows = table.fetch(*pk, tracked.attr, as_dict=True)
    excluded = _excluded_keys(tracked, pk)
    scanner = PathScanner(tracked)

    with_path = [
        (tuple(r[k] for k in pk), r[tracked.attr])
        for r in rows
        if r[tracked.attr]
    ]
    todo = [(key, path) for key, path in with_path if key not in excluded]

    found = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        # `map` keeps input order, so results still zip with their keys
        scans = tqdm(
            pool.map(scanner.scan, [path for _, path in todo]),
            total=len(todo),
            desc=tracked.label,
            disable=not verbose,
        )
        for (key, path), scan in zip(todo, scans):
            if scan["state"] == "ok":
                continue
            # `scan` also returns the file count and size, which classify a
            # directory but are not recorded
            found.append(
                dict(
                    full_table_name=tracked.full_table_name,
                    attr=tracked.attr,
                    path_hash=path_hash(path),
                    path=path,
                    source_key=dict(zip(pk, key)),
                    state=scan["state"],
                    run_id=run_id,
                )
            )

    # Entries can share a path, so one row per absent path keeps the count
    # reproducible from the table
    by_path = {finding["path_hash"]: finding for finding in found}

    MissingPath().insert(list(by_path.values()), skip_duplicates=True)
    _update_states(tracked, by_path)
    CheckMissingRun.Coverage().insert1(
        dict(
            run_id=run_id,
            full_table_name=tracked.full_table_name,
            attr=tracked.attr,
            n_checked=len(todo),
            n_missing=len(by_path),
            n_excluded=len(with_path) - len(todo),
            completed=1,
        ),
        skip_duplicates=True,
    )

    return len(by_path)


def refresh_one(
    tracked: TrackedPath, max_workers: int = 16, verbose: bool = True
) -> int:
    """Drop recorded paths of one declaration that are present again.

    Re-stats only what is already recorded, so it costs a fraction of a
    scan. Recovery is a rare, announced event, such as a restore from
    backup, so it is triggered rather than run every scan.

    Parameters
    ----------
    tracked : TrackedPath
        Declaration to re-stat.
    max_workers : int, optional
        Threads used to stat paths. Default 16.
    verbose : bool, optional
        Show a progress bar. Default True.

    Returns
    -------
    n_recovered : int
        Rows dropped because the path is present.
    """
    from spyglass.common.common_file_tracking import MissingPath

    attr_key = _attr_key(tracked)
    rows = (MissingPath() & attr_key).fetch("path_hash", "path", as_dict=True)
    if not rows:
        return 0

    scanner = PathScanner(tracked)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        scans = tqdm(
            pool.map(scanner.scan, [r["path"] for r in rows]),
            total=len(rows),
            desc=f"refresh {tracked.label}",
            disable=not verbose,
        )
        back = [
            dict(attr_key, path_hash=row["path_hash"])
            for row, scan in zip(rows, scans)
            if scan["state"] == "ok"
        ]

    if back:
        (MissingPath() & back).delete_quick()

    return len(back)
