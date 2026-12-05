#!/usr/bin/env python
"""Cleanup script for tables, external files, and temp directory

This script is intended to be run periodically to clean up the database tables
(pruning orphan entries), external files (deleting unreferenced files), and
temporary directory (deleting old files).
"""

import os
import subprocess
import warnings
from pathlib import Path

from spyglass.common import AnalysisNwbfile, Nwbfile
from spyglass.common.common_user import UserEnvironment
from spyglass.common.common_version import SpyglassVersions
from spyglass.decoding.decoding_merge import DecodingOutput
from spyglass.decoding.v1.clusterless import schema as clusterless_schema
from spyglass.decoding.v1.sorted_spikes import schema as spikes_schema
from spyglass.settings import temp_dir
from spyglass.spikesorting.v0.spikesorting_recording import (
    SpikeSortingRecording,
)
from spyglass.spikesorting.v0.spikesorting_sorting import SpikeSorting

warnings.simplefilter("ignore", category=DeprecationWarning)
warnings.simplefilter("ignore", category=ResourceWarning)


def run_table_cleanups():
    """Run respective table cleanups"""
    Nwbfile().cleanup()  # cleanup 'raw' externals
    AnalysisNwbfile().cleanup()  # delete orphans, cleanup 'analysis' externals
    SpikeSorting().cleanup(verbose=False)  # remove unreferenced sorting_dir
    DecodingOutput().cleanup()  # remove `.nc` and `.pkl` files
    SpikeSortingRecording().cleanup(verbose=False)  # remove untracked folders


def cleanup_external_files():
    """Delete unreferenced external files"""
    spikes_schema.external["analysis"].delete(delete_external_files=True)
    clusterless_schema.external["analysis"].delete(delete_external_files=True)


def report_v2_orphans():
    """Print count and size of spike sorting v2 folders no row references.

    Report only: the audits delete after an interactive confirmation, so an
    admin runs them with dry_run=False. Skipped when v2 cannot be imported or
    an audit fails, so the report never stops the cleanup.
    """
    try:
        from spyglass.spikesorting.v2.figpack_curation import FigPackCuration
        from spyglass.spikesorting.v2.sorting import Sorting

        reports = {
            "analyzer": Sorting.find_orphaned_analyzer_folders(dry_run=True),
            "FigPack bundle": FigPackCuration.find_orphaned_bundles(
                dry_run=True
            ),
        }
    except Exception as err:  # noqa: BLE001
        print(
            "Skipping spike sorting v2 orphan report: "
            f"{type(err).__name__}: {err}"
        )
        return

    for name, report in reports.items():
        disk, staging = report["disk_side"], report["staging"]
        size = sum(_folder_bytes(folder) for folder in disk + staging)
        print(
            f"Orphaned v2 {name} folders: {len(disk)} unreferenced, "
            f"{len(staging)} staging ({size:,} bytes)"
        )


def _folder_bytes(folder) -> int:
    """Total size of the files under folder; a file removed meanwhile is 0."""
    total = 0
    for root, _, files in os.walk(folder):
        for file in files:
            try:
                total += os.lstat(os.path.join(root, file)).st_size
            except FileNotFoundError:
                continue
    return total


def cleanup_temp_dir(days_old: int = 7, dry_run: bool = True):
    """Delete files in temp_dir that are older than days_old

    As a precaution, this function only deletes files if temp_dir is named
    "tmp" or "temp".

    Parameters
    ----------
    days_old : int, optional
        Number of days old files should be before deletion (default is 7)
    dry_run : bool, optional
        If True, only print the command that would be run (default is True)
    """
    dir_path = Path(temp_dir)
    if not dir_path.is_dir() or dir_path.name not in ["tmp", "temp"]:
        print(f"Invalid temp_dir: {temp_dir}")
        return

    if dry_run:
        print(f"Dry run of delete files in {temp_dir} older than {days_old}d")
        return

    # Keep the dirty marker: it is the escalation clock, not a cache
    delete_cmd = (
        f"find {temp_dir} -type f -mtime +{days_old} "
        + "-not -name '.spyglass_git_status_*' -delete"
    )
    empty_dirs = f"find {temp_dir} -type d -empty -delete"
    subprocess_kwargs = dict(shell=True, check=True, executable="/bin/bash")
    try:
        subprocess.run(delete_cmd, **subprocess_kwargs)
        subprocess.run(empty_dirs, **subprocess_kwargs)
    except subprocess.CalledProcessError as e:
        print(f"Error cleaning temp_dir: {e}")


def main():
    print("Updating Spyglass versions table...")
    SpyglassVersions().fetch_from_pypi()
    print("Running table cleanups...")
    run_table_cleanups()
    print("Cleaning up external files...")
    cleanup_external_files()
    print("Checking for spike sorting v2 orphans...")
    report_v2_orphans()
    print("Cleaning up temporary directory...")
    cleanup_temp_dir(dry_run=False)
    print("Checking for AnalysisFile Issues...")
    results = AnalysisNwbfile().check_all_files()
    out_path = os.environ.get("FILE_ISSUES_OUT")
    if out_path:
        issues = {tbl: cnt for tbl, cnt in results.items() if cnt > 0}
        with open(out_path, "w") as f:
            for tbl, cnt in issues.items():
                f.write(f"{tbl}: {cnt}\n")
    print("Checking for dirty install notifications...")
    dirty_out = os.environ.get("DIRTY_ENVS_OUT")
    if dirty_out:
        UserEnvironment().write_dirty_notifications(dirty_out)


if __name__ == "__main__":
    main()
