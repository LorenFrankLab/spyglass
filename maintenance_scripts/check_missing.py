#!/usr/bin/env python
"""Record database-tracked paths that are absent from disk.

Separate from cleanup.py on purpose. `cleanup.py` runs five cleanups in one
function and aborts the cron on the first failure, so a step placed after it
is skipped whenever cleanup breaks. A check meant to notice loss must not
depend on cleanup succeeding.

Writes a summary to the path named by CHECK_MISSING_OUT when the run
records a path for the first time, or leaves a declaration uncovered. A run
that finds the same losses as the last one writes nothing, so reporting
unconditionally would mail an unchanging report every night and train the
reader to ignore it.
"""

import os
import sys

from spyglass.common.check_missing import TRACKED
from spyglass.common.common_file_tracking import (
    CheckMissingRun,
    MissingPath,
)


def uncovered(run_id: int) -> list:
    """Return the declarations this run was expected to reach and did not.

    A declaration whose table does not exist on this server is left out: a
    site that never ran a pipeline has no schema for it, which is not a gap
    in the run.

    Parameters
    ----------
    run_id : int
        Run to check.

    Returns
    -------
    labels : list of str
        Declarations with no `Coverage` row, as `table.attr`.
    """
    covered = set(
        (row["full_table_name"], row["attr"])
        for row in (CheckMissingRun.Coverage & {"run_id": run_id}).fetch(
            "full_table_name", "attr", as_dict=True
        )
    )

    return [
        tracked.label
        for tracked in TRACKED
        if tracked.reachable
        and (tracked.full_table_name, tracked.attr) not in covered
    ]


def format_summary(
    run_id: int, newly: int, outstanding: int, missed: list
) -> str:
    """Return the report body for one run.

    Parameters
    ----------
    run_id : int
        Run to describe.
    newly : int
        Paths this run recorded for the first time.
    outstanding : int
        Paths currently absent, across all runs.
    missed : list of str
        Declarations the run was expected to reach and did not.

    Returns
    -------
    body : str
        Plain text, one line per attribute scanned.
    """
    frame = CheckMissingRun().summary(run_id)

    lines = [
        f"check_missing run {run_id}",
        f"  newly recorded : {newly}",
        f"  outstanding    : {outstanding}",
        "",
    ]

    if missed:
        lines += [
            "UNCOVERED, so their losses are unknown rather than none:",
            *(f"  - {label}" for label in missed),
            "",
        ]

    if frame.empty:
        lines.append("No attribute was covered. The run reached nothing.")
        return "\n".join(lines)

    lines.append(
        f"{'table':<40} {'attr':<28} {'checked':>9} "
        f"{'missing':>8} {'excluded':>9}"
    )
    for row in frame.to_dict("records"):
        table = row["full_table_name"].replace("`", "").split(".")[-1]
        lines.append(
            f"{table:<40} {row['attr']:<28} {row['n_checked']:>9} "
            f"{row['n_missing']:>8} {row['n_excluded']:>9}"
        )

    lines += [
        "",
        "Inspect with MissingPath().lost",
    ]

    return "\n".join(lines)


def main() -> int:
    """Scan every declaration and report what the run recorded.

    Returns
    -------
    status : int
        1 when the run reached nothing, or left a declaration uncovered.
        A partial run is reported, because an attribute with no `Coverage`
        row has unknown losses rather than none.
    """
    run_id = CheckMissingRun().run_all(verbose=False)

    if run_id is None:
        print("check_missing: no declaration matched", file=sys.stderr)
        return 1

    newly = len(MissingPath() & {"run_id": run_id})
    outstanding = len(MissingPath().lost)
    missed = uncovered(run_id)
    body = format_summary(run_id, newly, outstanding, missed)
    print(body)

    # Write when the run is worth reading: a new loss, or a gap in coverage.
    # A run that finds the same losses as the last reports nothing.
    out_path = os.environ.get("CHECK_MISSING_OUT")
    if out_path and (newly or missed):
        with open(out_path, "w") as out_file:
            out_file.write(body + "\n")

    if missed:
        print(
            f"check_missing: {len(missed)} uncovered: {', '.join(missed)}",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
