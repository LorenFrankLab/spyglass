"""DB-free stand-ins for running DataJoint's tri-part ``_populate1``.

Shared by the ``PopulateMixin`` staged-output tests and v2's opt-in tests.
Importing this module opens no database connection.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType


class Connection:
    """Transaction bookkeeping DataJoint's ``_populate1`` calls."""

    def __init__(self, commit_error=None):
        self.in_transaction = False
        self.commit_error = commit_error

    def start_transaction(self):
        self.in_transaction = True

    def cancel_transaction(self):
        self.in_transaction = False

    def commit_transaction(self):
        self.in_transaction = False
        if self.commit_error is not None:
            raise self.commit_error


class Owner:
    """A staging owner like ``StagedAnalyzer``: ``close`` discards a folder."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.closed = 0

    def close(self):
        self.closed += 1
        if self.folder.exists():
            self.folder.rmdir()


def populate1(table, key, *, jobs=None, suppress_errors=False):
    """Run DataJoint's ``_populate1`` for one key, raising its errors."""
    return table._populate1(
        key,
        jobs,
        suppress_errors=suppress_errors,
        return_exception_objects=False,
    )


def stub_analysis_nwbfile(tmp_path, monkeypatch):
    """Resolve analysis file names under ``tmp_path`` without a schema.

    Installs a stand-in ``spyglass.common.common_nwbfile`` module through
    ``monkeypatch`` and returns its ``AnalysisNwbfile`` class.
    """

    class AnalysisNwbfile:
        @staticmethod
        def get_abs_path(name):
            return str(tmp_path / name)

    module = ModuleType("spyglass.common.common_nwbfile")
    module.AnalysisNwbfile = AnalysisNwbfile
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return AnalysisNwbfile
