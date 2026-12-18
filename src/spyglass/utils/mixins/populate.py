"""Mixin for tables with custom populate behavior."""

import shutil
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from typing import Callable, List, Optional, Union

from spyglass.utils.dj_helper_fn import NonDaemonPool, populate_pass_function
from spyglass.utils.logging import logger
from spyglass.utils.mixins.base import BaseMixin

# Cleanups for the outputs staged by the running ``_populate1``, or None
# outside a populate.
_staged: ContextVar[Optional[List[Callable[[], None]]]] = ContextVar(
    "staged_outputs", default=None
)


def stage_path(path: Union[str, Path]) -> None:
    """Remove ``path`` if the running populate does not commit.

    Call it just before writing a file or folder that ``make_insert`` will
    register. Outside a populate it does nothing.

    Parameters
    ----------
    path : str or Path
        File or folder, unique to this populate attempt.
    """
    _stage(partial(_remove_staged_path, path))


def stage_analysis_file(analysis_file_name: str) -> None:
    """Remove an analysis file if the running populate does not commit.

    Call it just before writing an ``AnalysisNwbfile`` that ``make_insert``
    will register. Outside a populate it does nothing.

    Parameters
    ----------
    analysis_file_name : str
        Name of the ``AnalysisNwbfile``.
    """
    _stage(partial(unlink_staged_analysis_file, analysis_file_name))


def _stage(cleanup: Callable[[], None]) -> None:
    staged = _staged.get()
    if staged is not None:
        staged.append(cleanup)


def unlink_staged_analysis_file(analysis_file_name: str) -> None:
    """Remove an unregistered analysis file; log, never raise, on failure.

    A file that has an ``AnalysisNwbfile`` row is kept.

    Parameters
    ----------
    analysis_file_name : str
        Name of the ``AnalysisNwbfile`` to remove.
    """
    try:
        from spyglass.common.common_nwbfile import AnalysisNwbfile

        if AnalysisNwbfile() & {"analysis_file_name": analysis_file_name}:
            logger.error(
                f"Kept staged analysis file {analysis_file_name!r}: "
                "it has an AnalysisNwbfile row"
            )
            return
        abs_path = AnalysisNwbfile.get_abs_path(analysis_file_name)
        Path(abs_path).unlink(missing_ok=True)
    except Exception as exc:  # keep the populate's own error
        logger.error(
            f"Failed to remove staged analysis file {analysis_file_name!r}, "
            f"left on disk: {exc!r}"
        )


def _remove_staged_path(path: Union[str, Path]) -> None:
    """Remove a staged file or folder; log, never raise, on failure.

    Parameters
    ----------
    path : str or Path
        File or folder to remove. A missing path is not an error.
    """
    path = Path(path)
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    except Exception as exc:  # keep the populate's own error
        logger.error(f"Failed to remove staged {path}, left on disk: {exc!r}")


class PopulateMixin(BaseMixin):

    _parallel_make = False  # Tables that use parallel processing in make
    _use_transaction = True  # Use transaction in populate.

    # -------------------------------- populate --------------------------------

    def populate(self, *restrictions, **kwargs):
        """Populate table in parallel, using transaction protection.

        Supersedes datajoint.table.Table.populate for classes that spawn
        processes in their make function and always use transactions.
        """
        # A populate that computes nothing is still a session doing work
        self._log_install_once()

        processes = kwargs.pop("processes", 1)

        # Non-transaction populate is no longer supported.
        use_transact = kwargs.pop("use_transaction", None)
        if use_transact is None:
            use_transact = getattr(self, "_use_transaction", None)
        if use_transact is False:
            raise NotImplementedError(
                "Non-transaction populate no longer supported. Please remove "
                + "_use_transaction = False from the class and use tri-part "
                + "make instead. See DataJoint documentation for details."
            )

        # Get keys, needed for no-transact or multi-process w/_parallel_make
        keys = [True]
        if processes > 1 and self._parallel_make:
            keys = (self._jobs_to_do(restrictions) - self.target).fetch(
                "KEY", limit=kwargs.get("limit", None)
            )

        if processes == 1 or not self._parallel_make:
            kwargs["processes"] = processes
            return super().populate(*restrictions, **kwargs)

        # If parallel in both make and populate, use non-daemon processes
        # package the call list
        call_list = [(type(self), key, kwargs) for key in keys]

        # Create a pool of non-daemon processes to populate a single entry each
        pool = NonDaemonPool(processes=processes)
        try:
            pool.map(populate_pass_function, call_list)
        except Exception as e:
            raise e
        finally:
            pool.close()
            pool.terminate()

    # ----------------------------- staged outputs -----------------------------

    def _populate1(self, key: dict, jobs, *args, **kwargs):
        """Run DataJoint's ``_populate1``; remove outputs it did not commit.

        Outputs staged with ``stage_path`` or ``stage_analysis_file`` during
        this call are removed unless DataJoint returns ``True`` (only after the
        commit) or the key's row exists (a failure after the commit). A killed
        process leaves them on disk.
        """
        staged = []
        token = _staged.set(staged)
        status = None
        try:
            status = super()._populate1(key, jobs, *args, **kwargs)
            return status
        finally:
            _staged.reset(token)
            if staged and status is not True and not self._has_row(key):
                for cleanup in staged:
                    cleanup()

    def _has_row(self, key: dict) -> bool:
        """Whether ``key`` was inserted; ``True`` if that cannot be checked."""
        try:
            return key in self.target
        except Exception as exc:  # keep the populate's own error
            logger.error(
                f"{type(self).__name__}.populate: kept staged outputs of "
                f"{key}, could not check for its row: {exc!r}"
            )
            return True
