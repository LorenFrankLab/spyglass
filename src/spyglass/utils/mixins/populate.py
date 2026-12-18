"""Mixin for tables with custom populate behavior."""

import shutil
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Dict, Generator, NamedTuple, Tuple, Union

from spyglass.utils.dj_helper_fn import NonDaemonPool, populate_pass_function
from spyglass.utils.logging import logger
from spyglass.utils.mixins.base import BaseMixin

# Instance attribute: one list of recorded outputs per active ``_populate1``.
_SCOPES_ATTR = "_staged_output_scopes"


class StagedOutputs(NamedTuple):
    """Outputs a ``make_compute`` wrote for its ``make_insert`` to register.

    Attributes
    ----------
    analysis_file_names : tuple of str
        ``AnalysisNwbfile`` names that have no table row yet.
    paths : tuple of str or Path
        Files or folders, unique to this attempt.
    owners : tuple
        Objects whose ``close()`` discards their staged output. ``close`` must
        be safe to call more than once.
    """

    analysis_file_names: Tuple[str, ...] = ()
    paths: Tuple[Union[str, Path], ...] = ()
    owners: Tuple[Any, ...] = ()


def _computed_value(computed: Any, name: str) -> Any:
    """Read ``name`` from a ``make_compute`` result.

    The result is a ``NamedTuple`` with that field, or a list or tuple holding
    a dict with that key.

    Raises
    ------
    KeyError
        If the result has no such field or key.
    """
    if name in getattr(computed, "_fields", ()):
        return getattr(computed, name)
    for part in computed:
        if isinstance(part, Mapping) and name in part:
            return part[name]
    raise KeyError(f"make_compute result has no field or key {name!r}")


def unlink_staged_analysis_file(
    analysis_file_name: str, *, context: str
) -> None:
    """Remove an unregistered analysis file; log, never raise, on failure.

    A file that has an ``AnalysisNwbfile`` row is kept.

    Parameters
    ----------
    analysis_file_name : str
        Name of the ``AnalysisNwbfile`` to remove.
    context : str
        Caller name used in the log message.
    """
    try:
        from spyglass.common.common_nwbfile import AnalysisNwbfile

        if AnalysisNwbfile() & {"analysis_file_name": analysis_file_name}:
            logger.error(
                f"{context}: kept staged analysis file "
                f"{analysis_file_name!r}: it has an AnalysisNwbfile row"
            )
            return
        abs_path = AnalysisNwbfile.get_abs_path(analysis_file_name)
        Path(abs_path).unlink(missing_ok=True)
    except Exception as exc:  # keep the populate's own error
        logger.error(
            f"{context}: failed to remove staged analysis file "
            f"{analysis_file_name!r}, left on disk: {exc!r}"
        )


def remove_staged_path(path: Union[str, Path], *, context: str) -> None:
    """Remove a staged file or folder; log, never raise, on failure.

    Parameters
    ----------
    path : str or Path
        File or folder to remove. A missing path is not an error.
    context : str
        Caller name used in the log message.
    """
    try:
        path = Path(path)
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    except FileNotFoundError:
        pass
    except Exception as exc:  # keep the caller's own error
        logger.error(
            f"{context}: failed to remove staged {path}, left on disk: {exc!r}"
        )


class PopulateMixin(BaseMixin):

    _parallel_make = False  # Tables that use parallel processing in make
    _use_transaction = True  # Use transaction in populate.

    # Tri-part tables whose make_compute writes files name them here, to have
    # them removed if the populate fails: {StagedOutputs field: names of
    # make_compute result fields}, e.g. {"paths": ("results_path",)}.
    _staged_outputs: Dict[str, Tuple[str, ...]] = {}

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
        """Run DataJoint's ``_populate1``; remove outputs left unregistered.

        DataJoint runs a tri-part ``make_compute`` outside the transaction, so
        files it writes outlive a populate that fails before ``make_insert``
        returns. For tables that define ``_staged_outputs``, the outputs of
        each ``make_compute`` are recorded, forgotten once ``make_insert``
        returns, and removed on a raise or a non-``True`` status (``False`` for
        a skipped key, ``(key, error)`` under ``suppress_errors``). A failed
        commit after ``make_insert`` or a killed process leaves them on disk.
        """
        if not self._staged_outputs:
            return super()._populate1(key, jobs, *args, **kwargs)

        scopes = self.__dict__.setdefault(_SCOPES_ATTR, [])
        pending = []
        scopes.append(pending)
        status = None
        try:
            status = super()._populate1(key, jobs, *args, **kwargs)
            return status
        finally:
            scopes.pop()
            if status is not True:
                self._discard_staged_outputs(pending)

    def make(self, key: dict, **kwargs) -> Generator:
        """Run DataJoint's tri-part ``make``, recording what compute staged.

        DataJoint calls ``make`` twice, for a new generator each time. The
        first is advanced with nothing sent, which runs ``make_compute``. The
        second, inside the transaction, is sent the computed result, which
        runs ``make_insert``. The outputs are recorded in the first call and
        forgotten in the second. A table that defines its own ``make`` does
        not use this method, so its outputs are not recorded.
        """
        scopes = self.__dict__.get(_SCOPES_ATTR)
        if not self._staged_outputs or not scopes:
            yield from super().make(key, **kwargs)
            return

        tri_part = super().make(key, **kwargs)
        computed = yield next(tri_part)  # make_fetch
        if computed is None:
            computed = next(tri_part)  # make_compute
            scopes[-1].append(self._recorded_outputs(computed))
            yield computed
        else:
            tri_part.send(computed)  # make_insert
            scopes[-1].clear()
            yield

    def _recorded_outputs(self, computed: Any) -> StagedOutputs:
        """Build the ``StagedOutputs`` that ``_staged_outputs`` names.

        A field whose value is ``None`` wrote nothing and is skipped.
        """
        unknown = set(self._staged_outputs) - set(StagedOutputs._fields)
        if unknown:
            raise KeyError(
                f"{type(self).__name__}._staged_outputs keys must be "
                f"{StagedOutputs._fields}, got {sorted(unknown)}"
            )
        return StagedOutputs(
            **{
                field: tuple(
                    value
                    for name in names
                    if (value := _computed_value(computed, name)) is not None
                )
                for field, names in self._staged_outputs.items()
            }
        )

    def _discard_staged_outputs(self, pending: list) -> None:
        """Remove every recorded output; log, never raise, on failure.

        Parameters
        ----------
        pending : list of StagedOutputs
            The outputs one ``_populate1`` call recorded.
        """
        context = f"{type(self).__name__}.populate"
        for outputs in pending:
            for name in outputs.analysis_file_names:
                unlink_staged_analysis_file(name, context=context)
            for owner in outputs.owners:
                try:
                    owner.close()
                except Exception as exc:  # keep the populate's own error
                    logger.error(
                        f"{context}: failed to discard staged output "
                        f"{owner!r}: {exc!r}"
                    )
            for path in outputs.paths:
                remove_staged_path(path, context=context)
