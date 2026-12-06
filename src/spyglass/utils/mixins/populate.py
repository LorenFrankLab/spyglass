"""Mixin for tables with custom populate behavior."""

import functools
import shutil
from pathlib import Path
from typing import Any, NamedTuple, Tuple, Union

from spyglass.utils.dj_helper_fn import NonDaemonPool, populate_pass_function
from spyglass.utils.logging import logger
from spyglass.utils.mixins.base import BaseMixin

# Instance attribute: one ``_Scope`` per active ``_populate1``.
_SCOPES_ATTR = "_staged_output_scopes"
# Set on the wrappers so an inherited one is not wrapped a second time.
_WRAPPED_ATTR = "_records_staged_outputs"


class _Scope:
    """Outputs one ``_populate1`` call recorded and has not yet registered."""

    def __init__(self):
        self.outputs = []
        self.insert_depth = 0  # make_insert calls running, through super()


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


def unlink_staged_analysis_file(analysis_file_name: str, *, context: str):
    """Remove an unregistered analysis file; log, never raise, on failure.

    Parameters
    ----------
    analysis_file_name : str
        Name of the ``AnalysisNwbfile`` to remove.
    context : str
        Caller name used in the log message.
    """
    try:
        from spyglass.common.common_nwbfile import AnalysisNwbfile

        abs_path = AnalysisNwbfile.get_abs_path(analysis_file_name)
        Path(abs_path).unlink(missing_ok=True)
    except Exception as exc:  # keep the populate's own error
        logger.error(
            f"{context}: failed to remove staged analysis file "
            f"{analysis_file_name!r}: {exc!r}"
        )


def _remove_staged_path(path: Union[str, Path], *, context: str):
    """Remove a staged file or folder; log, never raise, on failure."""
    path = Path(path)
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.error(f"{context}: failed to remove staged {path}: {exc!r}")


def _recording_compute(compute):
    """Wrap ``make_compute`` to record the outputs its result staged."""

    @functools.wraps(compute)
    def make_compute(self, key, *args, **kwargs):
        computed = compute(self, key, *args, **kwargs)
        scopes = self.__dict__.get(_SCOPES_ATTR)
        if scopes:
            scopes[-1].outputs.append(self._staged_outputs(computed))
        return computed

    setattr(make_compute, _WRAPPED_ATTR, True)
    return make_compute


def _releasing_insert(insert):
    """Wrap ``make_insert`` to forget the outputs it registered.

    A subclass ``make_insert`` can call ``super().make_insert()``, so the
    outputs are forgotten only when the outermost call returns.
    """

    @functools.wraps(insert)
    def make_insert(self, key, *args, **kwargs):
        scopes = self.__dict__.get(_SCOPES_ATTR)
        if not scopes:
            insert(self, key, *args, **kwargs)
            return
        scope = scopes[-1]
        scope.insert_depth += 1
        try:
            insert(self, key, *args, **kwargs)
        finally:
            scope.insert_depth -= 1
        if scope.insert_depth == 0:
            scope.outputs.clear()

    setattr(make_insert, _WRAPPED_ATTR, True)
    return make_insert


class PopulateMixin(BaseMixin):

    _parallel_make = False  # Tables that use parallel processing in make
    _use_transaction = True  # Use transaction in populate.

    # Tri-part tables whose make_compute writes files define
    # _staged_outputs(self, computed) -> StagedOutputs to opt in to cleanup.
    _staged_outputs = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls._staged_outputs is None:
            return
        for name, wrap in (
            ("make_compute", _recording_compute),
            ("make_insert", _releasing_insert),
        ):
            # Look through the bases too: the hook can be defined on a
            # subclass of the table that defines the methods.
            method = next(
                (
                    vars(base)[name]
                    for base in cls.__mro__
                    if name in vars(base)
                ),
                None,
            )
            if method is not None and not getattr(method, _WRAPPED_ATTR, False):
                setattr(cls, name, wrap(method))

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

    def _populate1(self, key, jobs, *args, **kwargs):
        """Run DataJoint's ``_populate1``; remove outputs left unregistered.

        DataJoint runs a tri-part ``make_compute`` outside the transaction, so
        files it writes outlive a populate that fails before ``make_insert``
        commits. For tables that define ``_staged_outputs``, the outputs of
        each ``make_compute`` are recorded, forgotten once ``make_insert``
        returns, and removed on a raise or a non-``True`` status (``False`` for
        a skipped key, ``(key, error)`` under ``suppress_errors``). A failed
        commit after ``make_insert`` or a killed process leaves them on disk.
        """
        if self._staged_outputs is None:
            return super()._populate1(key, jobs, *args, **kwargs)

        scopes = self.__dict__.setdefault(_SCOPES_ATTR, [])
        scope = _Scope()
        scopes.append(scope)
        pending = scope.outputs
        try:
            status = super()._populate1(key, jobs, *args, **kwargs)
        except BaseException:
            self._discard_staged_outputs(pending)
            raise
        finally:
            scopes.pop()
        if status is not True:
            self._discard_staged_outputs(pending)
        return status

    def _discard_staged_outputs(self, pending):
        """Remove every recorded output; log, never raise, on failure."""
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
                _remove_staged_path(path, context=context)
