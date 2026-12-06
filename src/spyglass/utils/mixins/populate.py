"""Mixin for tables with custom populate behavior."""

import functools
import hashlib
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple, Tuple, Union

from spyglass.utils.dj_helper_fn import NonDaemonPool, populate_pass_function
from spyglass.utils.logging import logger
from spyglass.utils.mixins.base import BaseMixin

# Instance attribute: one list of recorded outputs per active ``_populate1``.
_SCOPES_ATTR = "_staged_output_scopes"

# Longer than any single populate; finite so a stuck holder cannot wedge others.
POPULATE_LOCK_TIMEOUT_S = 8 * 3600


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
            scopes[-1].append(self._staged_outputs(computed))
        return computed

    return make_compute


def _releasing_insert(insert):
    """Wrap ``make_insert`` to forget the outputs it registered."""

    @functools.wraps(insert)
    def make_insert(self, key, *args, **kwargs):
        insert(self, key, *args, **kwargs)
        scopes = self.__dict__.get(_SCOPES_ATTR)
        if scopes:
            scopes[-1].clear()

    return make_insert


def _get_lock(connection, name: str, timeout_s: int) -> bool | None:
    """Return whether ``GET_LOCK`` took ``name``; None if the server erred."""
    result = connection.query(
        "SELECT GET_LOCK(%s, %s)", args=(name, int(timeout_s))
    ).fetchone()[0]
    return None if result is None else result == 1


def _lock_name(table, key: dict) -> str:
    """Return the named lock for ``(table, key)``, within MySQL's 64 chars."""
    parts = [table.full_table_name]
    parts += [f"{name}={value}" for name, value in sorted(key.items())]
    return "sgpop:" + hashlib.md5("\x1f".join(parts).encode()).hexdigest()


@contextmanager
def _key_lock(table, key: dict, wait: bool = True):
    """Hold the MySQL named lock for ``(table, key)``; see `populate_key_lock`.

    The lock name hashes every name and value in ``key``, so callers must
    pass the key exactly as populate does.
    """
    name = _lock_name(table, key)
    table_name = type(table).__name__
    connection = table.connection
    acquired = None
    try:
        try:
            acquired = _get_lock(connection, name, 0)
            if acquired is False and wait:
                logger.info(
                    f"{table_name}: waiting for the lock on {key}, held by "
                    "another session"
                )
                acquired = _get_lock(connection, name, POPULATE_LOCK_TIMEOUT_S)
                if acquired is False:
                    logger.warning(
                        f"{table_name}: lock on {key} still held after "
                        f"{POPULATE_LOCK_TIMEOUT_S} s; not taken"
                    )
        except Exception as exc:  # a real DB error resurfaces in populate
            logger.warning(f"Populate lock for {key} unavailable: {exc!r}")
            acquired = None
        yield acquired
    finally:
        if acquired:
            try:
                connection.query("SELECT RELEASE_LOCK(%s)", args=(name,))
            except Exception:  # closing the session releases it anyway
                pass


@contextmanager
def populate_key_lock(table, key: dict, wait: bool = True):
    """Take the lock a populate of ``(table, key)`` takes, in other code.

    The lock is a MySQL named lock, so it coordinates sessions on different
    hosts. It is best effort. Check the yielded value: the body runs whether
    or not the lock was taken. The session holds the lock, so it is released
    when the session drops, which includes a ``populate(processes=N)`` with
    ``N > 1`` on the same connection. It does not exclude a populate in the
    same session.

    Parameters
    ----------
    table : dj.Table
        The table being populated, as an instance or a class.
    key : dict
        The key being populated, with values as a fetch returns them: the
        lock is named from ``str(value)``, so ``1`` and ``1.0`` name
        different locks. Attributes that populate does not pass, such as
        secondary attributes, are ignored.
    wait : bool, optional
        Whether to wait for a lock another session holds. Default True.

    Yields
    ------
    bool or None
        True if the lock was taken; False if another session still holds it
        (not waited for, or the wait timed out); None if the database could
        not say.

    Raises
    ------
    ValueError
        If ``key`` lacks an attribute of the key populate passes, since the
        lock taken would not be the one populate takes.
    """
    if isinstance(table, type):
        table = table()
    populated = getattr(table, "key_source", table).primary_key
    if missing := [name for name in populated if name not in key]:
        raise ValueError(
            f"{type(table).__name__} populate lock needs {missing} in the "
            f"key; got {list(key)}"
        )
    with _key_lock(table, {n: key[n] for n in populated}, wait=wait) as taken:
        yield taken


class PopulateMixin(BaseMixin):

    _parallel_make = False  # Tables that use parallel processing in make
    _use_transaction = True  # Use transaction in populate.

    # Tri-part tables whose make_compute writes files define
    # _staged_outputs(self, computed) -> StagedOutputs to opt in to cleanup.
    _staged_outputs = None
    # True makes a job skip a key another job is populating instead of
    # computing it twice; a job that does not reserve waits for it first.
    _populate_key_lock = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls._staged_outputs is None:
            return
        for name, wrap in (
            ("make_compute", _recording_compute),
            ("make_insert", _releasing_insert),
        ):
            method = cls.__dict__.get(name)
            if method is not None:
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
        """Run DataJoint's ``_populate1``, under a per-key lock if opted in.

        DataJoint skips a key that is already populated before computing it,
        so a job that waited on the lock skips the key another job finished.
        A job that reserves (``jobs`` is not None) does not wait: it skips a
        key whose lock is taken, as it skips a key another job reserved.

        The lock is named from ``key`` as given. A ``populate(keys=[...])``
        whose keys carry more than the key source's primary key therefore
        takes a different lock than other populates of the same row.
        """
        if not self._populate_key_lock:
            return self._populate1_with_cleanup(key, jobs, *args, **kwargs)
        with _key_lock(self, key, wait=jobs is None) as acquired:
            if jobs is not None and acquired is False:
                logger.info(
                    f"{type(self).__name__}: skipping {key}, which another "
                    "job is populating"
                )
                return False
            return self._populate1_with_cleanup(key, jobs, *args, **kwargs)

    def _populate1_with_cleanup(self, key, jobs, *args, **kwargs):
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
        pending = []
        scopes.append(pending)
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
