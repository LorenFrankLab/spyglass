"""Opt-in per-key populate lock around DataJoint's ``_populate1``.

The DB-free tests run DataJoint's real ``_populate1`` on a stand-in table
whose connection emulates MySQL named locks; the database tests check the
lock SQL on the test server.
"""

import threading
import time

import pytest


class _LockServer:
    """MySQL named locks shared by the stand-in connections."""

    def __init__(self):
        self.locks = {}
        self.guard = threading.Lock()

    def lock(self, name):
        with self.guard:
            return self.locks.setdefault(name, threading.Lock())


class _Result:
    def __init__(self, value):
        self.value = value

    def fetchone(self):
        return (self.value,)


class _Connection:
    """Transactions plus GET_LOCK / RELEASE_LOCK on a shared lock server."""

    def __init__(self, server):
        self.server = server
        self.in_transaction = False
        self.queries = []

    def query(self, sql, args=()):
        self.queries.append(sql.split("(")[0])
        lock = self.server.lock(args[0])
        if "RELEASE_LOCK" in sql:
            lock.release()
            return _Result(1)
        timeout = args[1]
        if timeout == 0:
            return _Result(int(lock.acquire(blocking=False)))
        return _Result(int(lock.acquire(timeout=timeout)))

    def start_transaction(self):
        self.in_transaction = True

    def cancel_transaction(self):
        self.in_transaction = False

    def commit_transaction(self):
        self.in_transaction = False


class _Jobs:
    """A jobs table that records reservations and grants every one."""

    def __init__(self):
        self.reserved = []

    def reserve(self, table_name, key):
        self.reserved.append(key)
        return True

    def complete(self, table_name, key):
        pass


def _wait_until(condition, timeout=5):
    """Fail, not hang, when ``condition`` stays false."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting"
        time.sleep(0.01)


def _table_class(*, locked, computed, registered, release=None):
    """A stand-in tri-part table; ``release`` holds compute until set."""
    from datajoint.autopopulate import AutoPopulate

    from spyglass.utils.mixins.populate import PopulateMixin

    class Table(PopulateMixin, AutoPopulate):
        table_name = "stand_in"
        full_table_name = "`test`.`stand_in`"
        _populate_key_lock = locked

        def __init__(self, connection):
            self.connection = connection

        @property
        def target(self):
            return self

        def __contains__(self, key):
            return key["id"] in registered

        def make_fetch(self, key):
            return (key["id"],)

        def make_compute(self, key, *fetched):
            computed.append(key["id"])
            if release is not None:
                release.wait(timeout=5)
            return (key["id"],)

        def make_insert(self, key, *computed_result):
            registered.append(key["id"])

    return Table


def _populate1(table, key, jobs=None):
    return table._populate1(
        key, jobs, suppress_errors=False, return_exception_objects=False
    )


def test_default_takes_no_lock():
    """Tables that do not opt in issue no lock queries."""
    computed, registered = [], []
    connection = _Connection(_LockServer())
    table = _table_class(locked=False, computed=computed, registered=registered)

    assert _populate1(table(connection), {"id": "a"}) is True
    assert connection.queries == []
    assert registered == ["a"]


def test_locked_populate_takes_and_releases_the_key_lock():
    """An opted-in populate holds the key's lock and frees it after."""
    computed, registered = [], []
    server = _LockServer()
    connection = _Connection(server)
    table = _table_class(locked=True, computed=computed, registered=registered)

    assert _populate1(table(connection), {"id": "a"}) is True
    assert connection.queries == ["SELECT GET_LOCK", "SELECT RELEASE_LOCK"]
    assert not any(lock.locked() for lock in server.locks.values())


def test_waiting_job_skips_a_key_another_job_populated(monkeypatch):
    """A second job waits for the first, then skips the key uncomputed."""
    from spyglass.utils.mixins import populate

    messages = []
    monkeypatch.setattr(populate.logger, "info", messages.append)
    computed, registered = [], []
    server = _LockServer()
    release = threading.Event()
    table = _table_class(
        locked=True, computed=computed, registered=registered, release=release
    )
    results = {}

    first = threading.Thread(
        target=lambda: results.setdefault(
            "first", _populate1(table(_Connection(server)), {"id": "a"})
        )
    )
    first.start()
    _wait_until(lambda: computed)  # the first job computes, holding the lock
    second = threading.Thread(
        target=lambda: results.setdefault(
            "second", _populate1(table(_Connection(server)), {"id": "a"})
        )
    )
    second.start()
    _wait_until(lambda: messages)  # the second job found the lock taken
    release.set()
    first.join(5)
    second.join(5)

    assert results == {"first": True, "second": False}
    assert computed == ["a"]
    assert registered == ["a"]
    assert "waiting for the lock" in messages[0]


def test_reserving_job_skips_a_held_key_without_waiting(monkeypatch):
    """With ``reserve_jobs``, a taken lock skips the key, like a reservation."""
    from spyglass.utils.mixins import populate

    messages = []
    monkeypatch.setattr(populate.logger, "info", messages.append)
    computed, registered = [], []
    server = _LockServer()
    release = threading.Event()
    table = _table_class(
        locked=True, computed=computed, registered=registered, release=release
    )
    results = {}
    first = threading.Thread(
        target=lambda: results.setdefault(
            "first", _populate1(table(_Connection(server)), {"id": "a"})
        )
    )
    first.start()
    _wait_until(lambda: computed)  # the first job computes, holding the lock
    jobs, connection = _Jobs(), _Connection(server)

    skipped = _populate1(table(connection), {"id": "a"}, jobs=jobs)
    still_computing = first.is_alive()
    release.set()
    first.join(5)

    assert skipped is False
    assert still_computing
    assert jobs.reserved == []
    assert connection.queries == ["SELECT GET_LOCK"]  # one try, no release
    assert len(messages) == 1 and "skipping" in messages[0]
    assert computed == ["a"]
    assert results == {"first": True}


def test_reserving_job_populates_a_free_key():
    """With ``reserve_jobs``, a free key is locked, reserved and populated."""
    computed, registered = [], []
    server = _LockServer()
    connection, jobs = _Connection(server), _Jobs()
    table = _table_class(locked=True, computed=computed, registered=registered)

    assert _populate1(table(connection), {"id": "a"}, jobs=jobs) is True
    assert jobs.reserved == [{"id": "a"}]
    assert registered == ["a"]
    assert connection.queries == ["SELECT GET_LOCK", "SELECT RELEASE_LOCK"]
    assert not any(lock.locked() for lock in server.locks.values())


@pytest.mark.parametrize("reserving", [False, True])
def test_lock_error_still_populates(monkeypatch, reserving):
    """A failing GET_LOCK is logged and the populate goes ahead."""
    from spyglass.utils.mixins import populate

    warnings = []
    monkeypatch.setattr(populate.logger, "warning", warnings.append)
    computed, registered = [], []

    class _BrokenLocks(_Connection):
        def query(self, sql, args=()):
            raise RuntimeError("simulated GET_LOCK failure")

    table = _table_class(locked=True, computed=computed, registered=registered)

    jobs = _Jobs() if reserving else None
    broken = table(_BrokenLocks(_LockServer()))

    assert _populate1(broken, {"id": "a"}, jobs=jobs) is True
    assert registered == ["a"]
    assert "unavailable" in warnings[0]


@pytest.mark.parametrize("reserving", [False, True])
def test_lock_the_server_cannot_report_still_populates(reserving):
    """A NULL from GET_LOCK is not read as another job holding the key."""
    computed, registered = [], []

    class _NullLocks(_Connection):
        def query(self, sql, args=()):
            self.queries.append(sql.split("(")[0])
            return _Result(None)

    connection = _NullLocks(_LockServer())
    table = _table_class(locked=True, computed=computed, registered=registered)
    jobs = _Jobs() if reserving else None

    assert _populate1(table(connection), {"id": "a"}, jobs=jobs) is True
    assert connection.queries == ["SELECT GET_LOCK"]  # nothing to release


def test_lock_name_separates_key_values():
    """Keys whose values only concatenate alike take different locks."""
    from spyglass.utils.mixins.populate import _lock_name

    names = {
        _lock_name(_LockTable, key)
        for key in ({"a": 1, "b": 23}, {"a": 12, "b": 3}, {"a": 1, "c": 23})
    }

    assert len(names) == 3
    assert all(len(name) <= 64 for name in names)


class _LockTable:
    full_table_name = "`test`.`populate_key_lock`"
    primary_key = ["id"]


@pytest.fixture
def two_sessions(dj_conn):
    """A stand-in table on the test connection and on a second session."""
    import datajoint as dj

    other = dj.Connection(
        dj.config["database.host"],
        dj.config["database.user"],
        dj.config["database.password"],
        port=dj.config["database.port"],
    )
    holder, waiter = _LockTable(), _LockTable()
    holder.connection, waiter.connection = dj.conn(), other
    yield holder, waiter
    other.close()


def test_key_lock_excludes_another_session(monkeypatch, two_sessions):
    """On MySQL, a second session waits on a held key lock, then takes it."""
    from spyglass.utils.mixins import populate

    holder, waiter = two_sessions
    warnings = []
    monkeypatch.setattr(populate.logger, "warning", warnings.append)
    monkeypatch.setattr(populate, "POPULATE_LOCK_TIMEOUT_S", 1)
    key = {"id": "exclusion"}

    with populate.populate_key_lock(holder, key) as held:
        assert held is True
        with populate.populate_key_lock(waiter, key) as while_held:
            assert while_held is False
        assert "still held after 1 s" in warnings[0]
        with populate.populate_key_lock(waiter, key, wait=False) as no_wait:
            assert no_wait is False
        assert len(warnings) == 1  # not waiting is not a timeout
    with populate.populate_key_lock(waiter, key) as after_release:
        assert after_release is True


@pytest.fixture(scope="module")
def wide_table(dj_conn):
    """A computed table whose primary key is wider than its populate key."""
    import datajoint as dj

    from spyglass.utils.mixins.populate import PopulateMixin

    schema = dj.Schema("test_populate_key_lock", connection=dj_conn)

    @schema
    class LockSource(dj.Lookup):
        definition = """
        id: int
        """
        contents = [(1,), (2,)]

    @schema
    class Wide(PopulateMixin, dj.Computed):
        definition = """
        -> LockSource
        part: int
        ---
        note: varchar(8)
        """
        _populate_key_lock = True

        def _log_install_once(self):
            pass

        def make_fetch(self, key):
            return (key["id"],)

        def make_compute(self, key, *fetched):
            return (key["id"],)

        def make_insert(self, key, *computed):
            self.insert1({**key, "part": 0, "note": "made"})

    yield Wide
    schema.drop(force=True)


@pytest.fixture
def populate_lock_taken(wide_table):
    """Whether a second session finds the lock populate takes for a key."""
    import datajoint as dj

    from spyglass.utils.mixins import populate

    class _OtherSession:
        full_table_name = wide_table.full_table_name
        connection = dj.Connection(
            dj.config["database.host"],
            dj.config["database.user"],
            dj.config["database.password"],
            port=dj.config["database.port"],
        )

    def taken(key):
        with populate._key_lock(_OtherSession, key, wait=False) as acquired:
            return acquired is False

    yield taken
    _OtherSession.connection.close()


@pytest.mark.parametrize("as_class", [True, False])
def test_key_lock_takes_the_lock_populate_takes(
    wide_table, populate_lock_taken, as_class
):
    """A full row, on a class or an instance, locks that row's populate key."""
    from spyglass.utils.mixins import populate

    table = wide_table if as_class else wide_table()
    row = {"id": 1, "part": 5, "note": "x"}

    with populate.populate_key_lock(table, row) as held:
        assert held is True
        assert populate_lock_taken({"id": 1})
        assert not populate_lock_taken({"id": 2})
    assert not populate_lock_taken({"id": 1})


@pytest.mark.parametrize("key", [{}, {"ID": 1}, {"part": 5, "note": "x"}])
def test_key_lock_refuses_a_key_populate_would_not_lock(wide_table, key):
    """A key without the populate key's attributes raises, naming the table."""
    from spyglass.utils.mixins import populate

    with pytest.raises(ValueError, match="Wide populate lock needs \\['id'\\]"):
        with populate.populate_key_lock(wide_table, key):
            pass


def test_populate_and_key_lock_take_the_same_lock(wide_table, monkeypatch):
    """A real populate locks the name ``populate_key_lock`` gives its row."""
    from spyglass.utils.mixins import populate

    names, get_lock = [], populate._get_lock

    def recording(connection, name, timeout_s):
        names.append(name)
        return get_lock(connection, name, timeout_s)

    monkeypatch.setattr(populate, "_get_lock", recording)

    wide_table.populate({"id": 2})
    row = (wide_table & {"id": 2}).fetch1()
    with populate.populate_key_lock(wide_table, row) as held:
        assert held is True

    assert row["note"] == "made"
    assert len(names) == 2 and names[0] == names[1]
