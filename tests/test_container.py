"""Tests for the test-database container manager, with a fake Docker client."""

from types import SimpleNamespace

import docker
import pytest

import tests.container as container
from tests.container import DockerMySQLManager


class _FakeContainers:
    """Stand-in for ``docker_client.containers`` holding at most one container."""

    def __init__(self):
        self.container = None
        self.n_run = 0
        self.health = "healthy"  # health of the next container run

    def get(self, name):
        if self.container is None:
            raise docker.errors.NotFound(name)
        return self.container

    def run(self, **kwargs):
        self.n_run += 1
        self.container = SimpleNamespace(
            name=kwargs["name"],
            status="running",
            health=self.health,
            reload=lambda: None,
            stop=lambda: None,
            remove=self._remove,
        )
        return self.container

    def _remove(self):
        self.container = None


@pytest.fixture
def manager(monkeypatch):
    """Manager whose Docker client is a fake, as pytest_configure builds it."""
    containers = _FakeContainers()
    monkeypatch.setattr(
        docker, "from_env", lambda: SimpleNamespace(containers=containers)
    )
    return DockerMySQLManager(
        container_name="fake", port=1, restart=True, shutdown=False
    )


def test_container_starts_on_first_wait(manager):
    assert manager.client.containers.n_run == 0

    manager.wait()
    manager.wait()

    assert manager.client.containers.n_run == 1


def test_wait_after_stop_starts_no_container(manager):
    """A query after teardown must not get a new, empty database."""
    manager.wait()
    manager.stop()

    manager.wait()

    assert manager.client.containers.n_run == 1
    assert manager.container_status is None


def test_wait_raises_once_when_container_never_healthy(manager, monkeypatch):
    """A database that cannot start fails every later wait without waiting."""
    sleeps = []
    monkeypatch.setattr(container.time, "sleep", sleeps.append)
    manager.client.containers.health = "unhealthy"

    with pytest.raises(RuntimeError, match="unhealthy after 6 s"):
        manager.wait(timeout=6, wait=3)
    assert sleeps == [3, 3]

    with pytest.raises(RuntimeError, match="unhealthy after 6 s"):
        manager.wait(timeout=6, wait=3)
    assert sleeps == [3, 3]
    assert manager.client.containers.n_run == 1
