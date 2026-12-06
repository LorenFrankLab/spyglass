"""Tests for the test-database container manager, with a fake Docker client."""

from types import SimpleNamespace

import docker
import pytest

from tests.container import DockerMySQLManager


class _FakeContainers:
    """Stand-in for ``docker_client.containers`` holding at most one container."""

    def __init__(self):
        self.container = None
        self.n_run = 0

    def get(self, name):
        if self.container is None:
            raise docker.errors.NotFound(name)
        return self.container

    def run(self, **kwargs):
        self.n_run += 1
        self.container = SimpleNamespace(
            name=kwargs["name"],
            status="running",
            health="healthy",
            attrs={"NetworkSettings": {"Ports": {}}},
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
    manager = DockerMySQLManager(
        container_name="fake", port=1, restart=True, shutdown=False
    )
    return manager, containers


def test_container_starts_on_first_wait(manager):
    manager, containers = manager
    assert containers.n_run == 0

    manager.wait()
    manager.wait()

    assert containers.n_run == 1


def test_wait_after_stop_starts_no_container(manager):
    """A query after teardown must not get a new, empty database."""
    manager, containers = manager
    manager.wait()
    manager.stop()

    manager.wait()

    assert containers.n_run == 1
    assert manager.container_status is None
