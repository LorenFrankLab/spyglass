"""Critical tests for DLCStrategy training methods.

Tests the three core DLCStrategy methods that currently have 0% test coverage:
- _prepare_training_dataset()
- _execute_training()
- _localize_trained_model()

These tests focus on the internal logic and parameter processing while
mocking external DLC calls to avoid requiring GPU/trained models.

Note: Tests are structured to avoid DataJoint imports during collection.
"""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


def test_prepare_training_dataset(skip_if_no_dlc):
    """Test _prepare_training_dataset() method with mocked DLC calls."""
    with patch.dict(
        "sys.modules",
        {
            "datajoint": Mock(),
            "spyglass.common": Mock(),
            "spyglass.position.position_merge": Mock(),
        },
    ):
        # Import after mocking
        from spyglass.position.utils.tool_strategies import DLCStrategy

        strategy = DLCStrategy()
        model_instance = Mock()
        model_instance._info_msg = Mock()

        config_path = Path("/tmp/config.yaml")
        params = {"batch_size": 8, "engine": "pytorch"}
        config = {"project_path": "/tmp/project"}

        with (
            patch("deeplabcut.create_training_dataset") as mock_create,
            patch(
                "spyglass.position.utils.get_param_names",
                return_value=["batch_size"],
            ),
            patch("spyglass.position.utils.test_mode_suppress"),
        ):

            strategy._prepare_training_dataset(
                config_path, params, config, model_instance
            )

            # Verify DLC function called correctly (engine filtered out by
            # get_param_names; userfeedback=False always injected). Shuffles
            # names the shuffle being built: DLC 3 reads None as "the next
            # free index", which trains a different shuffle than the one
            # recorded.
            mock_create.assert_called_once_with(
                str(config_path),
                batch_size=8,
                userfeedback=False,
                Shuffles=[1],
            )
            # Verify info message was logged
            model_instance._info_msg.assert_called_once_with(
                "Creating DLC training dataset for shuffle 1..."
            )


def test_execute_training_basic(skip_if_no_dlc):
    """Test _execute_training() method with mocked DLC calls."""
    with patch.dict(
        "sys.modules",
        {
            "datajoint": Mock(),
            "spyglass.common": Mock(),
            "spyglass.position.position_merge": Mock(),
        },
    ):
        # Import after mocking
        from spyglass.position.utils.tool_strategies import DLCStrategy

        strategy = DLCStrategy()
        model_instance = Mock()
        model_instance._info_msg = Mock()

        config_path = Path("/tmp/config.yaml")
        params = {"maxiters": "1000", "shuffle": "1"}

        with (
            patch("deeplabcut.train_network") as mock_train,
            patch(
                "spyglass.position.utils.get_param_names",
                return_value=["maxiters", "shuffle"],
            ),
            patch("spyglass.position.utils.suppress_print_from_package"),
            patch("spyglass.position.utils.test_mode_suppress"),
        ):

            strategy._execute_training(config_path, params, model_instance)

            # Verify training was called with converted integer parameters
            mock_train.assert_called_once_with(
                str(config_path), maxiters=1000, shuffle=1
            )


def test_execute_training_test_mode(skip_if_no_dlc):
    """Test _execute_training() adjustments in test mode."""
    with patch.dict(
        "sys.modules",
        {
            "datajoint": Mock(),
            "spyglass.common": Mock(),
            "spyglass.position.position_merge": Mock(),
        },
    ):
        # Import after mocking
        from spyglass.position.utils.tool_strategies import DLCStrategy

        strategy = DLCStrategy()
        model_instance = Mock()
        model_instance._info_msg = Mock()

        config_path = Path("/tmp/config.yaml")
        params = {"test_mode": True, "maxiters": 1000}

        with (
            patch("deeplabcut.train_network") as mock_train,
            patch(
                "spyglass.position.utils.get_param_names",
                return_value=["maxiters"],
            ),
            patch("spyglass.position.utils.suppress_print_from_package"),
            patch("spyglass.position.utils.test_mode_suppress"),
            patch.dict("sys.modules", {"deeplabcut.core.engine": Mock()}),
        ):

            strategy._execute_training(config_path, params, model_instance)

            # Test mode caps maxiters at 2 and (DLC 3.x) adds
            # epochs/save_epochs=1.
            mock_train.assert_called_once_with(
                str(config_path),
                maxiters=2,
                epochs=1,
                save_epochs=1,
            )


def test_localize_trained_model_with_snapshots(tmp_path, skip_if_no_dlc):
    """Test _localize_trained_model() with existing snapshot files."""
    with patch.dict(
        "sys.modules",
        {
            "datajoint": Mock(),
            "spyglass.common": Mock(),
            "spyglass.position.position_merge": Mock(),
        },
    ):
        # Import after mocking
        from spyglass.position.utils.tool_strategies import DLCStrategy

        strategy = DLCStrategy()
        model_instance = Mock()
        model_instance._info_msg = Mock()
        model_instance._warn_msg = Mock()

        # Setup directory structure
        project_path = tmp_path / "test_project"
        project_path.mkdir()
        config_path = project_path / "config.yaml"
        config_path.touch()

        config = {"project_path": str(project_path)}

        # Mock DLC functions and config reading
        with (
            patch(
                "deeplabcut.utils.auxiliaryfunctions.read_config",
                return_value={
                    "TrainingFraction": [0.95],
                    "shuffle": 1,
                    "modelprefix": "",
                },
            ),
            patch(
                "deeplabcut.utils.get_model_folder",
                return_value="dlc-models/iteration-0/test-model",
            ),
        ):

            # Create mock training directory with snapshot files
            model_dir = project_path / "dlc-models/iteration-0/test-model"
            train_dir = model_dir / "train"
            train_dir.mkdir(parents=True)

            # Create mock snapshot files with timestamps
            snapshot1 = train_dir / "snapshot-100.index"
            snapshot2 = train_dir / "snapshot-200.index"
            snapshot1.touch()
            snapshot2.touch()

            # Patch the strategy's filesystem mtime lookup so snapshot-200 is
            # the most-recently-modified. RealFileSystem.getmtime reads
            # Path.stat, so patching os.path.getmtime is a silent no-op.
            with patch.object(strategy._fs, "getmtime") as mock_getmtime:
                mock_getmtime.side_effect = lambda p: {
                    str(snapshot1): 1000,
                    str(snapshot2): 2000,  # More recent
                }[str(p)]

                config_path, model_id, snapshot_path = (
                    strategy._localize_trained_model(config, model_instance)
                )

            # The most-recent snapshot (200) is the one reported.
            model_instance._info_msg.assert_called_with(
                f"Located trained model - snapshot: 200, model_id: {model_id}"
            )

            # Verify returned values
            assert config_path == project_path / "config.yaml"
            assert snapshot_path == snapshot2
            assert model_id.startswith("mdl-")
            # default_pk_name stamps UTC, so a naive local now() fails
            # for the hours when the two dates differ.
            assert datetime.now(timezone.utc).strftime("%Y%m%d") in model_id


def test_localize_trained_model_no_snapshots(tmp_path, skip_if_no_dlc):
    """Test _localize_trained_model() when no snapshot files exist."""
    with patch.dict(
        "sys.modules",
        {
            "datajoint": Mock(),
            "spyglass.common": Mock(),
            "spyglass.position.position_merge": Mock(),
        },
    ):
        # Import after mocking
        from spyglass.position.utils.tool_strategies import DLCStrategy

        strategy = DLCStrategy()
        model_instance = Mock()
        model_instance._info_msg = Mock()
        model_instance._warn_msg = Mock()

        project_path = tmp_path / "test_project"
        project_path.mkdir()
        config_path = project_path / "config.yaml"
        config_path.touch()

        config = {"project_path": str(project_path)}

        with (
            patch(
                "deeplabcut.utils.auxiliaryfunctions.read_config",
                return_value={
                    "TrainingFraction": [0.95],
                    "shuffle": 1,
                    "modelprefix": "",
                },
            ),
            patch(
                "deeplabcut.utils.get_model_folder",
                return_value="dlc-models/iteration-0/test-model",
            ),
        ):

            # Create training directory but no snapshot files
            model_dir = project_path / "dlc-models/iteration-0/test-model"
            train_dir = model_dir / "train"
            train_dir.mkdir(parents=True)

            config_path, model_id, snapshot_path = (
                strategy._localize_trained_model(config, model_instance)
            )

            # Verify warning was logged for missing snapshots
            model_instance._warn_msg.assert_called_with(
                "No snapshot files found after training"
            )

            # Verify snapshot defaults to 0
            model_instance._info_msg.assert_called_with(
                f"Located trained model - snapshot: 0, model_id: {model_id}"
            )
            assert snapshot_path is None


def test_localize_trained_model_missing_directory(tmp_path, skip_if_no_dlc):
    """Test _localize_trained_model() error when training directory missing."""
    with patch.dict(
        "sys.modules",
        {
            "datajoint": Mock(),
            "spyglass.common": Mock(),
            "spyglass.position.position_merge": Mock(),
        },
    ):
        # Import after mocking
        from spyglass.position.utils.tool_strategies import DLCStrategy

        strategy = DLCStrategy()
        model_instance = Mock()
        model_instance._info_msg = Mock()
        model_instance._warn_msg = Mock()

        project_path = tmp_path / "test_project"
        project_path.mkdir()
        config_path = project_path / "config.yaml"
        config_path.touch()

        config = {"project_path": str(project_path)}

        with (
            patch(
                "deeplabcut.utils.auxiliaryfunctions.read_config",
                return_value={
                    "TrainingFraction": [0.95],
                    "shuffle": 1,
                    "modelprefix": "",
                },
            ),
            patch(
                "deeplabcut.utils.get_model_folder",
                return_value="dlc-models/iteration-0/test-model",
            ),
        ):

            # Don't create the training directory
            with pytest.raises(
                FileNotFoundError, match="Training directory not found"
            ):
                strategy._localize_trained_model(config, model_instance)


class TestOccupiedShuffleGuard:
    """A shuffle holding snapshots is refused unless a parent is named.

    A second selection on an occupied shuffle retrains it from zero and
    writes over the snapshots the first model's row points at.
    """

    @staticmethod
    def _strategy():
        from spyglass.position.utils.tool_strategies import DLCStrategy

        return DLCStrategy()

    @staticmethod
    def _occupy(strategy, tmp_path, config, shuffle, snapshots=True):
        """Create the train folder DLC would, optionally with a snapshot."""
        from deeplabcut.utils.auxiliaryfunctions import get_model_folder

        folder = (
            tmp_path
            / get_model_folder(
                config["TrainingFraction"][0], shuffle, config, ""
            )
            / "train"
        )
        folder.mkdir(parents=True, exist_ok=True)
        if snapshots:
            (folder / "snapshot-001.pt").touch()
        return folder

    @staticmethod
    def _config(tmp_path):
        return {
            "Task": "guard",
            "date": "2026-01-01",
            "project_path": str(tmp_path),
            "TrainingFraction": [0.95],
            "iteration": 0,
        }

    def _run(self, strategy, tmp_path, config, params, parent_id=None):
        from unittest.mock import Mock, patch

        with (
            patch("deeplabcut.create_training_dataset"),
            patch("spyglass.position.utils.get_param_names", return_value=[]),
            patch("spyglass.position.utils.test_mode_suppress"),
            patch.object(strategy, "_shuffle_net_type", return_value=None),
        ):
            strategy._prepare_training_dataset(
                tmp_path / "config.yaml",
                params,
                config,
                Mock(),
                parent_id=parent_id,
            )

    def test_no_folder_means_no_guard(self, tmp_path, skip_if_no_dlc):
        """An unresolved folder leaves the guard silent.

        `model_train_folder` answers None for a folder it cannot resolve,
        which is also its answer where DeepLabCut is absent.
        """
        from unittest.mock import MagicMock, patch

        strategy = self._strategy()
        with (
            patch.object(
                type(strategy),
                "model_train_folder",
                staticmethod(lambda *a, **k: None),
            ),
            patch.object(strategy, "_shuffle_net_type", return_value=None),
            patch("deeplabcut.create_training_dataset"),
            patch("spyglass.position.utils.get_param_names", return_value=[]),
            patch("spyglass.position.utils.test_mode_suppress"),
        ):
            strategy._prepare_training_dataset(
                tmp_path / "config.yaml",
                {"shuffle": 1},
                self._config(tmp_path),
                MagicMock(),
            )

    def test_unimportable_dlc_resolves_no_folder(self, tmp_path):
        """The resolver answers None rather than raising."""
        import sys

        from unittest.mock import patch

        strategy = self._strategy()
        blocked = {
            name: None
            for name in list(sys.modules)
            if name.startswith("deeplabcut")
        }
        with patch.dict("sys.modules", blocked):
            assert (
                strategy.model_train_folder(
                    tmp_path / "config.yaml",
                    self._config(tmp_path),
                    1,
                    {},
                )
                is None
            )

    def test_occupied_shuffle_without_a_parent_raises(
        self, tmp_path, skip_if_no_dlc
    ):
        strategy = self._strategy()
        config = self._config(tmp_path)
        self._occupy(strategy, tmp_path, config, 1)

        with pytest.raises(ValueError, match="already holds trained weights"):
            self._run(strategy, tmp_path, config, {"shuffle": 1})

    def test_the_message_names_a_free_shuffle(self, tmp_path, skip_if_no_dlc):
        """Shuffles 1 and 2 taken, so the suggestion is 3."""
        strategy = self._strategy()
        config = self._config(tmp_path)
        self._occupy(strategy, tmp_path, config, 1)
        self._occupy(strategy, tmp_path, config, 2)

        with pytest.raises(ValueError, match="shuffle=3"):
            self._run(strategy, tmp_path, config, {"shuffle": 1})

    def test_the_message_offers_removing_the_folder(
        self, tmp_path, skip_if_no_dlc
    ):
        """The third route, for a shuffle the parameters pin."""
        strategy = self._strategy()
        config = self._config(tmp_path)
        folder = self._occupy(strategy, tmp_path, config, 1)

        with pytest.raises(ValueError, match="remove") as err:
            self._run(strategy, tmp_path, config, {"shuffle": 1})

        assert str(folder) in str(err.value)

    def test_a_continuation_may_write_into_its_own_shuffle(
        self, tmp_path, skip_if_no_dlc
    ):
        """Resuming is the one case that writes into an occupied folder."""
        strategy = self._strategy()
        config = self._config(tmp_path)
        self._occupy(strategy, tmp_path, config, 1)

        self._run(
            strategy, tmp_path, config, {"shuffle": 1}, parent_id="mdl-parent"
        )

    def test_an_empty_shuffle_proceeds(self, tmp_path, skip_if_no_dlc):
        """A folder with no snapshots is not occupied."""
        strategy = self._strategy()
        config = self._config(tmp_path)
        self._occupy(strategy, tmp_path, config, 1, snapshots=False)

        self._run(strategy, tmp_path, config, {"shuffle": 1})
