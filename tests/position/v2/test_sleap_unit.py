"""Unit tests for SLEAP support."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers: build synthetic .analysis.h5 without a SLEAP install
# ---------------------------------------------------------------------------

NODE_NAMES = ["nose", "earL", "tailBase"]
N_FRAMES = 10
N_NODES = len(NODE_NAMES)
N_TRACKS_SINGLE = 1
RNG = np.random.default_rng(0)


def _write_single_animal_h5(path, include_point_scores=True, nan_frame=None):
    """Write a minimal single-track SLEAP analysis h5."""
    import h5py

    tracks = (
        RNG.random((N_TRACKS_SINGLE, 2, N_NODES, N_FRAMES)).astype(np.float32)
        * 100
    )
    if nan_frame is not None:
        tracks[0, :, 0, nan_frame] = np.nan

    point_scores = (
        RNG.random((N_TRACKS_SINGLE, N_NODES, N_FRAMES)).astype(np.float32)
        * 0.4
        + 0.6
    )
    instance_scores = point_scores.mean(axis=1)  # (n_tracks, n_frames)
    track_occupancy = np.ones((N_FRAMES, N_TRACKS_SINGLE), dtype=bool)

    with h5py.File(path, "w") as f:
        f.create_dataset("node_names", data=np.array(NODE_NAMES, dtype="S"))
        f.create_dataset("track_names", data=np.array(["animal0"], dtype="S"))
        f.create_dataset("tracks", data=tracks)
        f.create_dataset("instance_scores", data=instance_scores)
        f.create_dataset("track_occupancy", data=track_occupancy)
        if include_point_scores:
            f.create_dataset("point_scores", data=point_scores)

    return tracks, point_scores, instance_scores


def _write_multi_animal_h5(path, n_tracks=2):
    """Write a minimal multi-track SLEAP analysis h5."""
    import h5py

    tracks = (
        RNG.random((n_tracks, 2, N_NODES, N_FRAMES)).astype(np.float32) * 100
    )
    point_scores = (
        RNG.random((n_tracks, N_NODES, N_FRAMES)).astype(np.float32) * 0.4 + 0.6
    )
    instance_scores = point_scores.mean(axis=1)  # (n_tracks, n_frames)
    # Track 1 has more occupied frames than track 0
    track_occupancy = np.zeros((N_FRAMES, n_tracks), dtype=bool)
    track_occupancy[:4, 0] = True  # 4 frames
    track_occupancy[:8, 1] = True  # 8 frames

    track_names = [f"animal{i}" for i in range(n_tracks)]

    with h5py.File(path, "w") as f:
        f.create_dataset("node_names", data=np.array(NODE_NAMES, dtype="S"))
        f.create_dataset("track_names", data=np.array(track_names, dtype="S"))
        f.create_dataset("tracks", data=tracks)
        f.create_dataset("point_scores", data=point_scores)
        f.create_dataset("instance_scores", data=instance_scores)
        f.create_dataset("track_occupancy", data=track_occupancy)

    return tracks, point_scores, track_occupancy


# ---------------------------------------------------------------------------
# parse_sleap_analysis_h5
# ---------------------------------------------------------------------------


class TestParseSleapAnalysisH5:
    """Tests for spyglass.position.utils.sleap_io.parse_sleap_analysis_h5."""

    @pytest.fixture
    def single_h5(self, tmp_path):
        path = tmp_path / "single.analysis.h5"
        tracks, point_scores, _ = _write_single_animal_h5(path)
        return path, tracks, point_scores

    @pytest.fixture
    def nan_h5(self, tmp_path):
        """Single-animal h5 with NaN at frame 3, node 0."""
        path = tmp_path / "nan.analysis.h5"
        tracks, point_scores, _ = _write_single_animal_h5(path, nan_frame=3)
        return path, tracks, point_scores

    @pytest.fixture
    def no_point_scores_h5(self, tmp_path):
        """Single-animal h5 WITHOUT point_scores dataset."""
        path = tmp_path / "nops.analysis.h5"
        tracks, _, instance_scores = _write_single_animal_h5(
            path, include_point_scores=False
        )
        return path, tracks, instance_scores

    @pytest.fixture
    def multi_h5(self, tmp_path):
        path = tmp_path / "multi.analysis.h5"
        tracks, point_scores, track_occupancy = _write_multi_animal_h5(path)
        return path, tracks, point_scores, track_occupancy

    def test_column_structure(self, single_h5):
        from spyglass.position.utils.sleap_io import parse_sleap_analysis_h5

        path, _, _ = single_h5
        df = parse_sleap_analysis_h5(path)

        assert isinstance(df.columns, pd.MultiIndex)
        assert df.columns.nlevels == 2
        level_0 = df.columns.get_level_values(0).unique().tolist()
        level_1 = df.columns.get_level_values(1).unique().tolist()
        assert set(level_0) == set(NODE_NAMES)
        assert set(level_1) == {"x", "y", "likelihood"}

    def test_index_is_integer(self, single_h5):
        from spyglass.position.utils.sleap_io import parse_sleap_analysis_h5

        path, _, _ = single_h5
        df = parse_sleap_analysis_h5(path)

        assert len(df) == N_FRAMES
        assert list(df.index) == list(range(N_FRAMES))

    def test_return_metadata_false(self, single_h5):
        from spyglass.position.utils.sleap_io import parse_sleap_analysis_h5

        path, _, _ = single_h5
        result = parse_sleap_analysis_h5(path, return_metadata=False)
        # return_metadata=False yields the bare DataFrame, not a 3-tuple
        assert not isinstance(result, tuple)
        assert result.shape == (N_FRAMES, N_NODES * 3)

    def test_return_metadata_true(self, single_h5):
        from spyglass.position.utils.sleap_io import parse_sleap_analysis_h5

        path, _, _ = single_h5
        result = parse_sleap_analysis_h5(path, return_metadata=True)
        assert isinstance(result, tuple) and len(result) == 3
        df, scorer, bodyparts = result
        assert df.shape == (N_FRAMES, N_NODES * 3)
        # single-track fixture writes track_names=["animal0"]
        assert scorer == "animal0"
        # node order is preserved from the h5 node_names dataset
        assert list(bodyparts) == NODE_NAMES

    def test_nan_preserved(self, nan_h5):
        from spyglass.position.utils.sleap_io import parse_sleap_analysis_h5

        path, tracks, _ = nan_h5
        df = parse_sleap_analysis_h5(path)

        bp = NODE_NAMES[0]
        assert np.isnan(df.loc[3, (bp, "x")])
        assert np.isnan(df.loc[3, (bp, "y")])
        # Other frames for same bodypart should not be NaN
        assert not np.isnan(df.loc[0, (bp, "x")])

    def test_no_point_scores_fallback(self, no_point_scores_h5):
        """When point_scores absent, likelihood comes from instance_scores."""
        from spyglass.position.utils.sleap_io import parse_sleap_analysis_h5

        path, tracks, instance_scores = no_point_scores_h5
        df = parse_sleap_analysis_h5(path)

        # All bodyparts in the same frame share the same likelihood
        # (broadcast from instance_scores)
        for bp in NODE_NAMES:
            assert not df[(bp, "likelihood")].isna().any()
        # All bodyparts at same frame have equal likelihood (broadcast)
        for i in range(N_FRAMES):
            likelihoods = [df.loc[i, (bp, "likelihood")] for bp in NODE_NAMES]
            assert len(set(likelihoods)) == 1

    def test_multi_animal_default_selects_highest_occupancy(self, multi_h5):
        """Default track selection picks track 1 (8 frames) over track 0 (4)."""
        from spyglass.position.utils.sleap_io import parse_sleap_analysis_h5

        path, tracks, point_scores, track_occupancy = multi_h5
        _, scorer, _ = parse_sleap_analysis_h5(path, return_metadata=True)
        assert scorer == "animal1"

    def test_multi_animal_track_index_override(self, multi_h5):
        """Explicit track_index=0 selects track 0."""
        from spyglass.position.utils.sleap_io import parse_sleap_analysis_h5

        path, tracks, point_scores, _ = multi_h5
        _, scorer, _ = parse_sleap_analysis_h5(
            path, return_metadata=True, track_index=0
        )
        assert scorer == "animal0"

    def test_track_index_out_of_range(self, multi_h5):
        from spyglass.position.utils.sleap_io import parse_sleap_analysis_h5

        path, _, _, _ = multi_h5
        with pytest.raises(ValueError, match="out of range"):
            parse_sleap_analysis_h5(path, track_index=99)

    def test_file_not_found(self, tmp_path):
        from spyglass.position.utils.sleap_io import parse_sleap_analysis_h5

        with pytest.raises(FileNotFoundError):
            parse_sleap_analysis_h5(tmp_path / "nonexistent.analysis.h5")


# ---------------------------------------------------------------------------
# SLEAPStrategy.train_model + ModelSelection.training_labels_path
# ---------------------------------------------------------------------------


class TestSLEAPStrategyTraining:
    """Unit tests for SLEAPStrategy training-related methods."""

    def test_supports_training_true(self):
        from spyglass.position.utils.tool_strategies import SLEAPStrategy

        strategy = SLEAPStrategy()
        assert strategy.supports_training is True

    def test_train_model_raises_when_no_labels(self):
        """train_model raises ValueError when training_labels_path is NULL."""
        from spyglass.position.utils.tool_strategies import SLEAPStrategy

        strategy = SLEAPStrategy()
        sel_entry = {"training_labels_path": None}
        with pytest.raises(ValueError, match="training_labels_path"):
            strategy.train_model(
                key={},
                params={},
                skeleton_id=None,
                vid_group={},
                sel_entry=sel_entry,
                model_instance=MagicMock(),
            )

    def test_train_model_raises_for_missing_config(self, tmp_path):
        """train_model raises FileNotFoundError for missing config."""
        from spyglass.position.utils.tool_strategies import SLEAPStrategy

        strategy = SLEAPStrategy()
        sel_entry = {
            "training_labels_path": str(tmp_path / "labels.slp"),
            "parent_id": None,
        }
        params = {"initial_config": str(tmp_path / "nonexistent_config.json")}
        with pytest.raises(FileNotFoundError, match="labels"):
            strategy.train_model(
                key={},
                params=params,
                skeleton_id=None,
                vid_group={},
                sel_entry=sel_entry,
                model_instance=MagicMock(),
            )

    def test_train_model_raises_for_missing_labels(self, tmp_path):
        """train_model raises FileNotFoundError for missing labels file."""
        from spyglass.position.utils.tool_strategies import SLEAPStrategy

        strategy = SLEAPStrategy()
        config_file = tmp_path / "config.json"
        config_file.write_text("{}")

        sel_entry = {
            "training_labels_path": str(tmp_path / "missing_labels.slp"),
            "parent_id": None,
        }
        params = {"initial_config": str(config_file)}
        with pytest.raises(FileNotFoundError, match="labels"):
            strategy.train_model(
                key={},
                params=params,
                skeleton_id=None,
                vid_group={},
                sel_entry=sel_entry,
                model_instance=MagicMock(),
            )

    @patch("subprocess.run")
    def test_train_model_calls_sleap_train(self, mock_run, tmp_path):
        """train_model calls sleap-train subprocess with correct args."""
        from spyglass.position.utils.tool_strategies import SLEAPStrategy

        # Create dummy files
        config_file = tmp_path / "config.json"
        config_file.write_text("{}")
        labels_file = tmp_path / "labels.slp"
        labels_file.write_text("")
        model_dir = tmp_path / "models" / "test_run"
        model_dir.mkdir(parents=True)

        mock_run.return_value = MagicMock(returncode=0)

        strategy = SLEAPStrategy()
        sel_entry = {
            "training_labels_path": str(labels_file),
            "parent_id": None,
        }
        params = {
            "initial_config": str(config_file),
            "run_name": "test_run",
            "output_dir": str(tmp_path / "models"),
        }
        mock_instance = MagicMock()
        mock_instance._info_msg = MagicMock()
        mock_instance._warn_msg = MagicMock()

        # Patch model directory discovery, which avoids a real SLEAP output
        with patch.object(
            strategy, "_find_model_output_dir", return_value=model_dir
        ):
            with patch(
                "spyglass.position.utils.protocols.default_pk_name",
                return_value="test_model_id",
            ):
                strategy.train_model(
                    key={},
                    params=params,
                    skeleton_id=None,
                    vid_group={},
                    sel_entry=sel_entry,
                    model_instance=mock_instance,
                )

        assert mock_run.called
        cmd = mock_run.call_args[0][0]
        assert "sleap-train" in cmd
        assert str(config_file) in cmd
        assert str(labels_file) in cmd


# ---------------------------------------------------------------------------
# SLEAPStrategy.evaluate_model
# ---------------------------------------------------------------------------


class TestSLEAPStrategyEvaluation:
    """Unit tests for SLEAPStrategy.evaluate_model."""

    @patch("subprocess.run")
    def test_evaluate_returns_dict_with_required_keys(self, mock_run, tmp_path):
        """evaluate_model returns dict with oks and mAP keys."""
        from spyglass.position.utils.tool_strategies import SLEAPStrategy

        model_dir = tmp_path / "models" / "my_model"
        model_dir.mkdir(parents=True)
        labels_file = tmp_path / "labels.slp"
        labels_file.write_text("")

        # Simulate sleap-eval writing a JSON result
        import json

        eval_result = {"oks": 0.85, "mAP": 0.78}
        result_file = tmp_path / "eval_results.json"
        result_file.write_text(json.dumps(eval_result))

        mock_run.return_value = MagicMock(returncode=0)

        strategy = SLEAPStrategy()
        model_entry = {"model_path": str(model_dir)}
        params_entry = {
            "params": {
                "training_labels": str(labels_file),
                "eval_output": str(result_file),
            }
        }
        mock_instance = MagicMock()

        with patch.object(
            strategy, "_parse_eval_results", return_value=eval_result
        ):
            result = strategy.evaluate_model(
                model_entry=model_entry,
                params_entry=params_entry,
                model_instance=mock_instance,
            )

        # evaluate_model returns _parse_eval_results' dict unchanged
        assert result == {"oks": 0.85, "mAP": 0.78}


# ---------------------------------------------------------------------------
# _load_pose_data SLEAP branch
# ---------------------------------------------------------------------------


class TestLoadPoseDataSLEAP:
    """Tests for PoseEstim._load_pose_data with tool='SLEAP'."""

    def _make_single_h5(self, path):
        """Write a minimal single-track .analysis.h5 for loading tests."""
        import h5py

        tracks = np.zeros((1, 2, 2, 5), dtype=np.float32)
        tracks[0, 0, :, :] = np.arange(5)[None, :]  # x values
        tracks[0, 1, :, :] = np.arange(5)[None, :] + 10  # y values
        point_scores = np.ones((1, 2, 5), dtype=np.float32) * 0.9
        instance_scores = np.ones((1, 5), dtype=np.float32) * 0.9
        track_occupancy = np.ones((5, 1), dtype=bool)
        node_names = ["nose", "tail"]

        with h5py.File(path, "w") as f:
            f.create_dataset("node_names", data=np.array(node_names, dtype="S"))
            f.create_dataset(
                "track_names", data=np.array(["animal0"], dtype="S")
            )
            f.create_dataset("tracks", data=tracks)
            f.create_dataset("point_scores", data=point_scores)
            f.create_dataset("instance_scores", data=instance_scores)
            f.create_dataset("track_occupancy", data=track_occupancy)

    def test_load_pose_data_sleap_returns_tuple(self, tmp_path):
        """_load_pose_data('SLEAP', ...) returns (df, scorer, bodyparts)."""
        from spyglass.position.v2.estim import PoseEstim

        h5_path = tmp_path / "test.analysis.h5"
        self._make_single_h5(h5_path)

        estim = PoseEstim()
        result = estim._load_pose_data("SLEAP", str(h5_path))

        assert isinstance(result, tuple) and len(result) == 3
        df, scorer, bodyparts = result
        assert df.shape == (5, 2 * 3)  # 5 frames, 2 nodes × (x, y, likelihood)
        # _make_single_h5 writes track_names=["animal0"], nodes nose/tail
        assert scorer == "animal0"
        assert list(bodyparts) == ["nose", "tail"]

    def test_load_pose_data_sleap_3level_columns(self, tmp_path):
        """SLEAP DataFrame is promoted to 3-level MultiIndex."""
        from spyglass.position.v2.estim import PoseEstim

        h5_path = tmp_path / "test.analysis.h5"
        self._make_single_h5(h5_path)

        estim = PoseEstim()
        df, scorer, bodyparts = estim._load_pose_data("SLEAP", str(h5_path))

        assert df.columns.nlevels == 3
        assert list(df.columns.names) == ["scorer", "bodyparts", "coords"]
        # Top level must be the scorer (track_names=["animal0"])
        assert scorer == "animal0"
        top_levels = df.columns.get_level_values(0).unique().tolist()
        assert top_levels == ["animal0"]
        # Innermost level must contain x, y, likelihood
        coord_levels = df.columns.get_level_values(2).unique().tolist()
        assert set(coord_levels) == {"x", "y", "likelihood"}
        # _make_single_h5 pins tracks[0,0]=arange(5) as x, arange(5)+10 as y,
        # point_scores=0.9. The transpose in parse_sleap_analysis_h5 must map
        # these through unchanged.
        assert df[("animal0", "nose", "x")].tolist() == [0, 1, 2, 3, 4]
        assert df[("animal0", "nose", "y")].tolist() == [10, 11, 12, 13, 14]
        assert df[("animal0", "tail", "x")].tolist() == [0, 1, 2, 3, 4]
        np.testing.assert_allclose(
            df[("animal0", "nose", "likelihood")].to_numpy(), 0.9
        )

    def test_load_pose_data_unsupported_tool_raises(self):
        """_load_pose_data raises ValueError for unknown tools."""
        from spyglass.position.v2.estim import PoseEstim

        estim = PoseEstim()
        with pytest.raises(ValueError, match="Unsupported tool"):
            estim._load_pose_data("UNKNOWN_TOOL", "/fake/path.h5")


# ---------------------------------------------------------------------------
# PoseInferenceRunner.run_sleap_inference
# ---------------------------------------------------------------------------


class TestRunSleapInference:
    """Unit tests for PoseInferenceRunner.run_sleap_inference."""

    def test_raises_for_missing_video(self, tmp_path):
        """run_sleap_inference raises FileNotFoundError for missing video."""
        from spyglass.position.v2.utils.nwb_io import PoseInferenceRunner

        model_dir = tmp_path / "model"
        model_dir.mkdir()

        runner = PoseInferenceRunner()
        with pytest.raises(FileNotFoundError, match="Video not found"):
            runner.run_sleap_inference(
                model_info={"model_path": str(model_dir)},
                video_path=str(tmp_path / "nonexistent.avi"),
            )

    def test_raises_for_missing_model(self, tmp_path):
        """run_sleap_inference raises FileNotFoundError for missing model."""
        from spyglass.position.v2.utils.nwb_io import PoseInferenceRunner

        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"MOCK")

        runner = PoseInferenceRunner()
        with pytest.raises(FileNotFoundError, match="model"):
            runner.run_sleap_inference(
                model_info={"model_path": str(tmp_path / "nonexistent_model")},
                video_path=str(video_file),
            )

    def _patched_sleap_modules(
        self, run_inference, save_analysis_h5, layout="0.3"
    ):
        """Build a sys.modules patch presenting one sleap-nn module layout.

        ``run_sleap_inference`` runs ``import sleap_io`` and resolves
        ``run_inference`` through ``SLEAPStrategy.resolve_run_inference``,
        which tries ``sleap_nn.legacy_predict`` (0.3) before
        ``sleap_nn.predict`` (0.2).
        The parent ``sleap_nn`` and the submodule must both be in
        ``sys.modules`` for a ``from`` import to resolve.

        A ``None`` entry is how sys.modules spells "this module does not
        exist": the import machinery raises ``ImportError`` for it. Spelling
        the absent path out beats leaving it off the dict, where resolution
        would depend on whether a MagicMock parent happens to yield an empty
        ``__path__``.

        Parameters
        ----------
        layout : {"0.3", "0.2", "neither"}
            Which module holds ``run_inference``, by default "0.3" -- what
            the ``sleap`` extra resolves to today.
        """
        import sys

        mock_sleap_io = MagicMock()
        mock_sleap_io.save_analysis_h5.side_effect = save_analysis_h5
        mock_sleap_io.load_file.return_value = MagicMock()

        holder = MagicMock()
        holder.run_inference.side_effect = run_inference

        modules = {
            "sleap_io": mock_sleap_io,
            "sleap_nn": MagicMock(),
            "sleap_nn.legacy_predict": None,
            "sleap_nn.predict": None,
        }
        if layout == "0.3":
            modules["sleap_nn.legacy_predict"] = holder
        elif layout == "0.2":
            modules["sleap_nn.predict"] = holder

        return patch.dict(sys.modules, modules)

    def test_produces_analysis_h5(self, tmp_path):
        """run_sleap_inference returns path to .analysis.h5 when h5 exists."""
        from spyglass.position.v2.utils.nwb_io import PoseInferenceRunner

        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"MOCK")

        model_dir = tmp_path / "model"
        model_dir.mkdir()

        h5_output = tmp_path / "test.analysis.h5"

        def fake_run_inference(*, output_path, **kwargs):
            Path(output_path).write_bytes(b"FAKE_SLP")
            return MagicMock()  # Labels object

        def fake_save_h5(labels, path):
            Path(path).write_bytes(b"FAKE_H5")

        with patch(
            "spyglass.position.v2.utils.nwb_io.resolve_model_path",
            return_value=model_dir,
        ):
            with self._patched_sleap_modules(fake_run_inference, fake_save_h5):
                runner = PoseInferenceRunner()
                result = runner.run_sleap_inference(
                    model_info={"model_path": str(model_dir)},
                    video_path=str(video_file),
                    destfolder=str(tmp_path),
                )

        assert result == str(h5_output)

    def test_fallback_to_slp_when_no_h5(self, tmp_path):
        """run_sleap_inference falls back to .slp path when h5 not created."""
        from spyglass.position.v2.utils.nwb_io import PoseInferenceRunner

        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"MOCK")

        model_dir = tmp_path / "model"
        model_dir.mkdir()

        slp_output = tmp_path / "test.predictions.slp"

        def fake_run_inference(*, output_path, **kwargs):
            # run_inference writes the .slp; analysis h5 export produces nothing
            Path(output_path).write_bytes(b"FAKE_SLP")
            return MagicMock()  # Labels object

        def fake_save_h5(labels, path):
            return None  # no h5 created

        with patch(
            "spyglass.position.v2.utils.nwb_io.resolve_model_path",
            return_value=model_dir,
        ):
            with self._patched_sleap_modules(fake_run_inference, fake_save_h5):
                runner = PoseInferenceRunner()
                result = runner.run_sleap_inference(
                    model_info={"model_path": str(model_dir)},
                    video_path=str(video_file),
                    destfolder=str(tmp_path),
                )

        assert result == str(slp_output)

    def _run_on(self, tmp_path, layout):
        """Run inference on one module layout; returns the output path."""
        from spyglass.position.v2.utils.nwb_io import PoseInferenceRunner

        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"MOCK")
        model_dir = tmp_path / "model"
        model_dir.mkdir()

        def fake_run_inference(*, output_path, **kwargs):
            Path(output_path).write_bytes(b"FAKE_SLP")
            return MagicMock()

        def fake_save_h5(labels, path):
            Path(path).write_bytes(b"FAKE_H5")

        with patch(
            "spyglass.position.v2.utils.nwb_io.resolve_model_path",
            return_value=model_dir,
        ):
            with self._patched_sleap_modules(
                fake_run_inference, fake_save_h5, layout=layout
            ):
                return PoseInferenceRunner().run_sleap_inference(
                    model_info={"model_path": str(model_dir)},
                    video_path=str(video_file),
                    destfolder=str(tmp_path),
                )

    def test_runs_on_sleap_nn_0_3(self, tmp_path):
        """sleap-nn >= 0.3 holds run_inference in legacy_predict.

        The version the ``sleap`` extra resolves to. Importing only 0.2's
        module path made this raise "SLEAP is not installed" against an
        installed package.
        """
        assert self._run_on(tmp_path, "0.3") == str(
            tmp_path / "test.analysis.h5"
        )

    def test_runs_on_sleap_nn_0_2(self, tmp_path):
        """sleap-nn 0.2 holds it in predict, which still resolves."""
        assert self._run_on(tmp_path, "0.2") == str(
            tmp_path / "test.analysis.h5"
        )

    def test_neither_module_path_names_both(self, tmp_path):
        """An installed sleap-nn with neither path is not "not installed".

        The message names every candidate and says what to do with a release
        that moved the function again, so the next move is a one-line table
        edit rather than a dependency pin.
        """
        with pytest.raises(ImportError) as exc:
            self._run_on(tmp_path, "neither")

        msg = str(exc.value)
        assert "sleap_nn.legacy_predict.run_inference" in msg
        assert "sleap_nn.predict.run_inference" in msg
        assert "RUN_INFERENCE_PATHS" in msg
        # The misdiagnosis this replaces.
        assert "is required for inference" not in msg

    def test_every_candidate_path_is_tried(self):
        """The table is the whole contract; nothing resolves outside it."""
        from spyglass.position.utils.tool_strategy_sleap import SLEAPStrategy

        assert SLEAPStrategy.RUN_INFERENCE_PATHS == (
            ("sleap_nn.legacy_predict", "run_inference"),
            ("sleap_nn.predict", "run_inference"),
        )

    def test_the_video_is_converted_before_sleap_reads_it(self, tmp_path):
        """sleap-io cannot open a raw .h264, so the path converts first.

        The DLC path has always called ``ensure_mp4``; this one did not, and
        sleap-io answered a registered .h264 with "Unknown video file type".
        """
        from spyglass.position.v2.utils.nwb_io import PoseInferenceRunner

        raw = tmp_path / "cam.h264"
        raw.write_bytes(b"MOCK")
        converted = tmp_path / "cam.mp4"
        converted.write_bytes(b"MOCK")
        model_dir = tmp_path / "model"
        model_dir.mkdir()

        def fake_run_inference(*, output_path, **kwargs):
            Path(output_path).write_bytes(b"FAKE_SLP")
            return MagicMock()

        def fake_save_h5(labels, path):
            Path(path).write_bytes(b"FAKE_H5")

        with (
            patch(
                "spyglass.position.v2.utils.nwb_io.resolve_model_path",
                return_value=model_dir,
            ),
            patch(
                "spyglass.position.utils.general.ensure_mp4",
                return_value=[str(converted)],
            ) as mock_ensure,
            self._patched_sleap_modules(fake_run_inference, fake_save_h5),
        ):
            result = PoseInferenceRunner().run_sleap_inference(
                model_info={"model_path": str(model_dir)},
                video_path=str(raw),
                destfolder=str(tmp_path),
            )

        assert mock_ensure.call_args[0][0] == [str(raw)]
        # The output is named for the converted file, which is what load mode
        # must then look for.
        assert result == str(tmp_path / "cam.analysis.h5")


# ---------------------------------------------------------------------------
# PoseEstim.run_inference SLEAP branch
# ---------------------------------------------------------------------------


class TestRunInferenceSLEAP:
    """Unit tests for PoseEstim.run_inference with tool='SLEAP'."""

    def test_run_inference_sleap_calls_runner(self, tmp_path):
        """run_inference dispatches to run_sleap_inference for SLEAP models."""
        from spyglass.position.v2.estim import PoseEstim

        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"MOCK")

        mock_model = MagicMock()
        mock_model.fetch1.return_value = {
            "model_id": "sleap_mdl",
            "model_params_id": "sleap_mp",
            "tool": "SLEAP",
            "model_path": str(tmp_path / "model"),
        }

        mock_params = MagicMock()
        mock_params.fetch1.return_value = {
            "model_params_id": "sleap_mp",
            "tool": "SLEAP",
            "params": {},
        }

        mock_runner = MagicMock()
        mock_runner.run_sleap_inference.return_value = str(
            tmp_path / "test.analysis.h5"
        )

        estim = PoseEstim()

        with (
            patch(
                "spyglass.position.v2.estim.Model",
                return_value=mock_model,
            ),
            patch(
                "spyglass.position.v2.estim.ModelParams",
                return_value=mock_params,
            ),
            patch.object(
                estim,
                "_get_inference_runner_cls",
                return_value=lambda: mock_runner,
            ),
        ):
            # Simulate DB lookup returning model info
            mock_model.__and__ = MagicMock(return_value=mock_model)
            mock_model.__bool__ = MagicMock(return_value=True)
            mock_params.__and__ = MagicMock(return_value=mock_params)

            estim.run_inference(
                model_key={"model_id": "sleap_mdl"},
                video_path=str(video_file),
            )

        assert mock_runner.run_sleap_inference.called


class TestConfidenceDefinition:
    """The stored confidence label names the tool that wrote the numbers.

    ``confidence_definition`` is the only record in the NWB of how to read the
    numbers beside it. It was hard-coded to "DLC likelihood score" in the
    tool-agnostic builder, so a SLEAP entry claimed a bounded likelihood for
    confidence-map peaks that reach 1.12 in the ``real_robot`` fixture.
    """

    def test_dlc_says_likelihood(self, pv2_estim):
        from spyglass.position.utils.tool_strategies import (
            ToolStrategyFactory,
        )

        strategy = ToolStrategyFactory.create_strategy("DLC")

        assert strategy.confidence_definition == "DLC likelihood score"

    def test_sleap_does_not_claim_a_likelihood(self, pv2_estim):
        from spyglass.position.utils.tool_strategies import (
            ToolStrategyFactory,
        )

        definition = ToolStrategyFactory.create_strategy(
            "SLEAP"
        ).confidence_definition

        assert "likelihood" not in definition.lower()
        assert "not bounded by 1" in definition

    def test_the_builder_writes_the_label_it_is_given(self, pv2_estim):
        """``build_pose_estimation`` stores it on every series."""
        from spyglass.position.v2.utils.nwb_io import NDXPoseBuilder

        n = 4
        timestamps = 1687474800.0 + np.arange(n) / 30.0
        columns = pd.MultiIndex.from_tuples(
            [
                ("sc", bp, c)
                for bp in ("nose", "tailBase")
                for c in ("x", "y", "likelihood")
            ],
            names=["scorer", "bodyparts", "coords"],
        )
        pose_df = pd.DataFrame(
            np.ones((n, 6)), columns=columns, index=timestamps
        )

        pose_estimation, _ = NDXPoseBuilder().build_pose_estimation(
            pose_df=pose_df,
            bodyparts=["nose", "tailBase"],
            scorer="sc",
            model_id="m1",
            timestamps=timestamps,
            source_software="SLEAP",
            confidence_definition="SLEAP point confidence score",
        )

        labels = {
            series.confidence_definition
            for series in pose_estimation.pose_estimation_series.values()
        }
        assert labels == {"SLEAP point confidence score"}

    def test_the_builder_still_defaults_to_dlc(self, pv2_estim):
        """Callers that pass nothing keep the previous label."""
        from spyglass.position.v2.utils.nwb_io import NDXPoseBuilder

        n = 4
        timestamps = 1687474800.0 + np.arange(n) / 30.0
        columns = pd.MultiIndex.from_tuples(
            [("sc", "nose", c) for c in ("x", "y", "likelihood")],
            names=["scorer", "bodyparts", "coords"],
        )
        pose_df = pd.DataFrame(
            np.ones((n, 3)), columns=columns, index=timestamps
        )

        pose_estimation, _ = NDXPoseBuilder().build_pose_estimation(
            pose_df=pose_df,
            bodyparts=["nose"],
            scorer="sc",
            model_id="m1",
            timestamps=timestamps,
        )

        series = list(pose_estimation.pose_estimation_series.values())[0]
        assert series.confidence_definition == "DLC likelihood score"


class TestResolveSleapAnalysisH5:
    """A ``.slp`` reaching the analysis-h5 parser raised ``KeyError``.

    ``find_output_files`` selects ``*.predictions.slp`` when no analysis h5 is
    beside it, and ``run_sleap_inference`` falls back to the ``.slp`` when
    ``save_analysis_h5`` wrote nothing -- so the pipeline's own output could
    reach ``parse_sleap_analysis_h5``, which reads the "matlab" layout and
    fails on the missing ``node_names`` dataset.
    """

    def test_an_analysis_h5_passes_straight_through(self, tmp_path):
        from spyglass.position.utils.sleap_io import (
            resolve_sleap_analysis_h5,
        )

        h5_path = tmp_path / "vid.analysis.h5"
        _write_single_animal_h5(h5_path)

        assert resolve_sleap_analysis_h5(h5_path) == h5_path

    def test_a_missing_file_is_named(self, tmp_path):
        from spyglass.position.utils.sleap_io import (
            resolve_sleap_analysis_h5,
        )

        with pytest.raises(FileNotFoundError, match="absent.analysis.h5"):
            resolve_sleap_analysis_h5(tmp_path / "absent.analysis.h5")

    def test_an_slp_is_converted(self, tmp_path):
        """sleap-io exports the analysis h5 the parser reads."""
        from spyglass.position.utils import sleap_io as sleap_io_mod

        slp_path = tmp_path / "vid.predictions.slp"
        slp_path.touch()
        expected_h5 = tmp_path / "vid.predictions.analysis.h5"

        fake = MagicMock()
        fake.load_file.return_value = "labels-object"
        fake.save_analysis_h5.side_effect = (
            lambda labels, out: _write_single_animal_h5(Path(out))
        )

        with patch.dict("sys.modules", {"sleap_io": fake}):
            resolved = sleap_io_mod.resolve_sleap_analysis_h5(slp_path)

        assert resolved == expected_h5
        assert expected_h5.exists()
        fake.load_file.assert_called_once_with(str(slp_path))
        fake.save_analysis_h5.assert_called_once_with(
            "labels-object", str(expected_h5)
        )

    def test_an_existing_conversion_is_reused(self, tmp_path):
        """No second export when the h5 is already beside the .slp."""
        from spyglass.position.utils import sleap_io as sleap_io_mod

        slp_path = tmp_path / "vid.predictions.slp"
        slp_path.touch()
        h5_path = tmp_path / "vid.predictions.analysis.h5"
        _write_single_animal_h5(h5_path)

        fake = MagicMock()
        with patch.dict("sys.modules", {"sleap_io": fake}):
            resolved = sleap_io_mod.resolve_sleap_analysis_h5(slp_path)

        assert resolved == h5_path
        fake.save_analysis_h5.assert_not_called()

    def test_the_converted_file_parses(self, tmp_path):
        """The point of converting: the parser reads what comes back."""
        from spyglass.position.utils.sleap_io import (
            parse_sleap_analysis_h5,
            resolve_sleap_analysis_h5,
        )

        slp_path = tmp_path / "vid.predictions.slp"
        slp_path.touch()

        fake = MagicMock()
        fake.save_analysis_h5.side_effect = (
            lambda labels, out: _write_single_animal_h5(Path(out))
        )

        with patch.dict("sys.modules", {"sleap_io": fake}):
            resolved = resolve_sleap_analysis_h5(slp_path)

        df, scorer, bodyparts = parse_sleap_analysis_h5(
            resolved, return_metadata=True
        )
        assert bodyparts == NODE_NAMES
        assert len(df) == N_FRAMES
