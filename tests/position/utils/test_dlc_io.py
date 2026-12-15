"""Tests for DLC I/O and parsing utilities.

HDF5 read/write (pytables) is a hard test dependency, so it is assumed
available and never gates a test. Only tests that need a real DeepLabCut
installation are gated, via the shared ``skip_if_no_dlc`` fixture defined in
``tests/position/conftest.py`` (which also honors ``--no-pose``).
"""

import numpy as np
import pandas as pd
import pytest


class TestDLCOutputParsing:
    """Test DLC output file parsing utilities."""

    @pytest.fixture
    def mock_dlc_dataframe(self):
        """Create a mock DLC DataFrame with MultiIndex columns."""
        # Create MultiIndex columns: [scorer, bodypart, coords]
        scorer = "DLC_resnet50_test_projectJun1shuffle1_100000"
        bodyparts = ["nose", "leftear", "rightear", "tailbase"]
        coords = ["x", "y", "likelihood"]

        columns = pd.MultiIndex.from_product(
            [[scorer], bodyparts, coords],
            names=["scorer", "bodypart", "coords"],
        )

        # Create sample data
        np.random.seed(42)  # For reproducible tests
        n_frames = 100
        data = np.random.rand(n_frames, len(columns))

        # Set likelihood values to be between 0 and 1
        likelihood_cols = [
            i for i, col in enumerate(columns) if col[2] == "likelihood"
        ]
        for i in likelihood_cols:
            data[:, i] = np.random.rand(n_frames) * 0.8 + 0.1  # 0.1 to 0.9

        # Set x/y coordinates to reasonable ranges
        xy_cols = [i for i, col in enumerate(columns) if col[2] in ["x", "y"]]
        for i in xy_cols:
            data[:, i] = np.random.rand(n_frames) * 500 + 100  # 100 to 600

        df = pd.DataFrame(data, columns=columns)
        return df, scorer, bodyparts

    @pytest.fixture
    def mock_dlc_h5_file(self, tmp_path, mock_dlc_dataframe):
        """Create a mock DLC H5 file."""
        df, scorer, bodyparts = mock_dlc_dataframe
        h5_path = tmp_path / "test_DLCproject_output.h5"
        df.to_hdf(h5_path, key="df_with_missing", mode="w")
        return h5_path, df, scorer, bodyparts

    @pytest.fixture
    def mock_dlc_csv_file(self, tmp_path, mock_dlc_dataframe):
        """Create a mock DLC CSV file."""
        df, scorer, bodyparts = mock_dlc_dataframe
        csv_path = tmp_path / "test_DLCproject_output.csv"
        df.to_csv(csv_path)
        return csv_path, df, scorer, bodyparts

    def test_parse_dlc_h5_output_with_metadata(
        self, mock_dlc_h5_file, parse_dlc_h5_output
    ):
        """Test parsing DLC H5 file with metadata extraction."""
        h5_path, original_df, expected_scorer, expected_bodyparts = (
            mock_dlc_h5_file
        )

        result = parse_dlc_h5_output(h5_path, return_metadata=True)

        assert len(result) == 3
        df, scorer, bodyparts = result

        # Metadata matches the fixture exactly (order preserved)
        assert scorer == expected_scorer
        assert scorer == "DLC_resnet50_test_projectJun1shuffle1_100000"
        assert bodyparts == expected_bodyparts
        assert bodyparts == ["nose", "leftear", "rightear", "tailbase"]

        # Column MultiIndex level values round-trip intact
        assert df.columns.names == ["scorer", "bodypart", "coords"]
        assert df.columns.get_level_values("scorer").unique().tolist() == [
            scorer
        ]
        assert df.columns.get_level_values("bodypart").unique().tolist() == [
            "nose",
            "leftear",
            "rightear",
            "tailbase",
        ]
        assert df.columns.get_level_values("coords").unique().tolist() == [
            "x",
            "y",
            "likelihood",
        ]

        # Exact shape and specific parsed cell values (seed=42 fixture)
        assert df.shape == (100, 12)
        assert df[(scorer, "nose", "x")].iloc[0] == pytest.approx(
            195.93366235937145
        )
        assert df[(scorer, "nose", "y")].iloc[0] == pytest.approx(
            582.91108057661
        )
        assert df[(scorer, "nose", "likelihood")].iloc[0] == pytest.approx(
            0.706610556743218
        )
        assert df[(scorer, "tailbase", "likelihood")].iloc[99] == pytest.approx(
            0.8153526997312947
        )

    def test_parse_dlc_h5_output_no_metadata(
        self, mock_dlc_h5_file, parse_dlc_h5_output
    ):
        """Test parsing DLC H5 file without metadata."""
        h5_path, original_df, _, _ = mock_dlc_h5_file

        df = parse_dlc_h5_output(h5_path, return_metadata=False)

        # return_metadata=False yields the bare DataFrame, values intact
        assert df.shape == (100, 12)
        assert df.shape == original_df.shape
        assert df.columns.names == ["scorer", "bodypart", "coords"]
        scorer = "DLC_resnet50_test_projectJun1shuffle1_100000"
        assert df[(scorer, "nose", "x")].iloc[0] == pytest.approx(
            195.93366235937145
        )

    def test_parse_dlc_csv_output(self, mock_dlc_csv_file, parse_dlc_h5_output):
        """Test parsing DLC CSV file."""
        csv_path, original_df, expected_scorer, expected_bodyparts = (
            mock_dlc_csv_file
        )

        df, scorer, bodyparts = parse_dlc_h5_output(
            csv_path, return_metadata=True
        )

        # CSV path parses to the same content as the H5 path
        assert scorer == expected_scorer
        assert scorer == "DLC_resnet50_test_projectJun1shuffle1_100000"
        assert bodyparts == expected_bodyparts
        assert bodyparts == ["nose", "leftear", "rightear", "tailbase"]
        assert df.shape == (100, 12)
        assert df.shape == original_df.shape
        assert df.columns.names == ["scorer", "bodypart", "coords"]
        assert df[(scorer, "nose", "x")].iloc[0] == pytest.approx(
            195.93366235937145
        )

    def test_parse_dlc_output_bodypart_filter(
        self, mock_dlc_h5_file, parse_dlc_h5_output
    ):
        """Test filtering specific bodyparts during parsing."""
        h5_path, _, expected_scorer, _ = mock_dlc_h5_file

        filter_bodyparts = ["nose", "leftear"]
        df, scorer, bodyparts = parse_dlc_h5_output(
            h5_path, bodyparts=filter_bodyparts, return_metadata=True
        )

        assert scorer == expected_scorer
        assert bodyparts == filter_bodyparts

        # Only the 2 requested bodyparts survive: 2 parts x 3 coords = 6 cols
        assert df.shape == (100, 6)
        df_bodyparts = df.columns.get_level_values("bodypart").unique().tolist()
        assert df_bodyparts == ["nose", "leftear"]
        assert (scorer, "rightear", "x") not in df.columns
        assert (scorer, "nose", "x") in df.columns

    def test_parse_dlc_output_file_not_found(self, parse_dlc_h5_output):
        """Test error when DLC output file doesn't exist."""
        with pytest.raises(FileNotFoundError, match="not found"):
            parse_dlc_h5_output("/nonexistent/file.h5")

    def test_get_dlc_bodyparts(self, mock_dlc_h5_file, get_dlc_bodyparts):
        """Test extracting bodypart names from DLC DataFrame."""
        h5_path, df, _, expected_bodyparts = mock_dlc_h5_file

        bodyparts = get_dlc_bodyparts(h5_path)

        assert bodyparts == expected_bodyparts
        assert bodyparts == ["nose", "leftear", "rightear", "tailbase"]

    def test_get_dlc_scorer(self, mock_dlc_h5_file, get_dlc_scorer):
        """Test extracting scorer name from DLC DataFrame."""
        h5_path, df, expected_scorer, _ = mock_dlc_h5_file

        scorer = get_dlc_scorer(h5_path)

        assert scorer == expected_scorer

    def test_validate_dlc_output_structure_valid(
        self, mock_dlc_dataframe, validate_dlc_output_structure
    ):
        """Test validation of valid DLC DataFrame structure."""
        df, _, _ = mock_dlc_dataframe

        # Should not raise exception
        validate_dlc_output_structure(df)

    def test_validate_dlc_output_structure_no_multiindex(
        self, validate_dlc_output_structure
    ):
        """Test validation fails for DataFrame without MultiIndex."""
        # Create DataFrame with regular columns
        df = pd.DataFrame(
            {"x1": [1, 2, 3], "y1": [4, 5, 6], "likelihood1": [0.9, 0.8, 0.7]}
        )

        with pytest.raises(ValueError, match="MultiIndex columns"):
            validate_dlc_output_structure(df)

    def test_validate_dlc_output_structure_wrong_levels(
        self, validate_dlc_output_structure
    ):
        """Test validation fails for MultiIndex with wrong level names."""
        # Create MultiIndex with wrong names
        columns = pd.MultiIndex.from_product(
            [["scorer"], ["nose"], ["x", "y", "prob"]],
            names=["scorer", "bodypart", "wrong_name"],  # Should be "coords"
        )
        df = pd.DataFrame(np.random.rand(5, 3), columns=columns)

        with pytest.raises(ValueError, match="column levels"):
            validate_dlc_output_structure(df)

    def test_convert_dlc_to_position_df(
        self, mock_dlc_dataframe, convert_dlc_to_position_df
    ):
        """Test converting DLC format to position DataFrame."""
        df, _, bodyparts = mock_dlc_dataframe

        pos_df = convert_dlc_to_position_df(df)

        assert pos_df.shape == (100, 12)

        # Flat columns are ordered bodypart-major, coord-minor
        expected_cols = []
        for bp in bodyparts:
            expected_cols.extend([f"{bp}_x", f"{bp}_y", f"{bp}_likelihood"])
        assert list(pos_df.columns) == expected_cols
        assert list(pos_df.columns) == [
            "nose_x",
            "nose_y",
            "nose_likelihood",
            "leftear_x",
            "leftear_y",
            "leftear_likelihood",
            "rightear_x",
            "rightear_y",
            "rightear_likelihood",
            "tailbase_x",
            "tailbase_y",
            "tailbase_likelihood",
        ]

        # Values carry over from the MultiIndex frame unchanged
        assert pos_df["nose_x"].iloc[0] == pytest.approx(195.93366235937145)
        assert pos_df["tailbase_likelihood"].iloc[99] == pytest.approx(
            0.8153526997312947
        )

    def test_convert_dlc_to_position_df_likelihood_threshold(
        self, mock_dlc_dataframe, convert_dlc_to_position_df
    ):
        """Test converting DLC format with likelihood threshold."""
        df, _, _ = mock_dlc_dataframe

        # Set some likelihood values below threshold
        likelihood_threshold = 0.5
        pos_df = convert_dlc_to_position_df(
            df, likelihood_thresh=likelihood_threshold
        )

        # x/y are NaN exactly where likelihood < threshold, preserved elsewhere.
        # The fixture starts with no NaNs, so isna() must equal the low mask.
        for col in pos_df.columns:
            if col.endswith("_likelihood"):
                bp_name = col.replace("_likelihood", "")
                low_mask = pos_df[col] < likelihood_threshold
                assert pos_df[f"{bp_name}_x"].isna().equals(low_mask)
                assert pos_df[f"{bp_name}_y"].isna().equals(low_mask)

        # Concrete count for one bodypart pins the branch (seed=42 fixture)
        nose_low = pos_df["nose_likelihood"] < likelihood_threshold
        assert int(nose_low.sum()) == 58
        assert int(pos_df["nose_x"].isna().sum()) == 58


class TestDLCFileHandling:
    """Test DLC file format handling and edge cases."""

    def test_parse_dlc_output_corrupted_h5(self, tmp_path, parse_dlc_h5_output):
        """Test handling of corrupted H5 file."""
        # Create a file that looks like H5 but is corrupted
        h5_path = tmp_path / "corrupted.h5"
        h5_path.write_text("This is not a valid HDF5 file")

        with pytest.raises(Exception):  # Could be various exceptions
            parse_dlc_h5_output(h5_path)

    def test_parse_dlc_output_empty_file(self, tmp_path, parse_dlc_h5_output):
        """Test handling of empty DLC file."""
        h5_path = tmp_path / "empty.h5"

        # Create empty DataFrame with correct structure
        columns = pd.MultiIndex.from_product(
            [["scorer"], ["nose"], ["x", "y", "likelihood"]],
            names=["scorer", "bodypart", "coords"],
        )
        empty_df = pd.DataFrame(columns=columns)
        empty_df.to_hdf(h5_path, key="df_with_missing", mode="w")

        df = parse_dlc_h5_output(h5_path, return_metadata=False)

        # Structure survives an empty frame: no rows, MultiIndex intact
        assert len(df) == 0
        assert df.columns.names == ["scorer", "bodypart", "coords"]
        assert df.columns.get_level_values("bodypart").unique().tolist() == [
            "nose"
        ]
        assert df.columns.get_level_values("coords").unique().tolist() == [
            "x",
            "y",
            "likelihood",
        ]

    def test_parse_dlc_output_missing_bodyparts(
        self, mock_dlc_h5_file, parse_dlc_h5_output
    ):
        """Test parsing when requested bodyparts don't exist."""
        h5_path, _, _, _ = mock_dlc_h5_file

        # Request bodyparts that don't exist
        nonexistent_bodyparts = ["tail", "head"]

        with pytest.raises(ValueError, match="not found"):
            parse_dlc_h5_output(
                h5_path, bodyparts=nonexistent_bodyparts, return_metadata=True
            )


class TestGetDLCModelEval:
    """Tests for get_dlc_model_eval error handling."""

    def test_missing_eval_folder_raises(self, tmp_path, skip_if_no_dlc):
        """RuntimeError when evaluation folder does not exist."""
        from unittest.mock import patch

        from spyglass.position.utils.dlc_io import get_dlc_model_eval

        project_path = tmp_path / "project"
        project_path.mkdir()
        yml_path = project_path / "config.yaml"
        yml_path.touch()

        dlc_config = {"TrainingFraction": [0.95]}

        with (
            patch(
                "spyglass.position.utils.dlc_io.evaluate_network",
                return_value=None,
            ),
            patch(
                "spyglass.position.utils.dlc_io.get_evaluation_folder",
                return_value="dlc-models/eval-nonexistent",
            ),
            pytest.raises(RuntimeError, match="Evaluation folder not found"),
        ):
            get_dlc_model_eval(str(yml_path), "", 1, 0, dlc_config)

    def test_parse_failure_raises(self, tmp_path, skip_if_no_dlc):
        """RuntimeError when eval CSV cannot be parsed."""
        from unittest.mock import patch

        from spyglass.position.utils.dlc_io import get_dlc_model_eval

        project_path = tmp_path / "project"
        project_path.mkdir()
        yml_path = project_path / "config.yaml"
        yml_path.touch()
        eval_dir = project_path / "eval"
        eval_dir.mkdir()
        # Put a non-CSV file there so get_most_recent_file fails or CSV parse fails
        (eval_dir / "results.txt").write_text("not a csv")

        dlc_config = {"TrainingFraction": [0.95]}

        with (
            patch(
                "spyglass.position.utils.dlc_io.evaluate_network",
                return_value=None,
            ),
            patch(
                "spyglass.position.utils.dlc_io.get_evaluation_folder",
                return_value="eval",
            ),
            patch(
                "spyglass.position.utils.dlc_io.get_most_recent_file",
                side_effect=FileNotFoundError("no csv"),
            ),
            pytest.raises(RuntimeError, match="Failed to parse evaluation"),
        ):
            get_dlc_model_eval(str(yml_path), "", 1, 0, dlc_config)


class TestDLCProjectReader:
    """Tests for DLCProjectReader construction and property access."""

    @pytest.fixture
    def dlc_output_dir(self, tmp_path):
        """Create a minimal synthetic DLC output directory."""
        import pickle

        import pandas as pd
        import yaml

        out_dir = tmp_path / "dlc_output"
        out_dir.mkdir()

        scorer = "DLC_resnet50_testJun1shuffle1_50000"
        bodyparts = ["nose", "tail"]
        coords = ["x", "y", "likelihood"]
        columns = pd.MultiIndex.from_product(
            [[scorer], bodyparts, coords],
            names=["scorer", "bodypart", "coords"],
        )
        df = pd.DataFrame(
            [[float(i)] * len(columns) for i in range(5)], columns=columns
        )
        h5_path = out_dir / "videoDLC_resnet50_testJun1shuffle1_50000.h5"
        df.to_hdf(h5_path, key="df_with_missing", mode="w")

        meta = {
            "data": {
                "Scorer": scorer,
                "fps": 30,
                "nframes": 5,
                "training set fraction": 0.95,
                "iteration (active-learning)": 0,
            }
        }
        pkl_path = (
            out_dir / "videoDLC_resnet50_testJun1shuffle1_50000meta.pickle"
        )
        with open(pkl_path, "wb") as f:
            pickle.dump(meta, f)

        cfg = {
            "Task": "test",
            "date": "Jun1",
            "TrainingFraction": [0.95],
            "snapshotindex": -1,
            "engine": "tensorflow",
        }
        yml_path = out_dir / "dj_dlc_config.yaml"
        with open(yml_path, "w") as f:
            yaml.dump(cfg, f)

        return out_dir

    def test_init_finds_files(self, dlc_output_dir, skip_if_no_dlc):
        """DLCProjectReader finds pkl, h5, and yaml files."""
        from spyglass.position.utils.dlc_io import DLCProjectReader

        reader = DLCProjectReader(dlc_output_dir)
        assert reader.pkl_path.exists()
        assert reader.h5_path.exists()
        assert reader.yml_path.exists()

    def test_missing_dir_raises(self, tmp_path, skip_if_no_dlc):
        """FileNotFoundError when dlc_dir does not exist."""
        from spyglass.position.utils.dlc_io import DLCProjectReader

        with pytest.raises(FileNotFoundError):
            DLCProjectReader(tmp_path / "nonexistent")

    def test_model_dict_populated(self, dlc_output_dir, skip_if_no_dlc):
        """model dict contains expected keys after init."""
        from spyglass.position.utils.dlc_io import DLCProjectReader

        reader = DLCProjectReader(dlc_output_dir)
        # Values parsed from the synthetic pkl/yaml in dlc_output_dir
        assert reader.model["Scorer"] == "DLC_resnet50_testJun1shuffle1_50000"
        assert reader.model["Task"] == "test"
        assert reader.model["date"] == "Jun1"
        assert reader.model["shuffle"] == 1
        assert reader.model["iteration"] == 0
        assert reader.model["trainingsetindex"] == 0
        assert reader.model["training_iteration"] == 50000
        assert reader.fps == 30
        assert reader.nframes == 5

    def test_body_parts_property(self, dlc_output_dir, skip_if_no_dlc):
        """body_parts property returns expected bodypart names."""
        from spyglass.position.utils.dlc_io import DLCProjectReader

        reader = DLCProjectReader(dlc_output_dir)
        bps = reader.body_parts
        assert sorted(bps) == ["nose", "tail"]

    def test_body_parts_is_a_list(self, dlc_output_dir, skip_if_no_dlc):
        """The annotation promises list[str]; an Index broke downstream use."""
        from spyglass.position.utils.dlc_io import DLCProjectReader

        assert isinstance(DLCProjectReader(dlc_output_dir).body_parts, list)

    def test_data_property_round_trips(self, dlc_output_dir, skip_if_no_dlc):
        """`.data` feeds body_parts into reformat_dlc_data; it must not raise."""
        from spyglass.position.utils.dlc_io import DLCProjectReader

        data = DLCProjectReader(dlc_output_dir).data

        assert sorted(data) == ["nose", "tail"]
        assert sorted(data["nose"]) == ["likelihood", "x", "y"]


class TestDoPoseEstimation:
    """Tests for do_pose_estimation parameter routing."""

    def test_pytorch_engine_omits_tf_params(self, tmp_path, skip_if_no_dlc):
        """PyTorch engine must NOT receive TF-only params like TFGPUinference."""
        import sys
        from unittest.mock import MagicMock, patch

        import yaml

        config = {"engine": "pytorch"}
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        dlc_model = {
            "config_template": {"project_path": str(tmp_path)},
            "shuffle": 1,
            "trainingsetindex": 0,
            "model_prefix": None,
        }

        mock_torch_analyze = MagicMock()
        mock_tf_analyze = MagicMock()

        fake_torch = MagicMock()
        fake_torch.analyze_videos = mock_torch_analyze
        fake_tf = MagicMock()
        fake_tf.analyze_videos = mock_tf_analyze

        with (
            patch(
                "spyglass.position.utils.dlc_io.save_yaml",
                return_value=str(config_path),
            ),
            patch.dict(
                sys.modules,
                {
                    "deeplabcut.pose_estimation_pytorch": fake_torch,
                    "deeplabcut.pose_estimation_tensorflow": fake_tf,
                },
            ),
        ):
            from spyglass.position.utils.dlc_io import do_pose_estimation

            do_pose_estimation(
                video_filepaths=[str(tmp_path / "video.mp4")],
                dlc_model=dlc_model,
                project_path=str(tmp_path),
                output_dir=str(tmp_path),
            )

        mock_torch_analyze.assert_called_once()
        call_kwargs = mock_torch_analyze.call_args[1]
        assert "TFGPUinference" not in call_kwargs
        assert "gputouse" not in call_kwargs

    def test_runs_with_tf_backend_absent(self, tmp_path):
        """A torch-only DLC 3.x install must still run a pytorch project.

        The TensorFlow backend is poisoned, so importing it raises. Inference
        must reach the PyTorch backend regardless.
        """
        import sys
        from unittest.mock import MagicMock, patch

        import yaml

        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump({"engine": "pytorch"}, f)

        fake_torch = MagicMock()
        fake_torch.analyze_videos = MagicMock()

        with (
            patch(
                "spyglass.position.utils.dlc_io.save_yaml",
                return_value=str(config_path),
            ),
            patch.dict(
                sys.modules,
                {
                    "deeplabcut.pose_estimation_pytorch": fake_torch,
                    "deeplabcut.pose_estimation_tensorflow": None,
                },
            ),
        ):
            from spyglass.position.utils.dlc_io import do_pose_estimation

            do_pose_estimation(
                video_filepaths=[str(tmp_path / "video.mp4")],
                dlc_model={
                    "config_template": {"project_path": str(tmp_path)},
                    "shuffle": 1,
                    "trainingsetindex": 0,
                    "model_prefix": None,
                },
                project_path=str(tmp_path),
                output_dir=str(tmp_path),
            )

        fake_torch.analyze_videos.assert_called_once()


class TestReformatDlcData:
    """``bodyparts`` may arrive as a pandas Index, not just a list.

    ``DLCProjectReader.body_parts`` returned ``columns.levels[0]``, and
    ``bodyparts or <default>`` evaluates that Index for truth, raising
    "ambiguous truth value" -- which broke ``.data`` and
    ``.reformat_rawdata()`` for ordinary DLC output.
    """

    @staticmethod
    def _df():
        columns = pd.MultiIndex.from_product(
            [["scorer"], ["nose", "tail"], ["x", "y", "likelihood"]]
        )
        return pd.DataFrame(
            np.arange(12, dtype=float).reshape(2, 6), columns=columns
        )

    def test_accepts_a_pandas_index(self):
        from spyglass.position.utils.dlc_io import reformat_dlc_data

        df = self._df()
        bodyparts = df.columns.levels[1]  # an Index, not a list
        assert isinstance(bodyparts, pd.Index)

        result = reformat_dlc_data(df, bodyparts=bodyparts)

        assert sorted(result) == ["nose", "tail"]
        np.testing.assert_array_equal(
            result["nose"]["x"], df[("scorer", "nose", "x")].values
        )

    def test_none_uses_every_bodypart(self):
        from spyglass.position.utils.dlc_io import reformat_dlc_data

        assert sorted(reformat_dlc_data(self._df(), bodyparts=None)) == [
            "nose",
            "tail",
        ]

    def test_empty_list_selects_nothing(self):
        """An explicit empty selection is not the same as None."""
        from spyglass.position.utils.dlc_io import reformat_dlc_data

        assert reformat_dlc_data(self._df(), bodyparts=[]) == {}


class TestImportAnalyzeVideos:
    """``import_analyze_videos`` must load only the engine's own backend.

    DLC 2.x ships no PyTorch backend and a torch-only DLC 3.x install ships no
    TensorFlow one, so each case poisons the backend that would be absent --
    importing it raises -- and asserts the other one is still reached.
    """

    @pytest.mark.parametrize(
        "engine, wanted, poisoned",
        [
            ("pytorch", "pytorch", "tensorflow"),
            ("tensorflow", "tensorflow", "pytorch"),
            # Every DLC 2.x project predates the key; absent means TF.
            (None, "tensorflow", "pytorch"),
        ],
    )
    def test_imports_only_selected_backend(self, engine, wanted, poisoned):
        import sys
        from unittest.mock import MagicMock, patch

        from spyglass.position.utils.dlc_io import import_analyze_videos

        fake = MagicMock()
        fake.analyze_videos = "sentinel"

        with patch.dict(
            sys.modules,
            {
                f"deeplabcut.pose_estimation_{wanted}": fake,
                f"deeplabcut.pose_estimation_{poisoned}": None,
            },
        ):
            assert import_analyze_videos(engine) == "sentinel"

    def test_missing_backend_names_engine_and_module(self):
        """The error must say which engine wanted which missing module."""
        import sys
        from unittest.mock import patch

        from spyglass.position.utils.dlc_io import import_analyze_videos

        with patch.dict(
            sys.modules, {"deeplabcut.pose_estimation_pytorch": None}
        ):
            with pytest.raises(ImportError) as err:
                import_analyze_videos("pytorch")

        assert "'pytorch'" in str(err.value)
        assert "deeplabcut.pose_estimation_pytorch" in str(err.value)


class TestToLegacyEvalFields:
    """A DLC 2.x evaluation row must survive untouched.

    V1 handed ``DLCModelEvaluation`` the CSV row verbatim, so the 2.x header
    spellings *are* the field names it indexes. Renaming unconditionally
    replaced measured values with whatever the 3.x lookups missed.
    """

    # A real DLC 2.x evaluation row, as the CSV spells it.
    LEGACY_ROW = {
        "Training iterations:": "50000",
        " Train error(px)": "2.53",
        " Test error(px)": "3.17",
        "p-cutoff used": "0.6",
        "Train error with p-cutoff": "2.41",
        "Test error with p-cutoff": "3.02",
    }

    def test_legacy_row_passes_through_unchanged(self):
        from spyglass.position.utils.dlc_io import to_legacy_eval_fields

        assert to_legacy_eval_fields(dict(self.LEGACY_ROW)) == self.LEGACY_ROW

    def test_legacy_row_survives_a_real_csv_round_trip(self, tmp_path):
        """Parsed the way `get_dlc_model_eval` parses it.

        Guards the leading space in ``" Train error(px)"``, which a CSV
        reader could plausibly strip.
        """
        import csv

        from spyglass.position.utils.dlc_io import to_legacy_eval_fields

        csv_path = tmp_path / "eval.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.LEGACY_ROW))
            writer.writeheader()
            writer.writerow(self.LEGACY_ROW)

        with open(csv_path, newline="") as f:
            parsed = list(csv.DictReader(f, delimiter=","))[0]

        result = to_legacy_eval_fields(parsed)
        assert result["Training iterations:"] == "50000"
        assert result["p-cutoff used"] == "0.6"
        assert result[" Train error(px)"] == "2.53"
        assert result[" Test error(px)"] == "3.17"

    def test_modern_row_maps_to_legacy_fields(self):
        from spyglass.position.utils.dlc_io import to_legacy_eval_fields

        assert to_legacy_eval_fields(
            {
                "Training epochs": "200",
                "train rmse": "1.8",
                "test rmse": "2.4",
                "pcutoff": "0.4",
                "train rmse_pcutoff": "1.7",
                "test rmse_pcutoff": "2.2",
            }
        ) == {
            "Training iterations:": "200",
            " Train error(px)": "1.8",
            " Test error(px)": "2.4",
            "p-cutoff used": "0.4",
            "Train error with p-cutoff": "1.7",
            "Test error with p-cutoff": "2.2",
        }

    def test_absent_modern_column_is_none_not_a_stand_in(self):
        """A column the file lacks must not acquire a plausible number.

        `DLCModelEvaluation` persists this dict, so a default would be stored
        as though it had been measured.
        """
        from spyglass.position.utils.dlc_io import to_legacy_eval_fields

        result = to_legacy_eval_fields({"train rmse": "1.8"})

        assert result[" Train error(px)"] == "1.8"
        assert result["Training iterations:"] is None
        assert result["p-cutoff used"] is None


class TestMultiAnimalOptIn:
    """`allow_multi_animal` relaxes the guard on *several* individuals.

    SuperAnimal / Model Zoo models are multi-animal by construction: DLC's
    `create_df_from_prediction(multi_animal=True)` inserts an `individuals`
    level, so zoo output is always 4-level. A level naming one individual
    carries nothing, and is dropped with no flag -- gating it made every zoo
    model raise on its own ordinary output. The flag covers only genuinely
    multi-animal data, which names no single animal to choose: it lets a user
    proceed and meet whatever downstream failure their data actually causes,
    rather than being blocked at parse.
    """

    @staticmethod
    def _ma_frame(individuals=("ind1",), n=4):
        """A DLC multi-animal frame: (scorer, individuals, bodyparts, coords)."""
        scorer = "DLC_Resnet50_zooAug1shuffle1_snapshot_best-195"
        cols = pd.MultiIndex.from_product(
            [
                [scorer],
                list(individuals),
                ["nose", "tail"],
                ["x", "y", "likelihood"],
            ],
            names=["scorer", "individuals", "bodyparts", "coords"],
        )
        data = np.arange(n * len(cols), dtype=float).reshape(n, len(cols))
        return pd.DataFrame(data, columns=cols), scorer

    @pytest.fixture
    def ma_h5(self, tmp_path):
        df, scorer = self._ma_frame()
        path = tmp_path / "zoo_ma.h5"
        df.to_hdf(path, key="df_with_missing", mode="w")
        return path, scorer

    @pytest.fixture
    def ma_h5_two(self, tmp_path):
        df, scorer = self._ma_frame(individuals=("ind1", "ind2"))
        path = tmp_path / "zoo_ma2.h5"
        df.to_hdf(path, key="df_with_missing", mode="w")
        return path, scorer

    def test_default_rejects_several_individuals(
        self, ma_h5_two, parse_dlc_h5_output
    ):
        """Guard stays on for data naming more than one animal."""
        path, _ = ma_h5_two
        with pytest.raises(ValueError, match="4 levels") as exc:
            parse_dlc_h5_output(path)

        assert "2 individuals" in str(exc.value)

    def test_default_accepts_a_single_individual(
        self, ma_h5, parse_dlc_h5_output, caplog
    ):
        """Zoo output for one animal parses with no flag.

        This is review item 7's second half. The squeeze sat *behind* the
        `allow_multi_animal` guard, so a length-1 `individuals` level -- what
        every Model Zoo run with `max_individuals=1` produces -- raised
        "4 levels" instead of collapsing, and only an opt-in the user should
        never have needed got past it.
        """
        path, scorer = ma_h5
        with caplog.at_level("WARNING", logger="spyglass"):
            df, got_scorer, bodyparts = parse_dlc_h5_output(path)

        assert df.columns.nlevels == 3
        assert got_scorer == scorer
        assert bodyparts == ["nose", "tail"]
        assert (scorer, "nose", "x") in df.columns
        assert "single individual" in caplog.text

    def test_the_flag_changes_nothing_for_one_individual(
        self, ma_h5, parse_dlc_h5_output
    ):
        """Passing the flag gives the same frame as omitting it."""
        path, _ = ma_h5
        with_flag = parse_dlc_h5_output(
            path, allow_multi_animal=True, return_metadata=False
        )
        without = parse_dlc_h5_output(path, return_metadata=False)

        pd.testing.assert_frame_equal(with_flag, without)

    def test_flag_keeps_several_individuals_intact(
        self, ma_h5_two, parse_dlc_h5_output, caplog
    ):
        """>1 individual is passed through, not silently narrowed.

        Picking one animal here invents an answer. The user opted
        into unsupported territory; let the downstream step be the one to fail.
        """
        path, _ = ma_h5_two
        with caplog.at_level("WARNING", logger="spyglass"):
            df = parse_dlc_h5_output(
                path, allow_multi_animal=True, return_metadata=False
            )

        assert df.columns.nlevels == 4
        assert "2" in caplog.text  # count surfaced to the user

    @staticmethod
    def _validator_frame(individuals):
        """A frame with the singular ``bodypart`` level the validator expects.

        (DLC itself emits plural ``bodyparts``; the mismatch is pre-existing
        and only reachable through ``convert_dlc_to_position_df``, which has
        no production caller.)
        """
        scorer = "DLC_Resnet50_zooAug1shuffle1_snapshot_best-195"
        cols = pd.MultiIndex.from_product(
            [[scorer], individuals, ["nose", "tail"], ["x", "y", "likelihood"]],
            names=["scorer", "individuals", "bodypart", "coords"],
        )
        return pd.DataFrame(np.zeros((3, len(cols))), columns=cols)

    def test_validate_structure_flag(self, validate_dlc_output_structure):
        """The standalone validator takes the same opt-in, on the same data."""
        several = self._validator_frame(["ind1", "ind2"])

        with pytest.raises(ValueError, match="4 levels"):
            validate_dlc_output_structure(several)
        validate_dlc_output_structure(several, allow_multi_animal=True)

    def test_validate_structure_passes_one_individual(
        self, validate_dlc_output_structure
    ):
        """And needs no opt-in for a single individual."""
        validate_dlc_output_structure(self._validator_frame(["ind1"]))

    def test_squeeze_individuals_direct(self, dlc_io_module):
        """The helper itself, on DLC-realistic plural level names."""
        squeeze = dlc_io_module.squeeze_individuals
        one, _ = self._ma_frame()
        two, _ = self._ma_frame(individuals=("ind1", "ind2"))

        # No flag: one individual collapses, two raise.
        assert squeeze(one).columns.nlevels == 3
        with pytest.raises(ValueError, match="4 levels"):
            squeeze(two)

        assert squeeze(two, allow_multi_animal=True).columns.nlevels == 4
        three_level = squeeze(one)
        assert squeeze(three_level) is three_level  # already fine, untouched


class TestTrainingFractionNotSubstituted:
    """The requested training fraction is evaluated, or nothing is.

    DLC 3's PyTorch `evaluate_network` rejects a numpy integer as "Invalid
    trainingsetindex", and `fetch1` returns np.int64. The old retry loop
    caught that, evaluated a different fraction, and stored the result under
    the requested key.
    """

    @staticmethod
    def _fake_dlc(calls):
        """An evaluate_network that only accepts a real Python int."""

        def _evaluate_network(yml_path, Shuffles, trainingsetindex, **kw):
            calls.append(trainingsetindex)
            if not isinstance(trainingsetindex, int) or isinstance(
                trainingsetindex, bool
            ):
                raise ValueError(f"Invalid trainingsetindex {trainingsetindex}")

        return _evaluate_network

    def test_numpy_index_is_converted_not_retried(self, tmp_path):
        import numpy as np
        from unittest.mock import patch

        from spyglass.position.utils import dlc_io

        calls = []
        cfg = {"TrainingFraction": [0.8, 0.95]}
        (tmp_path / "evaluation-results").mkdir()

        with (
            patch.object(dlc_io, "evaluate_network", self._fake_dlc(calls)),
            patch.object(
                dlc_io,
                "get_evaluation_folder",
                return_value="evaluation-results",
            ),
            patch.object(dlc_io, "get_most_recent_file") as most_recent,
        ):
            most_recent.side_effect = FileNotFoundError("no csv")
            with pytest.raises(RuntimeError):
                dlc_io.get_dlc_model_eval(
                    yml_path=str(tmp_path / "config.yaml"),
                    model_prefix="",
                    shuffle=1,
                    trainingsetindex=np.int64(1),
                    dlc_config=cfg,
                )

        # The requested index, once, converted to int. No fallback sweep.
        assert calls == [1]
        assert all(type(c) is int for c in calls)

    def test_out_of_range_index_raises(self, tmp_path):
        from unittest.mock import patch

        from spyglass.position.utils import dlc_io

        calls = []
        with patch.object(dlc_io, "evaluate_network", self._fake_dlc(calls)):
            with pytest.raises(IndexError):
                dlc_io.get_dlc_model_eval(
                    yml_path=str(tmp_path / "config.yaml"),
                    model_prefix="",
                    shuffle=1,
                    trainingsetindex=5,
                    dlc_config={"TrainingFraction": [0.8, 0.95]},
                )

        assert calls == []  # fails before DLC is called
