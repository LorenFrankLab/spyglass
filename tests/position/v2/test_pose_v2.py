"""Tests for PoseV2 processing pipeline."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest


class TestApplyLikelihoodThreshold:
    """Test likelihood thresholding."""

    def test_threshold_basic(self, pose_v2_instance):
        """Test basic likelihood thresholding."""

        # Create pose data with likelihood column
        time = np.arange(5, dtype=float)
        data = {
            ("scorer", "nose", "x"): [0.0, 1.0, 2.0, 3.0, 4.0],
            ("scorer", "nose", "y"): [0.0, 1.0, 2.0, 3.0, 4.0],
            ("scorer", "nose", "likelihood"): [0.99, 0.98, 0.5, 0.99, 0.99],
        }
        pose_df = pd.DataFrame(data, index=time)
        pose_df.columns = pd.MultiIndex.from_tuples(pose_df.columns)

        # Apply threshold
        result = pose_v2_instance._apply_likelihood_threshold(pose_df, 0.95)

        # Frame 2 should be NaN (likelihood 0.5 < 0.95)
        assert np.isnan(result.loc[2.0, ("scorer", "nose", "x")])
        assert np.isnan(result.loc[2.0, ("scorer", "nose", "y")])

        # Other frames should be unchanged
        assert result.loc[0.0, ("scorer", "nose", "x")] == 0.0
        assert result.loc[4.0, ("scorer", "nose", "x")] == 4.0

    def test_threshold_multiple_bodyparts(self, pose_v2_instance):
        """Test thresholding with multiple bodyparts."""

        time = np.arange(3, dtype=float)
        data = {
            ("scorer", "nose", "x"): [0.0, 1.0, 2.0],
            ("scorer", "nose", "y"): [0.0, 1.0, 2.0],
            ("scorer", "nose", "likelihood"): [0.99, 0.5, 0.99],
            ("scorer", "tail", "x"): [0.0, 1.0, 2.0],
            ("scorer", "tail", "y"): [0.0, 1.0, 2.0],
            ("scorer", "tail", "likelihood"): [0.99, 0.99, 0.3],
        }
        pose_df = pd.DataFrame(data, index=time)
        pose_df.columns = pd.MultiIndex.from_tuples(pose_df.columns)

        result = pose_v2_instance._apply_likelihood_threshold(pose_df, 0.95)

        # nose frame 1 should be NaN
        assert np.isnan(result.loc[1.0, ("scorer", "nose", "x")])
        # tail frame 2 should be NaN
        assert np.isnan(result.loc[2.0, ("scorer", "tail", "x")])
        # nose frame 0 should be valid
        assert result.loc[0.0, ("scorer", "nose", "x")] == 0.0

    def test_threshold_no_likelihood_column_raises(self, pose_v2_instance):
        """Test that missing likelihood column raises KeyError."""

        time = np.arange(3, dtype=float)
        data = {
            ("scorer", "nose", "x"): [0.0, 1.0, 2.0],
            ("scorer", "nose", "y"): [0.0, 1.0, 2.0],
        }
        pose_df = pd.DataFrame(data, index=time)
        pose_df.columns = pd.MultiIndex.from_tuples(pose_df.columns)

        with pytest.raises(KeyError):
            pose_v2_instance._apply_likelihood_threshold(pose_df, 0.95)


class TestFlattenMultiIndex:
    """Test MultiIndex column flattening."""

    def test_flatten_three_level(self, pose_v2_instance):
        """Test flattening 3-level MultiIndex."""

        data = {
            ("scorer", "nose", "x"): [0.0, 1.0],
            ("scorer", "nose", "y"): [0.0, 1.0],
            ("scorer", "tail", "x"): [2.0, 3.0],
        }
        df = pd.DataFrame(data)
        df.columns = pd.MultiIndex.from_tuples(df.columns)

        result = pose_v2_instance._flatten_multiindex(df)

        # scorer level dropped -> exactly the (bodypart, coord) columns
        assert result.columns.nlevels == 2
        assert list(result.columns) == [
            ("nose", "x"),
            ("nose", "y"),
            ("tail", "x"),
        ]
        # values carried through unchanged
        assert result[("nose", "x")].tolist() == [0.0, 1.0]
        assert result[("tail", "x")].tolist() == [2.0, 3.0]

    def test_flatten_already_two_level(self, pose_v2_instance):
        """Test flattening already-flat MultiIndex."""

        data = {
            ("nose", "x"): [0.0, 1.0],
            ("nose", "y"): [0.0, 1.0],
        }
        df = pd.DataFrame(data)
        df.columns = pd.MultiIndex.from_tuples(df.columns)

        result = pose_v2_instance._flatten_multiindex(df)

        # already 2-level -> returned unchanged, columns and values intact
        assert result.columns.nlevels == 2
        assert list(result.columns) == [("nose", "x"), ("nose", "y")]
        assert result[("nose", "x")].tolist() == [0.0, 1.0]
        assert result[("nose", "y")].tolist() == [0.0, 1.0]


class TestCalculateOrientation:
    """Test orientation calculation dispatch."""

    def test_two_pt_orientation(self, mini_insert):
        """Test two_pt orientation method."""
        from spyglass.position.v2.estim import PoseV2

        # Create pose data with two bodyparts
        # greenLED at origin, redLED at (1, 0) - pointing right
        time = np.arange(5, dtype=float)
        data = {
            ("scorer", "greenLED", "x"): [1.0, 1.0, 1.0, 1.0, 1.0],
            ("scorer", "greenLED", "y"): [0.0, 0.0, 0.0, 0.0, 0.0],
            ("scorer", "redLED", "x"): [0.0, 0.0, 0.0, 0.0, 0.0],
            ("scorer", "redLED", "y"): [0.0, 0.0, 0.0, 0.0, 0.0],
        }
        pose_df = pd.DataFrame(data, index=time)
        pose_df.columns = pd.MultiIndex.from_tuples(pose_df.columns)

        orient_params = {
            "method": "two_pt",
            "bodypart1": "greenLED",
            "bodypart2": "redLED",
            "smooth": False,
        }

        pv2 = PoseV2()
        orientation = pv2._calculate_orientation(
            pose_df, orient_params, time, sampling_rate=30.0
        )

        # Orientation from redLED to greenLED should be 0 (pointing right)
        # arctan2(0-0, 1-0) = arctan2(0, 1) = 0
        assert orientation.shape == (5,)
        assert np.allclose(orientation, 0.0, atol=0.01)

    def test_bisector_orientation(self, mini_insert):
        """Test bisector orientation method."""
        from spyglass.position.v2.estim import PoseV2

        # Setup: L and R horizontally aligned, green above
        # L at (-1, 0), R at (1, 0), green at (0, 1)
        # Vector from R to L: (-2, 0)
        # Perpendicular: (0, -2) -> normalized: (0, -1)
        # arctan2(-1, 0) = -π/2 (pointing down)
        # But led3 is above (y > y_L), so special case: π/2 (pointing up)
        time = np.arange(3, dtype=float)
        data = {
            ("scorer", "redLED_L", "x"): [-1.0, -1.0, -1.0],
            ("scorer", "redLED_L", "y"): [0.0, 0.0, 0.0],
            ("scorer", "redLED_R", "x"): [1.0, 1.0, 1.0],
            ("scorer", "redLED_R", "y"): [0.0, 0.0, 0.0],
            ("scorer", "greenLED", "x"): [0.0, 0.0, 0.0],
            ("scorer", "greenLED", "y"): [1.0, 1.0, 1.0],
        }
        pose_df = pd.DataFrame(data, index=time)
        pose_df.columns = pd.MultiIndex.from_tuples(pose_df.columns)

        orient_params = {
            "method": "bisector",
            "led1": "redLED_L",
            "led2": "redLED_R",
            "led3": "greenLED",
            "smooth": False,
        }

        pv2 = PoseV2()
        orientation = pv2._calculate_orientation(
            pose_df, orient_params, time, sampling_rate=30.0
        )

        # Bisector should point up (π/2) because led3 is above led1/led2
        assert orientation.shape == (3,)
        assert np.allclose(orientation, np.pi / 2, atol=0.01)

    def test_no_orientation(self, mini_insert):
        """Test no orientation method."""
        from spyglass.position.v2.estim import PoseV2

        time = np.arange(3, dtype=float)
        data = {
            ("scorer", "nose", "x"): [0.0, 1.0, 2.0],
            ("scorer", "nose", "y"): [0.0, 1.0, 2.0],
        }
        pose_df = pd.DataFrame(data, index=time)
        pose_df.columns = pd.MultiIndex.from_tuples(pose_df.columns)

        orient_params = {"method": "none"}

        pv2 = PoseV2()
        orientation = pv2._calculate_orientation(
            pose_df, orient_params, time, sampling_rate=30.0
        )

        # Should return all NaN
        assert orientation.shape == (3,)
        assert np.all(np.isnan(orientation))


class TestCalculateCentroid:
    """Test centroid calculation dispatch."""

    def test_1pt_centroid(self, mini_insert):
        """Test 1-point centroid."""
        from spyglass.position.v2.estim import PoseV2

        time = np.arange(3, dtype=float)
        data = {
            ("scorer", "nose", "x"): [1.0, 2.0, 3.0],
            ("scorer", "nose", "y"): [4.0, 5.0, 6.0],
        }
        pose_df = pd.DataFrame(data, index=time)
        pose_df.columns = pd.MultiIndex.from_tuples(pose_df.columns)

        centroid_params = {
            "method": "1pt",
            "points": {"point1": "nose"},
        }

        pv2 = PoseV2()
        centroid = pv2._calculate_centroid(pose_df, centroid_params)

        # Should match nose position
        assert centroid.shape == (3, 2)
        assert np.allclose(centroid[:, 0], [1.0, 2.0, 3.0])
        assert np.allclose(centroid[:, 1], [4.0, 5.0, 6.0])

    def test_2pt_centroid(self, mini_insert):
        """Test 2-point centroid."""
        from spyglass.position.v2.estim import PoseV2

        time = np.arange(3, dtype=float)
        data = {
            ("scorer", "greenLED", "x"): [0.0, 0.0, 0.0],
            ("scorer", "greenLED", "y"): [0.0, 0.0, 0.0],
            ("scorer", "redLED", "x"): [2.0, 2.0, 2.0],
            ("scorer", "redLED", "y"): [2.0, 2.0, 2.0],
        }
        pose_df = pd.DataFrame(data, index=time)
        pose_df.columns = pd.MultiIndex.from_tuples(pose_df.columns)

        centroid_params = {
            "method": "2pt",
            "points": {"point1": "greenLED", "point2": "redLED"},
            "max_LED_separation": 15.0,
        }

        pv2 = PoseV2()
        centroid = pv2._calculate_centroid(pose_df, centroid_params)

        # Should be midpoint
        assert centroid.shape == (3, 2)
        assert np.allclose(centroid[:, 0], [1.0, 1.0, 1.0])
        assert np.allclose(centroid[:, 1], [1.0, 1.0, 1.0])


class TestSmoothPosition:
    """Test position smoothing and interpolation."""

    def test_interpolation_only(self, mini_insert):
        """Test interpolation without smoothing."""
        from spyglass.position.v2.estim import PoseV2

        position = np.array(
            [[0.0, 0.0], [1.0, 1.0], [np.nan, np.nan], [3.0, 3.0], [4.0, 4.0]]
        )
        timestamps = np.arange(5, dtype=float)

        smooth_params = {
            "interpolate": True,
            "interp_params": {
                "max_pts_to_interp": 10,
                "max_cm_to_interp": 15.0,
            },
            "smooth": False,
        }

        pv2 = PoseV2()
        result = pv2._smooth_position(
            position,
            timestamps,
            sampling_rate=30.0,
            smooth_params=smooth_params,
        )

        # Frame 2 should be interpolated
        assert ~np.isnan(result[2, 0])
        assert ~np.isnan(result[2, 1])
        assert np.isclose(result[2, 0], 2.0)
        assert np.isclose(result[2, 1], 2.0)

    def test_smoothing_only(self, mini_insert):
        """Test smoothing without interpolation."""
        from spyglass.position.v2.estim import PoseV2

        # Create simple position data
        position = np.column_stack(
            [
                np.arange(20, dtype=float),
                np.arange(20, dtype=float),
            ]
        )
        timestamps = np.arange(20, dtype=float)

        smooth_params = {
            "interpolate": False,
            "smooth": True,
            "smoothing_params": {
                "method": "moving_avg",
                "smoothing_duration": 0.3,
            },
        }

        pv2 = PoseV2()
        result = pv2._smooth_position(
            position,
            timestamps,
            sampling_rate=10.0,
            smooth_params=smooth_params,
        )

        # bottleneck move_mean is a trailing window of size
        # round(0.3 * 10) = 3 with min_count=1, so on the ramp arange(20):
        #   i=0 -> mean(x0)=0, i=1 -> mean(x0,x1)=0.5, i>=2 -> i-1
        expected = np.concatenate([[0.0, 0.5], np.arange(1.0, 19.0)])
        assert result.shape == position.shape
        assert np.allclose(result[:, 0], expected)
        assert np.allclose(result[:, 1], expected)

    def test_interp_then_smooth(self, mini_insert):
        """Test interpolation followed by smoothing."""
        from spyglass.position.v2.estim import PoseV2

        position = np.array(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [np.nan, np.nan],
                [3.0, 3.0],
                [4.0, 4.0],
                [5.0, 5.0],
            ]
        )
        timestamps = np.arange(6, dtype=float)

        smooth_params = {
            "interpolate": True,
            "interp_params": {
                "max_pts_to_interp": 10,
                "max_cm_to_interp": 15.0,
            },
            "smooth": True,
            "smoothing_params": {
                "method": "moving_avg",
                "smoothing_duration": 0.2,
            },
        }

        pv2 = PoseV2()
        result = pv2._smooth_position(
            position,
            timestamps,
            sampling_rate=10.0,
            smooth_params=smooth_params,
        )

        # frame 2 interpolates linearly to 2.0, giving the ramp 0..5;
        # trailing move_mean window round(0.2 * 10) = 2, min_count=1:
        #   i=0 -> 0, i>=1 -> mean(x_{i-1}, x_i) = i - 0.5
        expected = np.array([0.0, 0.5, 1.5, 2.5, 3.5, 4.5])
        assert result.shape == position.shape
        assert np.allclose(result[:, 0], expected)
        assert np.allclose(result[:, 1], expected)


class TestCalculateVelocity:
    """Test velocity calculation."""

    def test_velocity_basic(self, pose_v2_instance):
        """Constant motion: speed == 1 cm/s at all frames (np.gradient)."""
        position = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
        timestamps = np.array([0.0, 1.0, 2.0, 3.0])

        vel_2d, speed = pose_v2_instance._calculate_velocity(
            position, timestamps
        )

        # np.gradient gives 1.0 everywhere for uniform motion
        assert vel_2d.shape == (4, 2)
        assert speed.shape == (4,)
        assert np.allclose(vel_2d[:, 0], 1.0, atol=0.01)  # x moves 1/frame
        assert np.allclose(vel_2d[:, 1], 0.0, atol=0.01)  # no y motion
        assert np.allclose(speed, 1.0, atol=0.01)

    def test_velocity_diagonal(self, pose_v2_instance):
        """Diagonal motion: speed == sqrt(2) at interior frames."""
        position = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        timestamps = np.array([0.0, 1.0, 2.0])

        vel_2d, speed = pose_v2_instance._calculate_velocity(
            position, timestamps
        )

        assert np.allclose(speed, np.sqrt(2.0), atol=0.01)

    def test_velocity_with_nans(self, pose_v2_instance):
        """NaN positions propagate through np.gradient central differences.

        With NaN at frame 2: np.gradient central diff at frame 1 reads frame 2
        (NaN) → frame 1 speed becomes NaN.  Frame 2's central diff reads frames
        1 and 3 (both valid) → frame 2 speed is NOT NaN.
        """
        position = np.array(
            [[0.0, 0.0], [1.0, 1.0], [np.nan, np.nan], [3.0, 3.0]]
        )
        timestamps = np.array([0.0, 1.0, 2.0, 3.0])

        vel_2d, speed = pose_v2_instance._calculate_velocity(
            position, timestamps
        )

        assert ~np.isnan(speed[0])  # forward diff: frames 0,1, both valid
        assert np.isnan(speed[1])  # central diff: frames 0,2; frame 2 is NaN
        assert ~np.isnan(speed[2])  # central diff: frames 1,3, both valid
        assert np.isnan(speed[3])  # backward diff: frames 2,3; frame 2 is NaN


class TestPoseV2Integration:
    """Integration tests for full PoseV2 pipeline."""

    def test_pipeline_components_integration(self, mini_insert):
        """Test that pipeline components work together."""
        from spyglass.position.v2.estim import PoseV2

        # Create pose data
        time = np.arange(10, dtype=float)
        data = {
            ("scorer", "greenLED", "x"): np.arange(10, dtype=float),
            ("scorer", "greenLED", "y"): np.arange(10, dtype=float),
            ("scorer", "greenLED", "likelihood"): np.full(10, 0.99),
            ("scorer", "redLED", "x"): np.arange(10, dtype=float) + 1.0,
            ("scorer", "redLED", "y"): np.arange(10, dtype=float) + 1.0,
            ("scorer", "redLED", "likelihood"): np.full(10, 0.99),
        }
        pose_df = pd.DataFrame(data, index=time)
        pose_df.columns = pd.MultiIndex.from_tuples(pose_df.columns)

        # Apply likelihood threshold
        pv2 = PoseV2()
        pose_df = pv2._apply_likelihood_threshold(pose_df, 0.95)

        # Calculate orientation
        orient_params = {
            "method": "two_pt",
            "bodypart1": "greenLED",
            "bodypart2": "redLED",
            "smooth": False,
        }
        orientation = pv2._calculate_orientation(
            pose_df, orient_params, time, sampling_rate=30.0
        )

        # Calculate centroid
        centroid_params = {
            "method": "2pt",
            "points": {"point1": "greenLED", "point2": "redLED"},
            "max_LED_separation": 15.0,
        }
        centroid = pv2._calculate_centroid(pose_df, centroid_params)

        # Smooth position
        smooth_params = {
            "interpolate": False,
            "smooth": True,
            "smoothing_params": {
                "method": "moving_avg",
                "smoothing_duration": 0.1,
            },
        }
        centroid_smooth = pv2._smooth_position(
            centroid, time, sampling_rate=30.0, smooth_params=smooth_params
        )

        # Calculate velocity
        vel_2d, speed = pv2._calculate_velocity(centroid_smooth, time)

        # orientation = arctan2(green - red) = arctan2(-1, -1) = -3π/4
        assert orientation.shape == (10,)
        assert np.allclose(orientation, -3 * np.pi / 4)

        # 2pt centroid: raw midpoints are i+0.5, but calculate_centroid applies
        # an internal trailing moving-average (window 3), so the head ramps
        # 0.5, 1.0, 1.5 before settling to the lagged linear run. x == y here.
        expected_centroid = [0.5, 1.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]
        assert centroid.shape == (10, 2)
        assert np.allclose(centroid[:, 0], expected_centroid)
        assert np.allclose(centroid[:, 1], expected_centroid)

        # smoothed centroid steps by 1/frame in x and y in its linear
        # interior, so speed settles at sqrt(2) away from the smoothing edge
        assert centroid_smooth.shape == (10, 2)
        assert vel_2d.shape == (10, 2)
        assert speed.shape == (10,)
        assert np.allclose(speed[3:9], np.sqrt(2.0))


class TestMergeLayout:
    """``fetch_pose_dataframe`` answers in the layout the merge table promises.

    ``PositionOutput.fetch_pose_dataframe`` is pipeline-agnostic: the caller
    holds a ``merge_id`` and cannot know which pipeline wrote the entry, so
    every part must answer in one shape. ``DLCPosV1`` sets it -- two column
    levels, body part first, ``video_frame_ind`` beside ``x``/``y``/
    ``likelihood``. ``PoseV2`` returned ``PoseEstim``'s three levels with the
    scorer first, so ``behavior/v1/core.py`` read the scorer name as the whole
    body-part list.
    """

    @staticmethod
    def _nwb_with_two_bodyparts(n=4):
        """A real ndx-pose NWB, so the frame comes out of the read path."""
        from datetime import datetime, timezone

        import ndx_pose
        from pynwb import NWBFile, ProcessingModule

        timestamps = 1687474800.0 + np.arange(n) / 30.0
        series = [
            ndx_pose.PoseEstimationSeries(
                name=f"{bodypart}_pose",
                data=np.column_stack(
                    [np.full(n, x_val), np.full(n, x_val + 1.0)]
                ),
                timestamps=timestamps,
                confidence=np.full(n, 0.9),
                unit="cm",
                reference_frame="image",
            )
            for bodypart, x_val in (("greenLED", 10.0), ("redLED_C", 20.0))
        ]
        pose_est = ndx_pose.PoseEstimation(
            name="PoseEstimation",
            pose_estimation_series=series,
            description="merge-layout test",
            source_software="DLC",
        )
        behavior = ProcessingModule(name="behavior", description="test")
        behavior.add(pose_est)
        nwbf = NWBFile(
            session_description="test",
            identifier="merge-layout",
            session_start_time=datetime.now(timezone.utc),
        )
        nwbf.add_processing_module(behavior)
        return nwbf, timestamps

    def _fetch(self, PoseV2, pose_v2_row, n=4):
        """Run the real accessor against the real stored row.

        Only the HDF5 read is stood in for, and the stand-in is a genuine
        ``NWBFile`` holding genuine ``ndx_pose`` objects -- the row, the
        restriction onto ``PoseEstim``, ``fetch1_dataframe`` and the recast
        are all the production path.
        """
        nwbf, timestamps = self._nwb_with_two_bodyparts(n)
        key = {k: pose_v2_row[k] for k in PoseV2.primary_key}
        with patch(
            "spyglass.position.v2.estim.get_nwb_file", return_value=nwbf
        ):
            df = (PoseV2() & key).fetch_pose_dataframe()
        return df, timestamps

    def test_the_bodypart_comes_first(self, PoseV2, pose_v2_row):
        """Two levels, body part first -- what consumers read as level 0."""
        df, _ = self._fetch(PoseV2, pose_v2_row)

        assert df.columns.nlevels == 2
        assert list(df.columns.get_level_values(0).unique()) == [
            "greenLED",
            "redLED_C",
        ]

    def test_each_bodypart_carries_the_v1_columns(self, PoseV2, pose_v2_row):
        """``DLCPoseEstimation.BodyPart``'s COLUMNS, in its order."""
        df, _ = self._fetch(PoseV2, pose_v2_row)

        for bodypart in ("greenLED", "redLED_C"):
            assert list(df[bodypart].columns) == [
                "video_frame_ind",
                "x",
                "y",
                "likelihood",
            ]

    def test_a_bodypart_list_selects(self, PoseV2, pose_v2_row):
        """``behavior/v1/core.py`` raised ``KeyError`` on this line."""
        df, _ = self._fetch(PoseV2, pose_v2_row)

        selected = df[["greenLED", "redLED_C"]]

        assert list(selected.columns.get_level_values(0).unique()) == [
            "greenLED",
            "redLED_C",
        ]
        np.testing.assert_array_equal(
            selected["greenLED"]["x"].to_numpy(), np.full(4, 10.0)
        )

    def test_the_coordinates_survive_the_recast(self, PoseV2, pose_v2_row):
        """Reshaping columns must not move the data under them."""
        df, timestamps = self._fetch(PoseV2, pose_v2_row)

        np.testing.assert_array_equal(
            df["redLED_C"]["x"].to_numpy(), np.full(4, 20.0)
        )
        np.testing.assert_array_equal(
            df["redLED_C"]["y"].to_numpy(), np.full(4, 21.0)
        )
        np.testing.assert_array_equal(
            df["greenLED"]["likelihood"].to_numpy(), np.full(4, 0.9)
        )
        np.testing.assert_array_equal(df.index.to_numpy(), timestamps)
        assert df.index.name == "time"

    def test_video_frame_ind_is_the_row_number(self, PoseV2, pose_v2_row):
        """V2 stores no frame index; one pose row per video timestamp."""
        df, _ = self._fetch(PoseV2, pose_v2_row, n=6)

        np.testing.assert_array_equal(
            df["greenLED"]["video_frame_ind"].to_numpy(), np.arange(6)
        )

    def test_a_3d_entry_keeps_its_z(self, PoseV2, pose_v2_row):
        """A 3-D entry carries ``z``; ``["x", "y"]`` still selects."""
        from datetime import datetime, timezone

        import ndx_pose
        from pynwb import NWBFile, ProcessingModule

        n = 4
        series = ndx_pose.PoseEstimationSeries(
            name="greenLED_pose",
            data=np.column_stack(
                [np.full(n, 1.0), np.full(n, 2.0), np.full(n, 3.0)]
            ),
            timestamps=1687474800.0 + np.arange(n) / 30.0,
            confidence=np.full(n, 0.9),
            unit="cm",
            reference_frame="image",
        )
        behavior = ProcessingModule(name="behavior", description="test")
        behavior.add(
            ndx_pose.PoseEstimation(
                name="PoseEstimation_3d",
                pose_estimation_series=[series],
                description="3-D merge-layout test",
                source_software="DLC",
            )
        )
        nwbf = NWBFile(
            session_description="test",
            identifier="merge-layout-3d",
            session_start_time=datetime.now(timezone.utc),
        )
        nwbf.add_processing_module(behavior)

        key = {k: pose_v2_row[k] for k in PoseV2.primary_key}
        with patch(
            "spyglass.position.v2.estim.get_nwb_file", return_value=nwbf
        ):
            df = (PoseV2() & key).fetch_pose_dataframe()

        assert list(df["greenLED"].columns) == [
            "video_frame_ind",
            "x",
            "y",
            "z",
            "likelihood",
        ]
        np.testing.assert_array_equal(
            df["greenLED"][["x", "y"]].to_numpy(),
            np.column_stack([np.full(n, 1.0), np.full(n, 2.0)]),
        )
        np.testing.assert_array_equal(
            df["greenLED"]["z"].to_numpy(), np.full(n, 3.0)
        )

    def test_the_formatter_reads_x_y_and_likelihood(self, PoseV2, pose_v2_row):
        """``format_dataset_for_moseq`` indexes each part this way."""
        df, _ = self._fetch(PoseV2, pose_v2_row)

        part = df["greenLED"]

        np.testing.assert_array_equal(
            part[["x", "y"]].to_numpy(),
            np.column_stack([np.full(4, 10.0), np.full(4, 11.0)]),
        )
        np.testing.assert_array_equal(
            part["likelihood"].to_numpy(), np.full(4, 0.9)
        )


class TestFetchMethods:
    """Test PoseV2's fetch_pose_dataframe and video-path accessors."""

    def test_fetch_video_paths_returns_all_valid(
        self, pose_v2_instance, tmp_path
    ):
        """fetch_video_paths() returns all existing video paths."""
        vid1 = tmp_path / "video1.mp4"
        vid2 = tmp_path / "video2.mp4"
        vid1.touch()
        vid2.touch()
        missing = "/nonexistent/path.mp4"

        with (
            patch.object(pose_v2_instance, "ensure_single_entry"),
            patch.object(pose_v2_instance, "fetch1", return_value="test_group"),
            patch("spyglass.position.v2.estim.VidFileGroup") as mock_vfg,
            patch("spyglass.position.v2.estim.VideoFile"),
        ):
            mock_rows = MagicMock()
            mock_rows.fetch.return_value = [str(vid1), missing, str(vid2)]
            mock_vfg.File.__and__.return_value.__mul__.return_value = mock_rows

            result = pose_v2_instance.fetch_video_paths()

        assert result == [str(vid1), str(vid2)]

    def test_fetch_video_paths_raises_on_no_valid_paths(self, pose_v2_instance):
        """fetch_video_paths() raises ValueError when no valid videos found."""
        with (
            patch.object(pose_v2_instance, "ensure_single_entry"),
            patch.object(
                pose_v2_instance, "fetch1", return_value="empty_group"
            ),
            patch("spyglass.position.v2.estim.VidFileGroup") as mock_vfg,
            patch("spyglass.position.v2.estim.VideoFile"),
        ):
            mock_rows = MagicMock()
            mock_rows.fetch.return_value = []
            mock_vfg.File.__and__.return_value.__mul__.return_value = mock_rows

            with pytest.raises(ValueError, match="No valid video paths"):
                pose_v2_instance.fetch_video_paths()

    def test_fetch_video_path_returns_the_single_path(
        self, pose_v2_instance, tmp_path
    ):
        """fetch_video_path() returns a one-video group's path as a str."""
        vid = tmp_path / "video1.mp4"
        vid.touch()

        with (
            patch.object(pose_v2_instance, "ensure_single_entry"),
            patch.object(pose_v2_instance, "fetch1", return_value="one_group"),
            patch("spyglass.position.v2.estim.VidFileGroup") as mock_vfg,
            patch("spyglass.position.v2.estim.VideoFile"),
        ):
            mock_rows = MagicMock()
            mock_rows.fetch.return_value = [str(vid)]
            restricted = mock_vfg.File.__and__.return_value
            restricted.__mul__.return_value = mock_rows
            restricted.__len__.return_value = 1

            result = pose_v2_instance.fetch_video_path()

        assert result == str(vid)
        assert isinstance(result, str)

    def test_fetch_video_path_raises_on_multi_camera_group(
        self, pose_v2_instance, tmp_path
    ):
        """fetch_video_path() refuses a group holding several videos."""
        vid1 = tmp_path / "video1.mp4"
        vid2 = tmp_path / "video2.mp4"
        vid1.touch()
        vid2.touch()

        with (
            patch.object(pose_v2_instance, "ensure_single_entry"),
            patch.object(pose_v2_instance, "fetch1", return_value="two_group"),
            patch("spyglass.position.v2.estim.VidFileGroup") as mock_vfg,
            patch("spyglass.position.v2.estim.VideoFile"),
        ):
            mock_rows = MagicMock()
            mock_rows.fetch.return_value = [str(vid1), str(vid2)]
            restricted = mock_vfg.File.__and__.return_value
            restricted.__mul__.return_value = mock_rows
            restricted.__len__.return_value = 2

            with pytest.raises(ValueError) as excinfo:
                pose_v2_instance.fetch_video_path()

        message = str(excinfo.value)
        assert "two_group" in message
        assert "2" in message
        assert "fetch_video_paths" in message

    def test_a_camera_absent_from_disk_still_counts(
        self, pose_v2_instance, tmp_path
    ):
        """Three registered videos, one on disk, is not a one-video group.

        The count comes from the group's ``VideoFile`` rows. Counting the
        paths that survive the on-disk filter let this group answer with
        whichever camera happened to be present.
        """
        present = tmp_path / "cam0.mp4"
        present.touch()
        paths = [
            str(present),
            str(tmp_path / "cam1.mp4"),
            str(tmp_path / "cam2.mp4"),
        ]

        with (
            patch.object(pose_v2_instance, "ensure_single_entry"),
            patch.object(pose_v2_instance, "fetch1", return_value="cam_group"),
            patch("spyglass.position.v2.estim.VidFileGroup") as mock_vfg,
            patch("spyglass.position.v2.estim.VideoFile"),
        ):
            mock_rows = MagicMock()
            mock_rows.fetch.return_value = paths
            restricted = mock_vfg.File.__and__.return_value
            restricted.__mul__.return_value = mock_rows
            restricted.__len__.return_value = 3

            with pytest.raises(ValueError) as excinfo:
                pose_v2_instance.fetch_video_path()

        message = str(excinfo.value)
        assert "holds 3 videos" in message
        assert str(present) not in message  # not answered with the one found

    def test_a_row_with_no_path_is_refused(self, pose_v2_instance, tmp_path):
        """An unregistered video is a refusal, not a smaller group."""
        present = tmp_path / "cam0.mp4"
        present.touch()

        with (
            patch.object(pose_v2_instance, "ensure_single_entry"),
            patch.object(pose_v2_instance, "fetch1", return_value="part_group"),
            patch("spyglass.position.v2.estim.VidFileGroup") as mock_vfg,
            patch("spyglass.position.v2.estim.VideoFile"),
        ):
            mock_rows = MagicMock()
            mock_rows.fetch.return_value = [str(present), None, ""]
            restricted = mock_vfg.File.__and__.return_value
            restricted.__mul__.return_value = mock_rows
            restricted.__len__.return_value = 3

            with pytest.raises(ValueError) as excinfo:
                pose_v2_instance.fetch_video_paths()

        message = str(excinfo.value)
        assert "2 of 3" in message
        assert "part_group" in message


class TestPositionOutputInsert:
    """Test that PoseV2.make() inserts into PositionOutput."""

    def test_make_calls_merge_insert(self, pose_v2_instance):
        """make() calls PositionOutput._merge_insert after self.insert1()."""
        key = {
            "model_id": "test_model",
            "vid_group_id": "test_group",
            "pose_estim_params_id": "default",
            "pose_params_id": "default",
        }

        mock_pose_df = pd.DataFrame(
            {
                ("scorer", "nose", "x"): [1.0, 2.0],
                ("scorer", "nose", "y"): [1.0, 2.0],
                ("scorer", "nose", "likelihood"): [0.99, 0.99],
            },
            index=[0.0, 1.0],
        )
        mock_pose_df.columns = pd.MultiIndex.from_tuples(mock_pose_df.columns)

        mock_outputs = {
            "orientation": np.array([0.0, 0.1]),
            "centroid": np.array([[1.0, 1.0], [2.0, 2.0]]),
            "velocity_2d": np.array([[0.0, 0.0], [1.0, 0.0]]),
            "speed": np.array([0.0, 1.0]),
            "timestamps": np.array([0.0, 1.0]),
            "sampling_rate": 1.0,
        }
        mock_obj_ids = {
            "orient": "o_id",
            "centroid": "c_id",
            "velocity": "v_id",
            "smoothed_pose": "sp_id",
        }
        mock_params = {
            "orient": {"method": "none"},
            "centroid": {"method": "1pt", "points": {"point1": "nose"}},
            "smoothing": {"interpolate": False, "smooth": False},
        }

        with (
            patch.object(
                type(pose_v2_instance),
                "_get_nwb_file_name",
                return_value="test.nwb",
            ),
            patch("spyglass.position.v2.estim.PoseEstim") as mock_pe,
            patch("spyglass.position.v2.estim.PoseParams") as mock_pp,
            patch(
                "spyglass.position.utils.pose_processing.compute_pose_outputs",
                return_value=mock_outputs,
            ),
            patch.object(
                pose_v2_instance,
                "_store_pose_nwb",
                return_value=("analysis.nwb", mock_obj_ids),
            ),
            patch.object(pose_v2_instance, "insert1"),
            patch(
                "spyglass.position.position_merge.PositionOutput._merge_insert"
            ) as mock_merge,
        ):
            mock_restricted = MagicMock()
            mock_restricted.fetch1.return_value = {
                **key,
                "analysis_file_name": "analysis.nwb",
            }
            mock_restricted.fetch1_dataframe.return_value = mock_pose_df
            # make_fetch declines a row whose coordinates are not in cm.
            mock_restricted.coordinate_unit.return_value = "cm"
            mock_pe.__and__.return_value = mock_restricted
            mock_pp.__and__.return_value.fetch1.return_value = mock_params

            # Tri-part make: fetch -> compute -> insert.
            fetched = pose_v2_instance.make_fetch(key)
            computed = pose_v2_instance.make_compute(key, *fetched)
            pose_v2_instance.make_insert(key, *computed)

            mock_merge.assert_called_once()
            call_args = mock_merge.call_args
            assert call_args.kwargs.get("part_name") == "PoseV2"
            assert call_args.kwargs.get("skip_duplicates") is True


class TestPoseV2SessionResolution:
    """Resolving a PoseV2 entry back to its recording session (issue #1680).

    ``VidFileGroup`` collapses a set of ``VideoFile`` rows into an opaque
    ``vid_group_id``, so unlike ``DLCPosV1`` neither ``nwb_file_name`` nor
    ``epoch`` rides the primary key down. ``fetch_by_epoch`` walks back out
    through ``VidFileGroup.File`` instead of duplicating the attribute.
    """

    def test_get_nwb_file_name_resolves(
        self, pose_v2_instance, single_session_group, two_sessions
    ):
        """Single-session group resolves to that session."""
        result = pose_v2_instance._get_nwb_file_name(
            {"vid_group_id": single_session_group}
        )
        assert result == two_sessions["names"][0]

    def test_get_nwb_file_name_raises_on_multi_session(
        self, pose_v2_instance, multi_session_group
    ):
        """Multi-session group raises rather than returning None.

        The only consumer, ``_store_pose_nwb``, passes the value to
        ``AnalysisNwbfile.create()``, which rejects None. Returning it
        merely defers the failure to a less informative site.
        """
        with pytest.raises(ValueError, match="Expected exactly 1 common NWB"):
            pose_v2_instance._get_nwb_file_name(
                {"vid_group_id": multi_session_group}
            )


class TestFetchByEpoch:
    """``PoseV2.fetch_by_epoch``: select entries by recording session or epoch.

    This is the issue #1680 ask, answered with a helper rather than a stored
    attribute: the session is already reachable through ``VidFileGroup.File``,
    so duplicating it onto ``PoseV2`` would add a second source of truth.
    """

    def test_selects_matching_session(self, PoseV2, pose_v2_row, two_sessions):
        """A session restriction returns the entry recorded in that session."""
        assert PoseV2().fetch_by_epoch(
            {"nwb_file_name": two_sessions["names"][0]}
        ).fetch1("KEY") == {
            k: v for k, v in pose_v2_row.items() if k in PoseV2.primary_key
        }

    def test_excludes_other_session(self, PoseV2, pose_v2_row, two_sessions):
        """A different session returns nothing, not everything.

        Guards the DataJoint footgun this helper exists to avoid: restricting
        by an attribute a table does not have is silently ignored, so a naive
        ``PoseV2 & {"nwb_file_name": ...}`` returns *every* row.
        """
        assert (
            len(
                PoseV2().fetch_by_epoch(
                    {"nwb_file_name": two_sessions["names"][1]}
                )
            )
            == 0
        )

    def test_epoch_granularity(self, PoseV2, pose_v2_row, two_sessions):
        """Restricting to the wrong epoch excludes the entry."""
        name = two_sessions["names"][0]
        assert len(PoseV2().fetch_by_epoch({"nwb_file_name": name, "epoch": 1}))
        assert not len(
            PoseV2().fetch_by_epoch({"nwb_file_name": name, "epoch": 99})
        )

    def test_composes_with_restriction(self, PoseV2, pose_v2_row, two_sessions):
        """Callable on an already-restricted query, not just the full table."""
        name = two_sessions["names"][0]
        restricted = PoseV2 & {"pose_params_id": pose_v2_row["pose_params_id"]}
        assert len(restricted.fetch_by_epoch({"nwb_file_name": name})) == 1

        no_match = PoseV2 & {"pose_params_id": "definitely_not_a_params_id"}
        assert len(no_match.fetch_by_epoch({"nwb_file_name": name})) == 0

    def test_multicam_group_yields_one_row(
        self, PoseV2, multicam_pose_v2_row, multicam_session
    ):
        """A 3-camera group must not repeat its entry once per camera.

        The join posted on the issue (``PoseV2 * VidFileGroup.File``) fans out
        to one row per matching video; ``fetch_by_epoch`` deduplicates.
        """
        result = PoseV2().fetch_by_epoch(
            {"nwb_file_name": multicam_session["name"]}
        )
        assert len(result) == 1

    def test_default_restriction_matches_all(self, PoseV2, pose_v2_row):
        """No restriction → every session-linked entry."""
        assert len(PoseV2().fetch_by_epoch()) == len(PoseV2())


def _make_two_led_pose_df(n=300, sampling_rate=30.0, seed=42):
    """Return a 2-LED (greenLED + redLED) MultiIndex pose DataFrame.

    Both bodyparts follow a correlated random walk with realistic likelihood
    values and a few low-confidence gaps, matching the kind of data V1's
    DLCPoseEstimation would produce for a circular-track session.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sampling_rate

    green_x = np.cumsum(rng.normal(0, 0.5, n)) + 50.0
    green_y = np.cumsum(rng.normal(0, 0.5, n)) + 50.0
    red_x = green_x + rng.normal(10.0, 0.1, n)
    red_y = green_y + rng.normal(0.0, 0.1, n)

    # likelihood: mostly high, ~12 % below 0.6 threshold
    like_g = rng.uniform(0.3, 1.0, n)
    like_r = rng.uniform(0.3, 1.0, n)

    data = {
        ("scorer", "greenLED", "x"): green_x,
        ("scorer", "greenLED", "y"): green_y,
        ("scorer", "greenLED", "likelihood"): like_g,
        ("scorer", "redLED", "x"): red_x,
        ("scorer", "redLED", "y"): red_y,
        ("scorer", "redLED", "likelihood"): like_r,
    }
    df = pd.DataFrame(data, index=t)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


class TestParityV1Pipeline:
    """compute_pose_outputs must be numerically identical to calling the
    shared V1 utility functions step by step.

    V1's DLC pipeline calls the same shared utils (centroid.py, orientation.py,
    interpolation.py, velocity.py) as V2's compute_pose_outputs, via
    DataJoint table methods.  These tests verify that compute_pose_outputs
    orchestrates those utils in the exact same order and with the same
    parameters, so any future code change that breaks parity is caught
    immediately without needing a production database.
    """

    # params that match V1's default DLC pipeline configuration
    _SMOOTH = {
        "likelihood_thresh": 0.6,
        "interpolate": True,
        "interp_params": {
            "max_pts_to_interp": 15,
            "max_cm_to_interp": 20.0,
        },
        "smooth": True,
        "smoothing_params": {
            "method": "moving_avg",
            "smoothing_duration": 0.05,
        },
    }
    _ORIENT_2PT = {
        "method": "two_pt",
        "bodypart1": "greenLED",
        "bodypart2": "redLED",
        "smooth": False,
    }
    _CENTROID_2PT = {
        "method": "2pt",
        "points": {"point1": "greenLED", "point2": "redLED"},
        "max_LED_separation": 50.0,
    }
    _CENTROID_1PT = {
        "method": "1pt",
        "points": {"point1": "greenLED"},
    }

    def _v1_pipeline(
        self, pose_df, orient_params, centroid_params, smooth_params
    ):
        """Run V1's shared utility functions step by step.

        Mirrors what DLCSmoothInterp → DLCCentroid → DLCOrientation tables do
        internally, using only the shared utils that both V1 and V2 import.
        """
        from spyglass.position.utils.centroid import calculate_centroid
        from spyglass.position.utils.general import flatten_multiindex
        from spyglass.position.utils.interpolation import (
            get_smoothing_function,
            interp_position,
        )
        from spyglass.position.utils.orientation import (
            get_span_start_stop,
            no_orientation,
            two_pt_orientation,
        )
        from spyglass.position.utils.pose_processing import (
            _smooth_bodypart_positions,
            apply_likelihood_threshold,
        )
        from spyglass.position.utils.velocity import compute_velocity

        timestamps = pose_df.index.values
        sr = float(1 / np.median(np.diff(timestamps)))

        # 1. likelihood threshold
        thresh = smooth_params.get("likelihood_thresh", 0.95)
        pose_threshed = apply_likelihood_threshold(pose_df, thresh)

        # 2. flatten to (bodypart, coord)
        pose_flat = flatten_multiindex(pose_threshed)

        # 3. per-bodypart smooth (DLCSmoothInterp)
        if smooth_params.get("interpolate", False) or smooth_params.get(
            "smooth", False
        ):
            pose_flat = _smooth_bodypart_positions(pose_flat, smooth_params, sr)

        # 4. orientation (DLCOrientation)
        method = orient_params["method"]
        if method == "two_pt":
            orientation = two_pt_orientation(
                pose_flat,
                point1=orient_params["bodypart1"],
                point2=orient_params["bodypart2"],
            )
        else:
            orientation = no_orientation(pose_flat)

        # 5. centroid (DLCCentroid)
        max_sep = centroid_params.get("max_LED_separation")
        centroid_raw = calculate_centroid(
            pose_flat, centroid_params["points"], max_sep
        )

        # 6. centroid post-smooth / interpolation (DLCCentroid params)
        pos_df = pd.DataFrame(
            centroid_raw, columns=["x", "y"], index=timestamps
        )
        if smooth_params.get("interpolate", False):
            is_nan = np.isnan(pos_df["x"]) | np.isnan(pos_df["y"])
            if np.any(is_nan):
                nan_spans = get_span_start_stop(np.where(is_nan)[0])
                interp_p = smooth_params.get("interp_params", {})
                pos_df = interp_position(
                    pos_df,
                    nan_spans,
                    max_pts_to_interp=interp_p.get("max_pts_to_interp"),
                    max_cm_to_interp=interp_p.get("max_cm_to_interp"),
                )
        if smooth_params.get("smooth", False):
            sp = smooth_params["smoothing_params"]
            sm = sp["method"]
            smooth_func = get_smoothing_function(sm)
            if sm == "moving_avg":
                pos_df = smooth_func(
                    pos_df,
                    smoothing_duration=sp["smoothing_duration"],
                    sampling_rate=sr,
                )

        centroid_smooth = pos_df[["x", "y"]].values

        # 7. velocity (shared compute_velocity)
        vel_std = smooth_params.get("velocity_smoothing_std_dev") or None
        velocity_2d, speed = compute_velocity(
            centroid_smooth, timestamps, smooth_std_dev=vel_std
        )

        return {
            "orientation": orientation,
            "centroid": centroid_smooth,
            "velocity_2d": velocity_2d,
            "speed": speed,
        }

    def test_parity_two_pt_centroid_and_orientation(self):
        """2-LED session: compute_pose_outputs matches V1 step-by-step."""
        from spyglass.position.utils.pose_processing import compute_pose_outputs

        pose_df = _make_two_led_pose_df()

        v1 = self._v1_pipeline(
            pose_df, self._ORIENT_2PT, self._CENTROID_2PT, self._SMOOTH
        )
        v2 = compute_pose_outputs(
            pose_df, self._ORIENT_2PT, self._CENTROID_2PT, self._SMOOTH
        )

        assert np.allclose(
            v2["orientation"], v1["orientation"], atol=1e-10, equal_nan=True
        ), "orientation diverged from V1 step-by-step"
        assert np.allclose(
            v2["centroid"], v1["centroid"], atol=1e-10, equal_nan=True
        ), "centroid diverged from V1 step-by-step"
        assert np.allclose(
            v2["velocity_2d"], v1["velocity_2d"], atol=1e-10, equal_nan=True
        ), "velocity_2d diverged from V1 step-by-step"
        assert np.allclose(
            v2["speed"], v1["speed"], atol=1e-10, equal_nan=True
        ), "speed diverged from V1 step-by-step"

    def test_parity_one_pt_centroid_no_orientation(self):
        """1-LED session (whiteLED-style): matches V1 step-by-step."""
        from spyglass.position.utils.pose_processing import compute_pose_outputs

        # 1-bodypart data (matches V1 mini session: whiteLED only)
        n, sr = 300, 30.0
        rng = np.random.default_rng(7)
        t = np.arange(n) / sr
        x = np.cumsum(rng.normal(0, 0.5, n)) + 50.0
        y = np.cumsum(rng.normal(0, 0.5, n)) + 50.0
        like = rng.uniform(0.4, 1.0, n)
        data = {
            ("scorer", "greenLED", "x"): x,
            ("scorer", "greenLED", "y"): y,
            ("scorer", "greenLED", "likelihood"): like,
        }
        pose_df = pd.DataFrame(data, index=t)
        pose_df.columns = pd.MultiIndex.from_tuples(pose_df.columns)

        orient_none = {"method": "none"}

        v1 = self._v1_pipeline(
            pose_df, orient_none, self._CENTROID_1PT, self._SMOOTH
        )
        v2 = compute_pose_outputs(
            pose_df, orient_none, self._CENTROID_1PT, self._SMOOTH
        )

        assert np.all(
            np.isnan(v2["orientation"])
        ), "1-pt orientation must be NaN"
        assert np.allclose(
            v2["centroid"], v1["centroid"], atol=1e-10, equal_nan=True
        ), "1-pt centroid diverged from V1 step-by-step"
        assert np.allclose(
            v2["speed"], v1["speed"], atol=1e-10, equal_nan=True
        ), "1-pt speed diverged from V1 step-by-step"

    def test_parity_no_smoothing(self):
        """No-smooth path: compute_pose_outputs matches V1 with raw output."""
        from spyglass.position.utils.pose_processing import compute_pose_outputs

        smooth_raw = {
            "likelihood_thresh": 0.5,
            "interpolate": False,
            "smooth": False,
        }
        pose_df = _make_two_led_pose_df(n=100, seed=99)

        v1 = self._v1_pipeline(
            pose_df, self._ORIENT_2PT, self._CENTROID_2PT, smooth_raw
        )
        v2 = compute_pose_outputs(
            pose_df, self._ORIENT_2PT, self._CENTROID_2PT, smooth_raw
        )

        assert np.allclose(
            v2["centroid"], v1["centroid"], atol=1e-10, equal_nan=True
        ), "no-smooth centroid diverged from V1 step-by-step"
        assert np.allclose(
            v2["speed"], v1["speed"], atol=1e-10, equal_nan=True
        ), "no-smooth speed diverged from V1 step-by-step"

    def test_parity_velocity_smoothing(self):
        """Velocity Gaussian smoothing path matches V1."""
        from spyglass.position.utils.pose_processing import compute_pose_outputs

        smooth_with_vel = {
            **self._SMOOTH,
            "velocity_smoothing_std_dev": 0.1,
        }
        pose_df = _make_two_led_pose_df(n=200, seed=13)

        v1 = self._v1_pipeline(
            pose_df, self._ORIENT_2PT, self._CENTROID_2PT, smooth_with_vel
        )
        v2 = compute_pose_outputs(
            pose_df, self._ORIENT_2PT, self._CENTROID_2PT, smooth_with_vel
        )

        assert np.allclose(
            v2["speed"], v1["speed"], atol=1e-10, equal_nan=True
        ), "velocity-smoothed speed diverged from V1 step-by-step"


class TestMakeVideoDrawsThePose:
    """`make_video` hands VideoMaker frame numbers and a real scale.

    No test called `make_video` before this, which is how review item 8 went
    unseen: it rendered 270 bare frames, each labelled `time = 0.0000s`.
    VideoMaker is mocked because the defect is entirely in *what it is
    given* -- rendering a real clip proves nothing extra and costs minutes.
    """

    TIMESTAMPS = np.array(
        [1687474800.08, 1687474800.11, 1687474800.15, 1687474800.18]
    )

    def _call(self, pose_v2_instance, tmp_path, meters_per_pixel, **kwargs):
        """Run make_video against mocked tables, returning VideoMaker kwargs.

        ``VideoMaker`` is patched on the module object fetched through
        ``importlib``, not by target string. ``position/utils/__init__.py``
        re-exports the *function* ``make_video`` from the submodule of the
        same name, so the package attribute is the function and
        ``patch("spyglass.position.utils.make_video.VideoMaker")`` walks onto
        it and raises ``AttributeError``. ``import ... as`` has the same
        problem: it binds the shadowing attribute too. Production code is
        unaffected -- a real ``from ... import`` statement resolves through
        ``sys.modules`` and gets the module.
        """
        import importlib

        make_video_mod = importlib.import_module(
            "spyglass.position.utils.make_video"
        )

        video = tmp_path / "cam.mp4"
        video.write_bytes(b"MOCK")

        df = pd.DataFrame(
            {
                "position_x": [1.0, 2.0, 3.0, 4.0],
                "position_y": [5.0, 6.0, 7.0, 8.0],
                "orientation": [0.1, 0.2, 0.3, 0.4],
            },
            index=self.TIMESTAMPS,
        )

        rows = MagicMock()
        rows.fetch.return_value = [str(video)]

        with (
            patch.object(pose_v2_instance, "ensure_single_entry"),
            patch.object(pose_v2_instance, "fetch1_dataframe", return_value=df),
            patch.object(
                pose_v2_instance,
                "fetch1",
                return_value={"vid_group_id": "grp", "model_id": "m"},
            ),
            patch("spyglass.position.v2.estim.VidFileGroup") as mock_vfg,
            patch("spyglass.position.v2.estim.VideoFile"),
            patch("spyglass.position.v2.estim.PoseEstim") as mock_estim,
            patch.object(make_video_mod, "VideoMaker") as mock_maker,
        ):
            mock_vfg.File.__and__.return_value.__mul__.return_value = rows
            # `make_video` reaches PoseEstim two ways: the scale off the
            # class, and `PoseEstim() & restriction` off an instance. Both
            # need wiring, on one mock standing in for the whole class.
            mock_estim._fetch_meters_per_pixel.return_value = meters_per_pixel
            # Falsy, so the raw-bodypart overlay is skipped: item 8 is about
            # the processed pose.
            mock_estim.return_value.__and__.return_value.__bool__.return_value = (
                False
            )
            pose_v2_instance.make_video(
                output_path=str(tmp_path / "out.mp4"), **kwargs
            )

        return mock_maker.call_args.kwargs

    def test_frame_numbers_are_row_numbers(self, pose_v2_instance, tmp_path):
        """Row number is frame number; the timestamps are session clock times.

        Casting those to int gave 1687474800, which matches no frame in a
        270-frame clip, so nothing was ever drawn.
        """
        got = self._call(pose_v2_instance, tmp_path, 0.001)

        np.testing.assert_array_equal(
            got["video_frame_inds"], np.array([0, 1, 2, 3])
        )

    def test_position_time_is_the_session_clock(
        self, pose_v2_instance, tmp_path
    ):
        """The times are passed through, not divided by a probed frame rate."""
        got = self._call(pose_v2_instance, tmp_path, 0.001)

        np.testing.assert_allclose(got["position_time"], self.TIMESTAMPS)

    def test_scale_comes_from_the_camera(self, pose_v2_instance, tmp_path):
        """cm_to_pixels is meters_per_pixel * 100, as V1 passes it."""
        got = self._call(pose_v2_instance, tmp_path, 0.001)

        assert got["cm_to_pixels"] == pytest.approx(0.1)

    def test_an_explicit_scale_is_kept(self, pose_v2_instance, tmp_path):
        """A caller's value wins over the camera's."""
        got = self._call(pose_v2_instance, tmp_path, 0.001, cm_to_pixels=0.25)

        assert got["cm_to_pixels"] == pytest.approx(0.25)

    def test_an_uncalibrated_camera_warns(
        self, pose_v2_instance, tmp_path, caplog
    ):
        """Falling back to 1.0 says the dots will not sit on the animal.

        Captured at DEBUG: `_warn_msg` logs at debug under test mode
        (`utils/mixins/base.py`), so a WARNING-level capture sees nothing.
        """
        with caplog.at_level("DEBUG", logger="spyglass"):
            got = self._call(pose_v2_instance, tmp_path, None)

        assert got["cm_to_pixels"] == 1.0
        assert "cm_to_pixels=1.0" in caplog.text
