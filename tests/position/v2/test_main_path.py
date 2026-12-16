"""End-to-end populate of the 2-D pose path, without a pose package.

CI runs `--no-pose`, so `make_compute`'s 2-D branch, all of `make_insert`,
`_store_estimation_nwb`, `fetch1_dataframe` and `_store_pose_nwb` never
execute: every `PoseV2` row elsewhere in the suite is a direct
`insert1(..., allow_direct_insert=True)`. Review item 13 is that gap, and
items 1, 2 and 8 all lived in the lines it leaves dark.

`task_mode="load"` reaches all of it without DeepLabCut installed. Inference
is skipped, and the DLC output it would have written is planted instead, so
these tests run in CI rather than skipping.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

N_BODYPARTS = ("greenLED", "redLED_C")
SCORER = "DLC_resnet50_mainpath"


def _plant_dlc_h5(output_dir, video_stem, scorer, n_frames, green_x=110.0):
    """Write a DLC-shaped h5 with a stationary two-LED track.

    redLED_C trails greenLED along +x by 20 px, so ``two_pt_orientation`` is
    0 rad and the centroid sits 10 px behind greenLED. Nothing moves, so
    speed is 0 for every frame.

    Returns
    -------
    pandas.DataFrame
        The frame as written, for comparison against what reads back.
    """
    columns = pd.MultiIndex.from_product(
        [[scorer], list(N_BODYPARTS), ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    planted = pd.DataFrame(0.0, index=range(n_frames), columns=columns)
    planted[(scorer, "greenLED", "x")] = green_x
    planted[(scorer, "greenLED", "y")] = 50.0
    planted[(scorer, "redLED_C", "x")] = green_x - 20.0
    planted[(scorer, "redLED_C", "y")] = 50.0
    for bodypart in N_BODYPARTS:
        planted[(scorer, bodypart, "likelihood")] = 0.99

    planted.to_hdf(
        str(output_dir / f"{video_stem}{scorer}.h5"),
        key="df_with_missing",
        mode="w",
    )
    return planted


@pytest.fixture
def planted_dlc_output(
    pv2_estim,
    pv2_train,
    pv2_video,
    stub_model,
    video_keys,
    make_vid_group,
    tmp_path,
):
    """A populated `PoseEstim` row read from a planted DLC h5.

    The group holds the real mini-session video, so `_fetch_video_timestamps`
    reads genuine session-clock timestamps out of its NWB rather than falling
    back to a frame count. The planted track is sized to those timestamps:
    `_store_estimation_nwb` pairs one pose row with each of them.

    Returns
    -------
    dict
        The `PoseEstim` key, the planted frame, and the timestamps it was
        built against.
    """
    from spyglass.common import VideoFile

    vid_group_id = make_vid_group("pv2_main_path_grp", video_keys[:1])
    estim = pv2_estim.PoseEstim()

    timestamps = estim._fetch_video_timestamps({"vid_group_id": vid_group_id})
    n_frames = len(timestamps)

    video_stem = Path((VideoFile & video_keys[0]).fetch1("path")).stem
    output_dir = tmp_path / "dlc_out"
    output_dir.mkdir()
    planted = _plant_dlc_h5(output_dir, video_stem, SCORER, n_frames)

    # PoseEstimParams is a dj.Lookup whose contents hold "default".
    sel = {
        "model_id": stub_model["model_id"],
        "vid_group_id": vid_group_id,
        "pose_estim_params_id": "default",
    }
    pv2_estim.PoseEstimSelection().insert1(
        {**sel, "task_mode": "load", "output_dir": str(output_dir)}
    )

    estim.populate(sel, reserve_jobs=False)

    yield {
        "key": sel,
        "planted": planted,
        "timestamps": timestamps,
        "n_frames": n_frames,
    }

    (pv2_estim.PoseEstimSelection() & sel).super_delete(
        warn=False, safemode=False
    )


class TestLoadModePopulate:
    """`PoseEstim.populate` in load mode, start to finish."""

    def test_the_row_is_written(self, pv2_estim, planted_dlc_output):
        """`make_insert` ran and left a row with a real analysis file."""
        row = (pv2_estim.PoseEstim & planted_dlc_output["key"]).fetch1()

        assert row["analysis_file_name"].endswith(".nwb")

    def test_the_planted_track_reads_back(self, pv2_estim, planted_dlc_output):
        """Through NWB and out again: the values survive the round trip."""
        df = (
            pv2_estim.PoseEstim & planted_dlc_output["key"]
        ).fetch1_dataframe()

        assert len(df) == planted_dlc_output["n_frames"]
        assert set(df.columns.get_level_values("bodyparts")) == set(N_BODYPARTS)
        np.testing.assert_allclose(
            df.xs(
                ("greenLED", "likelihood"),
                level=("bodyparts", "coords"),
                axis=1,
            )
            .to_numpy()
            .ravel(),
            0.99,
            rtol=1e-6,
        )

    def test_the_index_is_the_session_clock(
        self, pv2_estim, planted_dlc_output
    ):
        """Not 0..n. A frame-index time base misreads every derived rate."""
        df = (
            pv2_estim.PoseEstim & planted_dlc_output["key"]
        ).fetch1_dataframe()

        np.testing.assert_allclose(
            df.index.to_numpy(), planted_dlc_output["timestamps"]
        )
        assert df.index.to_numpy()[0] > 1.0

    def test_the_stored_scale_matches_the_camera(
        self, pv2_estim, planted_dlc_output
    ):
        """Pixels are converted with the camera's own meters_per_pixel."""
        estim = pv2_estim.PoseEstim & planted_dlc_output["key"]
        meters_per_pixel = pv2_estim.PoseEstim._fetch_meters_per_pixel(
            planted_dlc_output["key"]
        )
        df = estim.fetch1_dataframe()
        stored_x = (
            df.xs(("greenLED", "x"), level=("bodyparts", "coords"), axis=1)
            .to_numpy()
            .ravel()
        )

        # The test camera records 0.001 m/px, so 110 px is 11 cm.
        assert meters_per_pixel == 0.001
        assert estim.coordinate_unit() == "cm"
        np.testing.assert_allclose(stored_x, 11.0)


@pytest.fixture
def populated_pose_v2(pv2_estim, planted_dlc_output):
    """`PoseV2.populate` run on the load-mode `PoseEstim` row.

    This is the call review item 13 found nothing makes: `make_compute`'s
    pass through `compute_pose_outputs` and `make_insert`'s NWB write were
    covered only against mocks.

    Returns
    -------
    dict
        The `PoseV2` primary key.
    """
    from spyglass.position import PositionOutput

    pv2_estim.PoseParams().insert_default(skip_duplicates=True)
    key = {**planted_dlc_output["key"], "pose_params_id": "default"}
    pv2_estim.PoseSelection().insert1(key)
    pv2_estim.PoseV2().populate(key, reserve_jobs=False)

    yield key

    # Delete the merge master first. `make_insert` calls
    # `PositionOutput._merge_insert`, so a `position_output` row and its
    # `position_output__pose_v2` part now exist, and every upstream finalizer
    # -- `planted_dlc_output`, `make_vid_group`, `training_group`,
    # `two_sessions` -- cascades *into* that part. DataJoint cancels a
    # transaction that reaches a part before its master (issue #151), so all
    # four rolled back together and the synthetic sessions outlived their
    # fixture. Removing the master here cascades to its own part, which is
    # allowed, and leaves the upstream cascades nothing to trip on.
    merge_keys = (PositionOutput.PoseV2 & key).fetch("KEY")
    if len(merge_keys):
        (PositionOutput & merge_keys).super_delete(warn=False, safemode=False)


class TestPoseV2Populate:
    """The derived pipeline, run for real rather than mocked."""

    def test_a_row_is_produced(self, pv2_estim, populated_pose_v2):
        row = (pv2_estim.PoseV2 & populated_pose_v2).fetch1()

        assert row["analysis_file_name"].endswith(".nwb")
        for object_id in (
            "orient_object_id",
            "centroid_object_id",
            "velocity_object_id",
        ):
            assert row[object_id], f"{object_id} was not stored"

    def test_the_dataframe_carries_every_output(
        self, pv2_estim, populated_pose_v2, planted_dlc_output
    ):
        df = (pv2_estim.PoseV2 & populated_pose_v2).fetch1_dataframe()

        assert set(df.columns) >= {
            "position_x",
            "position_y",
            "orientation",
            "velocity_x",
            "velocity_y",
            "speed",
        }
        assert len(df) == planted_dlc_output["n_frames"]

    def test_a_still_animal_has_no_speed(self, pv2_estim, populated_pose_v2):
        """The planted track never moves, so speed is 0 throughout."""
        df = (pv2_estim.PoseV2 & populated_pose_v2).fetch1_dataframe()

        np.testing.assert_allclose(df["speed"].to_numpy(), 0.0, atol=1e-9)

    def test_the_orientation_is_the_led_axis(
        self, pv2_estim, populated_pose_v2
    ):
        """greenLED sits at +x from redLED_C, so the angle is 0 rad."""
        df = (pv2_estim.PoseV2 & populated_pose_v2).fetch1_dataframe()

        np.testing.assert_allclose(df["orientation"].to_numpy(), 0.0, atol=1e-9)

    def test_the_centroid_is_between_the_leds(
        self, pv2_estim, populated_pose_v2
    ):
        """Midway between 90 and 110 px, which is 10 cm at 0.001 m/px."""
        df = (pv2_estim.PoseV2 & populated_pose_v2).fetch1_dataframe()

        np.testing.assert_allclose(df["position_x"].to_numpy(), 10.0, rtol=1e-6)
        np.testing.assert_allclose(df["position_y"].to_numpy(), 5.0, rtol=1e-6)

    def test_populate_reaches_the_merge_table(self, populated_pose_v2):
        """`make_insert` calls `_merge_insert`; elsewhere that is mocked."""
        from spyglass.position import PositionOutput

        assert len(PositionOutput.PoseV2 & populated_pose_v2) == 1

    def test_the_merge_table_hands_back_the_v1_layout(self, populated_pose_v2):
        """Closes the loop on the merge-layout fix, against a real row."""
        from spyglass.position import PositionOutput

        merge_key = (PositionOutput.PoseV2 & populated_pose_v2).fetch1("KEY")

        df = (PositionOutput & merge_key).fetch_pose_dataframe()

        assert df.columns.nlevels == 2
        assert set(df.columns.get_level_values(0).unique()) == set(N_BODYPARTS)
        assert list(df["greenLED"].columns) == [
            "video_frame_ind",
            "x",
            "y",
            "likelihood",
        ]


class TestWhatTheStoredFileHolds:
    """The analysis NWB written by `make_insert`, read back as ndx-pose."""

    def test_original_videos_hold_the_video_path(
        self, pv2_estim, planted_dlc_output, video_keys
    ):
        """ndx-pose defines the field as paths.

        It held the text of a `VidFileGroup.File` key, which no reader of the
        file can resolve back to a video.
        """
        from pynwb import NWBHDF5IO

        from spyglass.common import AnalysisNwbfile, VideoFile

        expected = (VideoFile & video_keys[0]).fetch1("path")
        row = (pv2_estim.PoseEstim & planted_dlc_output["key"]).fetch1()
        path = AnalysisNwbfile().get_abs_path(row["analysis_file_name"])

        with NWBHDF5IO(path, mode="r", load_namespaces=True) as io:
            pose = io.read().processing["behavior"]["PoseEstimation"]
            stored = [str(v) for v in pose.original_videos]

        assert stored == [expected]


class TestAMismatchLeavesNothingBehind:
    """A pose frame shorter than the video's timestamps."""

    def test_the_analysis_file_is_never_created(
        self,
        pv2_estim,
        pv2_train,
        pv2_video,
        stub_model,
        video_keys,
        make_vid_group,
        tmp_path,
    ):
        """The length check ran after `AnalysisNwbfile().create`.

        `make_insert`'s transaction rolls the row back, but not the file the
        create already wrote, so a mismatch left an analysis file on disk
        that nothing points at.
        """
        from spyglass.common import VideoFile
        from spyglass.settings import analysis_dir

        vid_group_id = make_vid_group("pv2_short_track_grp", video_keys[:1])
        estim = pv2_estim.PoseEstim()
        timestamps = estim._fetch_video_timestamps(
            {"vid_group_id": vid_group_id}
        )
        video_stem = Path((VideoFile & video_keys[0]).fetch1("path")).stem
        output_dir = tmp_path / "short_out"
        output_dir.mkdir()
        _plant_dlc_h5(output_dir, video_stem, SCORER, len(timestamps) - 5)

        sel = {
            "model_id": stub_model["model_id"],
            "vid_group_id": vid_group_id,
            "pose_estim_params_id": "default",
        }
        pv2_estim.PoseEstimSelection().insert1(
            {**sel, "task_mode": "load", "output_dir": str(output_dir)}
        )
        before = set(Path(analysis_dir).rglob("*.nwb"))

        try:
            with pytest.raises(ValueError, match="does not match pose"):
                estim.populate(sel, reserve_jobs=False)

            after = set(Path(analysis_dir).rglob("*.nwb"))

            assert not (pv2_estim.PoseEstim & sel)
            assert after - before == set()
        finally:
            (pv2_estim.PoseEstimSelection() & sel).super_delete(
                warn=False, safemode=False
            )
