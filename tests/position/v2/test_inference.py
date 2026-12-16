"""Tests for video inference with trained models."""

from pathlib import Path

import numpy as np
import pytest


class TestModelInference:
    """Test Model.run_inference() method for DLC models.

    Note: These tests verify error handling. Actual DLC inference requires
    a real DLC config.yaml and trained model, which can't be mocked easily.
    """

    def test_run_inference_basic(
        self,
        model,
        dlc_project_config,
        dlc_bootstrapped_session,
        mock_video_file,
        skip_if_no_dlc,
    ):
        """run_inference dispatches DLC inference and returns the output path.

        ``analyze_videos`` is patched: its real behavior needs a trained
        shuffle this fake project lacks (and which only exists once a live
        training test has run), so a real call is order-dependent. Mocking it
        keeps the test deterministic and focused on the spyglass wiring. Tool
        dispatch, path handling, and output resolution.
        """
        from unittest.mock import patch

        model_key = model.load(model_path=str(dlc_project_config))

        def _fake_analyze(**kwargs):
            video = Path(kwargs["videos"][0])
            dest = Path(kwargs.get("destfolder") or video.parent)
            (dest / f"{video.stem}DLC_test.h5").write_text("mock output")

        with patch("deeplabcut.analyze_videos", side_effect=_fake_analyze):
            output = model.run_inference(
                model_key, video_path=str(mock_video_file)
            )

        assert output, "run_inference returned no output path"
        assert Path(output).exists(), f"Reported output missing: {output}"

    def test_run_inference_with_options(
        self,
        model,
        dlc_project_config,
        dlc_bootstrapped_session,
        mock_video_file,
        skip_if_no_dlc,
    ):
        """run_inference forwards save_as_csv/destfolder to DLC analyze_videos."""
        from unittest.mock import patch

        model_key = model.load(model_path=str(dlc_project_config))
        destfolder = mock_video_file.parent
        captured = {}

        def _fake_analyze(**kwargs):
            captured.update(kwargs)
            video = Path(kwargs["videos"][0])
            dest = Path(kwargs.get("destfolder") or video.parent)
            (dest / f"{video.stem}DLC_test.h5").write_text("mock output")

        with patch("deeplabcut.analyze_videos", side_effect=_fake_analyze):
            output = model.run_inference(
                model_key,
                video_path=str(mock_video_file),
                save_as_csv=True,
                destfolder=str(destfolder),
            )

        assert output, "run_inference returned no output path"
        assert Path(output).exists(), f"Reported output missing: {output}"
        # Options are forwarded to DLC's analyze_videos.
        assert captured.get("save_as_csv") is True
        assert Path(captured.get("destfolder")) == destfolder

    def test_run_inference_cuda_unpickling_error_hint(
        self,
        model,
        dlc_project_config,
        dlc_bootstrapped_session,
        mock_video_file,
        skip_if_no_dlc,
        caplog,
    ):
        """A CUDA-related UnpicklingError propagates with an actionable hint.

        torch's ``weights_only`` unpickler wraps any snapshot-load failure
        (including a low-level "device busy/unavailable" CUDA driver error)
        in a generic ``pickle.UnpicklingError``. run_dlc_inference must not
        swallow or reclassify it, but should log an actionable hint pointing
        at GPU contention rather than a corrupt/untrusted file.
        """
        import logging
        import pickle
        from unittest.mock import patch

        model_key = model.load(model_path=str(dlc_project_config))

        def _fake_analyze(**kwargs):
            raise pickle.UnpicklingError(
                "Weights only load failed... WeightsUnpickler error: CUDA "
                "error: CUDA-capable device(s) is/are busy or unavailable"
            )

        with (
            # spyglass's own logger has its level pinned to INFO (see
            # spyglass.utils.logging), which filters out the .debug() calls
            # _err_msg uses in test mode before caplog's root-level setting
            # ever sees them. Override this specific logger by name.
            caplog.at_level(logging.DEBUG, logger="spyglass"),
            patch("deeplabcut.analyze_videos", side_effect=_fake_analyze),
            pytest.raises(pickle.UnpicklingError),
        ):
            model.run_inference(model_key, video_path=str(mock_video_file))

        assert any(
            "GPU availability problem" in rec.message for rec in caplog.records
        ), "Expected an actionable GPU-contention hint in the logs"

    def test_run_inference_invalid_model(
        self,
        model,
        mock_video_file,
    ):
        """Test error when model doesn't exist."""
        with pytest.raises(ValueError, match="Model not found"):
            model.run_inference(
                {"model_id": "nonexistent"},
                video_path=str(mock_video_file),
            )

    def test_run_inference_invalid_video(
        self,
        model,
        skip_if_no_dlc,
        dlc_project_config,
        dlc_bootstrapped_session,
    ):
        """Test error when video doesn't exist."""
        model_key = model.load(model_path=str(dlc_project_config))

        with pytest.raises((FileNotFoundError, ValueError)):
            model.run_inference(
                model_key,
                video_path="/nonexistent/video.avi",
            )


class TestCheckGpuAvailable:
    """check_gpu_available: the non-cuda guard short-circuits before
    touching torch at all (see issue #1676).

    Lives alongside PoseInferenceRunner in nwb_io.py (DLC 3.x/PyTorch is
    the only V2 backend), not in the tool-agnostic position/utils/ package
    since a bare torch.cuda.is_available() check does not describe a
    V1/TensorFlow caller.

    The torch.cuda-touching branch itself is marked ``# pragma: no cover``
    in source and deliberately untested here: CI never has a GPU, and
    mocking ``torch.cuda.is_available()`` to assert an ``if not X: raise``
    fires is mock theatre: it tests Python's control flow, not the
    function's logic. What is worth asserting is the branching decision:
    a non-CUDA device never reaches that code at all.
    """

    @pytest.fixture(autouse=True)
    def fn(self):
        from spyglass.position.v2.utils.nwb_io import check_gpu_available

        self.fn = check_gpu_available

    @pytest.mark.parametrize("device", [None, "cpu"])
    def test_non_cuda_device_is_noop(self, device, monkeypatch):
        """Non-CUDA (or absent) device requests never touch torch.cuda.

        The fake goes into ``sys.modules`` rather than patching
        ``torch.cuda.is_available`` by name: that form imports torch to
        resolve the target, so a test asserting torch is never reached
        would need torch to load.
        """
        import sys
        from unittest.mock import MagicMock

        fake_torch = MagicMock()
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        self.fn(device)

        fake_torch.cuda.is_available.assert_not_called()


class _FakeCap:
    """Minimal stand-in for ``cv2.VideoCapture``."""

    def __init__(self, opened=True, count=10):
        self._opened = opened
        self._count = count

    def isOpened(self):
        return self._opened

    def get(self, prop):  # cv2.CAP_PROP_FRAME_COUNT
        return self._count

    def release(self):
        pass


class TestFrameCountValidation:
    """Inference safety net for videos DLC cannot count frames for.

    OpenCV returns a non-positive ``CAP_PROP_FRAME_COUNT`` for videos whose
    metadata it cannot read; DLC then crashes deep inside ``tqdm(video)``
    with ``ValueError: __len__() should return >= 0``. Raw elementary
    streams (.h264/.h265/.hevc) are converted upstream by the shared
    ``general.ensure_mp4``; this residual check turns the opaque crash into
    an actionable error for *container* videos with unreadable metadata.
    These fake ``cv2.VideoCapture`` so they need neither DLC nor a real
    unreadable video, and run under ``--no-pose``.
    """

    def _patch_cap(self, monkeypatch, opened=True, count=10):
        import cv2

        monkeypatch.setattr(
            cv2,
            "VideoCapture",
            lambda *a, **k: _FakeCap(opened=opened, count=count),
        )

    def test_reported_frame_count(self, monkeypatch):
        """dlc_reported_frame_count returns the OpenCV metadata count."""
        from spyglass.position.utils.general import dlc_reported_frame_count

        self._patch_cap(monkeypatch, count=42)
        assert dlc_reported_frame_count("any.mp4") == 42

    def test_reported_frame_count_unopenable(self, monkeypatch):
        """None is returned when OpenCV cannot open the video."""
        from spyglass.position.utils.general import dlc_reported_frame_count

        self._patch_cap(monkeypatch, opened=False)
        assert dlc_reported_frame_count("any.mp4") is None

    def test_valid_count_passes(self, monkeypatch):
        """A positive frame count passes validation silently."""
        from spyglass.position.v2.utils import nwb_io

        self._patch_cap(monkeypatch, count=10)
        # Should not raise.
        nwb_io.PoseInferenceRunner()._assert_countable_videos(["good.mp4"])

    def test_negative_count_raises_actionable(self, monkeypatch):
        """A non-positive frame count raises a clear, actionable error."""
        from spyglass.position.v2.utils import nwb_io

        self._patch_cap(monkeypatch, count=-1)
        with pytest.raises(ValueError, match=r"__len__.*>= 0"):
            nwb_io.PoseInferenceRunner()._assert_countable_videos(["bad.mp4"])

    def test_unopenable_raises_actionable(self, monkeypatch):
        """An unopenable video raises the actionable error."""
        from spyglass.position.v2.utils import nwb_io

        self._patch_cap(monkeypatch, opened=False)
        with pytest.raises(ValueError, match="Re-encode"):
            nwb_io.PoseInferenceRunner()._assert_countable_videos(["bad.mp4"])


class TestPoseEstimPopulation:
    """Test PoseEstim.populate() and related methods."""

    def test_load_dlc_output_to_nwb(
        self,
        position_v2,
        mock_dlc_inference_output,
        mock_nwb_file_for_parent,
    ):
        """Test converting DLC h5 output to ndx-pose NWB format."""
        PoseEstim = position_v2.estim.PoseEstim

        # Load DLC output into NWB
        nwb_path = PoseEstim.load_dlc_output(
            dlc_output_path=str(mock_dlc_inference_output["h5"]),
            nwb_file_name=mock_nwb_file_for_parent.name,
        )

        # Verify NWB file was created/updated
        assert Path(nwb_path).exists()

        # Verify ndx-pose data is present
        import ndx_pose
        from pynwb import NWBHDF5IO

        with NWBHDF5IO(str(nwb_path), mode="r") as io:
            nwbfile = io.read()
            assert "behavior" in nwbfile.processing

            behavior_module = nwbfile.processing["behavior"]
            pose_estimations = {
                name: obj
                for name, obj in behavior_module.data_interfaces.items()
                if isinstance(obj, ndx_pose.PoseEstimation)
            }

            # load_dlc_output creates exactly one PoseEstimation object.
            assert len(pose_estimations) == 1

    def test_a_second_load_joins_the_one_skeletons_container(
        self,
        position_v2,
        mock_dlc_inference_output,
        mock_nwb_file_for_parent,
    ):
        """ndx-pose keeps every skeleton in one ``Skeletons`` container.

        Its ``skeletons`` is an hdmf ``LabelledDict``, which has no
        ``append``, so a second load into the same file raised
        ``AttributeError`` instead of adding the skeleton.
        """
        from pynwb import NWBHDF5IO

        PoseEstim = position_v2.estim.PoseEstim

        nwb_path = PoseEstim.load_dlc_output(
            dlc_output_path=str(mock_dlc_inference_output["h5"]),
            nwb_file_name=mock_nwb_file_for_parent.name,
            pose_estimation_name="FirstPose",
        )
        PoseEstim.load_dlc_output(
            dlc_output_path=str(mock_dlc_inference_output["h5"]),
            nwb_file_name=mock_nwb_file_for_parent.name,
            pose_estimation_name="SecondPose",
        )

        with NWBHDF5IO(str(nwb_path), mode="r", load_namespaces=True) as io:
            behavior = io.read().processing["behavior"]

            assert set(behavior["Skeletons"].skeletons) == {
                "FirstPose_skeleton",
                "SecondPose_skeleton",
            }

    def test_pose_estim_insert(
        self,
        position_v2,
        model,
        skip_if_no_dlc,
        dlc_project_config,
        dlc_bootstrapped_session,
        mini_restr,
    ):
        """Test insert1 with a properly registered analysis_file_name.

        Uses the minirec session NWB (registered by mini_insert, valid pynwb)
        to create an AnalysisNwbfile entry, then calls insert1 with that key.
        The DLC-bootstrapped VidFileGroup satisfies the FK chain.
        """
        from spyglass.common import AnalysisNwbfile, Nwbfile

        PoseEstim = position_v2.estim.PoseEstim
        PoseEstimSelection = position_v2.estim.PoseEstimSelection
        VidFileGroup = position_v2.video.VidFileGroup

        model_key = model.load(model_path=str(dlc_project_config))

        # Link VidFileGroup to the bootstrapped VideoFile entries.
        vid_group_key = VidFileGroup.create_from_dlc_config(
            str(dlc_project_config)
        )

        # Use the minirec session NWB (already a valid pynwb file) as the
        # parent for AnalysisNwbfile.create(), which avoids the 0-byte
        # bootstrap NWB whose checksum is already tracked by DataJoint.
        mini_nwb = (Nwbfile & mini_restr).fetch1("nwb_file_name")
        analysis_file_name = AnalysisNwbfile().create(mini_nwb)
        AnalysisNwbfile().add(mini_nwb, analysis_file_name)

        # Set up PoseEstimSelection so insert1 can reference it.
        selection_key = {
            "model_id": model_key["model_id"],
            "vid_group_id": vid_group_key["vid_group_id"],
            "pose_estim_params_id": "default",
        }
        PoseEstimSelection().insert1(
            {**selection_key, "task_mode": "load", "output_dir": ""},
            skip_duplicates=True,
        )

        # Insert with a proper analysis_file_name: the primary goal.
        estim_key = {**selection_key, "analysis_file_name": analysis_file_name}
        PoseEstim().insert1(estim_key)

        try:
            assert len(PoseEstim() & selection_key) == 1
        finally:
            # `model_id` and `vid_group_id` both derive from the
            # session-scoped `dlc_project_config`, so this key is the one
            # `test_restriction_and_keys_create_tasks` queues later in the
            # same file. Left behind, its `task_mode='load'` trips that
            # test's divergence guard against the 'trigger' it asks for.
            (PoseEstimSelection() & selection_key).super_delete(
                warn=False, safemode=False
            )

    def test_pose_estim_fetch_dataframe(
        self,
        position_v2,
        model,
        mock_ndx_pose_nwb_file,
        mock_dlc_inference_output,
        mock_nwb_file_for_parent,
    ):
        """Test fetching pose data as DataFrame.

        Note: This test verifies the dataframe fetch logic by reading directly
        from the NWB file, without full AnalysisNwbfile registration.
        The E2E test (test_e2e_dlc_inference) covers the complete workflow.
        """
        PoseEstim = position_v2.estim.PoseEstim

        # Load DLC output into NWB
        nwb_path = PoseEstim.load_dlc_output(
            dlc_output_path=str(mock_dlc_inference_output["h5"]),
            nwb_file_name=mock_nwb_file_for_parent.name,
        )

        # Verify NWB contains pose data by reading directly
        import ndx_pose
        from pynwb import NWBHDF5IO

        with NWBHDF5IO(str(nwb_path), mode="r") as io:
            nwbfile = io.read()
            assert "behavior" in nwbfile.processing

            behavior_module = nwbfile.processing["behavior"]
            pose_estimations = {
                name: obj
                for name, obj in behavior_module.data_interfaces.items()
                if isinstance(obj, ndx_pose.PoseEstimation)
            }

            # load_dlc_output creates exactly one PoseEstimation object.
            assert len(pose_estimations) == 1
            pose_estimation = list(pose_estimations.values())[0]

            # Bodyparts and coordinates must read back: the mock output
            # has 4 bodyparts, so one series per bodypart.
            assert len(pose_estimation.pose_estimation_series) == 4
            # pose_estimation_series is a dict-like object
            series_list = list(pose_estimation.pose_estimation_series.values())
            assert len(series_list) == 4
            series = series_list[0]
            assert series.data.shape[0] == 10  # 10 frames
            assert series.data.shape[1] == 2  # x, y coords
            assert len(series.confidence[:]) == 10  # confidence for each frame


class TestLoadFromNWB:
    """Test PoseEstim.load_from_nwb() for existing ndx-pose files."""

    def test_load_from_nwb_basic(
        self,
        position_v2,
        mock_dlc_inference_output,
        mock_nwb_file_for_parent,
    ):
        """Test loading pose data from existing ndx-pose NWB file."""
        PoseEstim = position_v2.estim.PoseEstim

        # First create an NWB file with pose data
        nwb_path = PoseEstim.load_dlc_output(
            dlc_output_path=str(mock_dlc_inference_output["h5"]),
            nwb_file_name=mock_nwb_file_for_parent.name,
        )

        # Now load metadata from that NWB file
        metadata = PoseEstim.load_from_nwb(nwb_path)

        # Verify metadata
        assert metadata["nwb_file_path"] == nwb_path
        assert metadata["pose_estimation_name"] == "PoseEstimation"
        # The mock DLC output declares these 4 bodyparts and this scorer.
        assert sorted(metadata["bodyparts"]) == [
            "bodypart1",
            "bodypart2",
            "bodypart3",
            "objectA",
        ]
        assert metadata["n_frames"] == 10
        assert metadata["scorer"] == "DLC_resnet50_TESTSep8shuffle1_6"
        assert metadata["source_software"] == "DeepLabCut"

    def test_load_from_nwb_file_not_found(self, position_v2):
        """Test error when NWB file doesn't exist."""
        PoseEstim = position_v2.estim.PoseEstim

        with pytest.raises(FileNotFoundError):
            PoseEstim.load_from_nwb("/nonexistent/file.nwb")

    def test_load_from_nwb_no_behavior_module(
        self, position_v2, mock_nwb_file_for_parent
    ):
        """Test error when NWB file lacks behavior module."""
        PoseEstim = position_v2.estim.PoseEstim

        # mock_nwb_file_for_parent doesn't have pose data yet
        with pytest.raises(ValueError, match="No behavior module"):
            PoseEstim.load_from_nwb(mock_nwb_file_for_parent)

    def test_load_from_nwb_specific_pose_estimation(
        self,
        position_v2,
        mock_dlc_inference_output,
        mock_nwb_file_for_parent,
    ):
        """Test loading specific PoseEstimation by name."""
        PoseEstim = position_v2.estim.PoseEstim

        # Create NWB file with pose data
        nwb_path = PoseEstim.load_dlc_output(
            dlc_output_path=str(mock_dlc_inference_output["h5"]),
            nwb_file_name=mock_nwb_file_for_parent.name,
            pose_estimation_name="MyPoseEstimation",
        )

        # Load by name
        metadata = PoseEstim.load_from_nwb(
            nwb_path, pose_estimation_name="MyPoseEstimation"
        )

        assert metadata["pose_estimation_name"] == "MyPoseEstimation"

    def test_load_from_nwb_wrong_pose_estimation_name(
        self,
        position_v2,
        mock_dlc_inference_output,
        mock_nwb_file_for_parent,
    ):
        """Test error when specified PoseEstimation doesn't exist."""
        PoseEstim = position_v2.estim.PoseEstim

        # Create NWB file with pose data
        nwb_path = PoseEstim.load_dlc_output(
            dlc_output_path=str(mock_dlc_inference_output["h5"]),
            nwb_file_name=mock_nwb_file_for_parent.name,
        )

        # Try to load non-existent PoseEstimation
        with pytest.raises(ValueError, match="not found in NWB"):
            PoseEstim.load_from_nwb(
                nwb_path, pose_estimation_name="NonExistent"
            )


class TestEndToEndInference:
    """Test complete end-to-end inference workflow via populate() in load mode."""

    def test_e2e_dlc_inference(
        self,
        position_v2,
        model,
        skip_if_no_dlc,
        dlc_project_config,
        dlc_bootstrapped_session,
        mock_dlc_inference_output,
        mini_restr,
    ):
        """Test workflow: import model -> populate(load mode) -> verify entry.

        Uses a pre-computed DLC h5 as the output_dir source.
        - VidFileGroup.get_nwb_file is patched to return minirec (valid pynwb)
          so AnalysisNwbfile.create() can open it.
        - _fetch_meters_per_pixel is patched since the test VideoFile NWB lacks
          real CameraDevice metadata.
        """
        from unittest.mock import patch

        from spyglass.common import Nwbfile

        PoseEstim = position_v2.estim.PoseEstim
        PoseEstimSelection = position_v2.estim.PoseEstimSelection
        VidFileGroup = position_v2.video.VidFileGroup

        # Step 1: Import model.
        model_key = model.load(model_path=str(dlc_project_config))

        # Step 2: Link VidFileGroup to bootstrapped VideoFile entries.
        vid_group_key = VidFileGroup.create_from_dlc_config(
            str(dlc_project_config)
        )

        # Step 3: Register PoseEstimSelection in load mode.
        h5_dir = str(mock_dlc_inference_output["h5"].parent)
        selection_key = {
            "model_id": model_key["model_id"],
            "vid_group_id": vid_group_key["vid_group_id"],
            "pose_estim_params_id": "default",
        }
        PoseEstimSelection().insert1(
            {**selection_key, "task_mode": "load", "output_dir": h5_dir},
            skip_duplicates=True,
        )

        # Step 4: populate() → make() → NWB creation + insert.
        # Redirect the NWB parent to minirec (valid pynwb, already in Nwbfile)
        # so AnalysisNwbfile.create() can open it.
        mini_nwb = (Nwbfile & mini_restr).fetch1("nwb_file_name")
        n_pose = len(mock_dlc_inference_output["dataframe"])
        with (
            patch.object(
                VidFileGroup,
                "get_nwb_file",
                return_value={"nwb_file_name": mini_nwb},
            ),
            patch.object(
                PoseEstim, "_fetch_meters_per_pixel", return_value=1.0
            ),
            # The mock DLC output has n_pose frames, but the patched minirec
            # video carries a different timestamp count; align them so the
            # load-mode timestamp/pose-length guard in make() is satisfied.
            patch.object(
                PoseEstim,
                "_fetch_video_timestamps",
                return_value=np.arange(n_pose) / 30.0,
            ),
        ):
            PoseEstim().populate(selection_key)

        try:
            assert len(PoseEstim() & selection_key) == 1
        finally:
            # Same key as `test_pose_estim_insert` and the one
            # `test_restriction_and_keys_create_tasks` queues with 'trigger':
            # `model_id` and `vid_group_id` both come from the session-scoped
            # `dlc_project_config`. Leaving the row trips that test's
            # divergence guard.
            (PoseEstimSelection() & selection_key).super_delete(
                warn=False, safemode=False
            )


class TestFetchVideoTimestamps:
    """PoseEstim._fetch_video_timestamps: NWB lookup + video-file fallback
    (see issue #1676). Two bugs fixed here:

    1. The NWB lookup's exception was silently swallowed (``ts = None``
       with no logging), so a real failure (e.g. an NFS/HDF5 file-lock
       hiccup) was indistinguishable from "no NWB data, fall back as
       expected": both fell through to the same generic error. A read
       error now propagates instead; only a synthetic NWB object id falls
       back, and it says so in the log.
    2. The video-file fallback read frame count from the *raw* registered
       ``VideoFile.path`` (e.g. a ``.h264`` elementary stream) instead of
       the already-converted mp4. OpenCV cannot read a frame count from
       a raw H.264 stream (it returns a nonsensical negative value rather
       than raising), so the fallback silently failed too.
    """

    KEY = {"vid_group_id": "vg1"}
    VF_KEY = {
        "vid_group_id": "vg1",
        "nwb_file_name": "n.nwb",
        "epoch": 1,
        "video_file_num": 1,
    }

    def _patch_vf_keys(self, estim_mod):
        estim_mod.VidFileGroup.File.__and__.return_value.fetch.return_value = [
            self.VF_KEY
        ]

    def test_nwb_lookup_success_returns_timestamps(self):
        """The common path: NWB lookup succeeds, fallback never runs."""
        from unittest.mock import MagicMock, patch

        from spyglass.position.v2 import estim as estim_mod

        with patch.multiple(
            estim_mod, VidFileGroup=MagicMock(), VideoFile=MagicMock()
        ):
            self._patch_vf_keys(estim_mod)
            fake_video_file = MagicMock()
            fake_video_file.timestamps = [1.0, 2.0, 3.0]
            estim_mod.VideoFile.__and__.return_value.fetch_nwb.return_value = [
                {"video_file": fake_video_file}
            ]
            result = estim_mod.PoseEstim._fetch_video_timestamps(self.KEY)

        np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])

    def test_synthetic_object_id_is_logged_before_the_fallback(self, caplog):
        """The fallback says which lookup failure sent it to the video."""
        import logging
        from unittest.mock import MagicMock, patch

        from spyglass.position.v2 import estim as estim_mod

        with patch.multiple(
            estim_mod, VidFileGroup=MagicMock(), VideoFile=MagicMock()
        ):
            self._patch_vf_keys(estim_mod)
            estim_mod.VideoFile.__and__.return_value.fetch_nwb.side_effect = (
                KeyError("no object with id 'synthetic-0001'")
            )
            estim_mod.VideoFile.__and__.return_value.fetch1.return_value = (
                "/tmp/raw.h264"
            )
            with (
                patch(
                    "spyglass.position.utils.general.ensure_mp4",
                    return_value=["/tmp/converted.mp4"],
                ),
                patch("cv2.VideoCapture") as mock_cap,
                # spyglass's logger is pinned to INFO; _err_msg/_warn_msg use
                # .debug() in test mode, which INFO would filter before
                # caplog's root-level setting ever sees it.
                caplog.at_level(logging.DEBUG, logger="spyglass"),
            ):
                mock_cap.return_value.get.side_effect = [30.0, 10]
                estim_mod.PoseEstim._fetch_video_timestamps(self.KEY)

        assert any(
            "NWB timestamp lookup failed" in r.message
            and "synthetic-0001" in r.message
            for r in caplog.records
        ), "Expected the fallback to log the lookup failure that caused it"

    def test_fallback_uses_converted_mp4_not_raw_source(self):
        """The video-file fallback counts frames on the converted mp4."""
        from unittest.mock import MagicMock, patch

        from spyglass.position.v2 import estim as estim_mod

        with patch.multiple(
            estim_mod, VidFileGroup=MagicMock(), VideoFile=MagicMock()
        ):
            self._patch_vf_keys(estim_mod)
            estim_mod.VideoFile.__and__.return_value.fetch_nwb.side_effect = (
                KeyError("video_file")
            )
            estim_mod.VideoFile.__and__.return_value.fetch1.return_value = (
                "/tmp/raw.h264"
            )
            with (
                patch(
                    "spyglass.position.utils.general.ensure_mp4",
                    return_value=["/tmp/converted.mp4"],
                ) as mock_ensure_mp4,
                patch("cv2.VideoCapture") as mock_cap,
            ):
                mock_cap.return_value.get.side_effect = [30.0, 10]
                result = estim_mod.PoseEstim._fetch_video_timestamps(self.KEY)

        mock_ensure_mp4.assert_called_once()
        assert mock_ensure_mp4.call_args[0][0] == ["/tmp/raw.h264"]
        mock_cap.assert_called_once_with("/tmp/converted.mp4")
        np.testing.assert_array_equal(result, np.arange(10) / 30.0)

    def test_an_unreadable_nwb_propagates(self):
        """A read error is not answered with a frame-count time base."""
        from unittest.mock import MagicMock, patch

        from spyglass.position.v2 import estim as estim_mod

        with patch.multiple(
            estim_mod, VidFileGroup=MagicMock(), VideoFile=MagicMock()
        ):
            self._patch_vf_keys(estim_mod)
            estim_mod.VideoFile.__and__.return_value.fetch_nwb.side_effect = (
                OSError("unable to lock file")
            )
            estim_mod.VideoFile.__and__.return_value.fetch1.return_value = (
                "/tmp/raw.h264"
            )
            with (
                patch(
                    "spyglass.position.utils.general.ensure_mp4",
                    return_value=["/tmp/converted.mp4"],
                ) as mock_ensure_mp4,
                patch("cv2.VideoCapture") as mock_cap,
            ):
                mock_cap.return_value.get.side_effect = [30.0, 10]
                with pytest.raises(OSError, match="unable to lock file"):
                    estim_mod.PoseEstim._fetch_video_timestamps(self.KEY)

        assert not mock_ensure_mp4.called, "Fallback ran on a read error"

    def test_a_missing_nwb_file_propagates(self):
        """FileNotFoundError is a read error, not a synthetic object id."""
        from unittest.mock import MagicMock, patch

        from spyglass.position.v2 import estim as estim_mod

        with patch.multiple(
            estim_mod, VidFileGroup=MagicMock(), VideoFile=MagicMock()
        ):
            self._patch_vf_keys(estim_mod)
            estim_mod.VideoFile.__and__.return_value.fetch_nwb.side_effect = (
                FileNotFoundError("/data/raw/sess_.nwb")
            )
            with pytest.raises(FileNotFoundError, match="sess_.nwb"):
                estim_mod.PoseEstim._fetch_video_timestamps(self.KEY)


class TestPoseV2RefusesPixelCoordinates:
    """PoseV2 processes centimetres, so it declines a pixel-unit row."""

    KEY = {"model_id": "DLC_abc123", "pose_params_name": "default"}

    def _patch_tables(self, estim_mod, unit):
        """Point ``PoseEstim & key`` at a row reporting *unit*."""
        restricted = estim_mod.PoseEstim.__and__.return_value
        restricted.coordinate_unit.return_value = unit
        return restricted

    def test_a_pixel_row_is_refused(self):
        """A row stored in pixels raises before any processing."""
        from unittest.mock import MagicMock, patch

        from spyglass.position.v2 import estim as estim_mod

        with patch.multiple(
            estim_mod, PoseEstim=MagicMock(), PoseParams=MagicMock()
        ):
            restricted = self._patch_tables(estim_mod, "pixels")
            fake_self = MagicMock()
            with pytest.raises(ValueError, match="not cm"):
                estim_mod.PoseV2.make_fetch(fake_self, self.KEY)

        assert not restricted.fetch1_dataframe.called

    def test_the_message_names_the_remedy(self):
        """The refusal says meters_per_pixel and says to re-populate."""
        from unittest.mock import MagicMock, patch

        from spyglass.position.v2 import estim as estim_mod

        with patch.multiple(
            estim_mod, PoseEstim=MagicMock(), PoseParams=MagicMock()
        ):
            self._patch_tables(estim_mod, "pixels")
            with pytest.raises(ValueError) as excinfo:
                estim_mod.PoseV2.make_fetch(MagicMock(), self.KEY)

        message = str(excinfo.value)
        assert "meters_per_pixel" in message
        assert "re-populate" in message
        assert "max_LED_separation" in message

    def test_a_cm_row_proceeds(self):
        """A centimetre row reaches the dataframe read."""
        from unittest.mock import MagicMock, patch

        from spyglass.position.v2 import estim as estim_mod

        with patch.multiple(
            estim_mod, PoseEstim=MagicMock(), PoseParams=MagicMock()
        ):
            restricted = self._patch_tables(estim_mod, "cm")
            restricted.fetch1_dataframe.return_value = "POSE_DF"
            fake_self = MagicMock()
            fake_self._get_nwb_file_name.return_value = "sess_.nwb"
            out = estim_mod.PoseV2.make_fetch(fake_self, self.KEY)

        assert out[0] == "sess_.nwb"
        assert out[1] == "POSE_DF"
        restricted.fetch1_dataframe.assert_called_once_with()


class TestInsertEstimationTaskValidation:
    """Tests for PoseEstimSelection.insert_estimation_task() validation."""

    def test_missing_vid_group_id_raises(self, position_v2):
        """insert_estimation_task() raises when vid_group_id is absent."""
        PoseEstimSelection = position_v2.estim.PoseEstimSelection
        with pytest.raises(ValueError, match="vid_group_id"):
            PoseEstimSelection().insert_estimation_task(
                {"model_id": "some_model_id"}
            )

    def test_invalid_vid_group_id_raises(self, position_v2):
        """insert_estimation_task() raises when vid_group_id not in VidFileGroup."""
        PoseEstimSelection = position_v2.estim.PoseEstimSelection
        with pytest.raises(ValueError, match="not found"):
            PoseEstimSelection().insert_estimation_task(
                {
                    "model_id": "some_model_id",
                    "vid_group_id": "nonexistent_group_xyz99",
                }
            )


class TestInsertFromVideoFile:
    """PoseEstimSelection.insert_from_videofile(): VideoFile-keyed entry."""

    def test_neither_videos_nor_restriction_raises(self, position_v2):
        PoseEstimSelection = position_v2.estim.PoseEstimSelection
        with pytest.raises(ValueError, match="exactly one"):
            PoseEstimSelection().insert_from_videofile(model_id="m")

    def test_both_videos_and_restriction_raises(self, position_v2):
        PoseEstimSelection = position_v2.estim.PoseEstimSelection
        with pytest.raises(ValueError, match="exactly one"):
            PoseEstimSelection().insert_from_videofile(
                model_id="m",
                videos={"nwb_file_name": "x"},
                restriction={"nwb_file_name": "x"},
            )

    def test_empty_restriction_raises(self, position_v2):
        """A restriction matching no VideoFile rows gives an actionable error."""
        PoseEstimSelection = position_v2.estim.PoseEstimSelection
        with pytest.raises(ValueError, match="No VideoFile rows match"):
            PoseEstimSelection().insert_from_videofile(
                model_id="m",
                restriction={"nwb_file_name": "definitely_absent_xyz_.nwb"},
            )

    def test_restriction_and_keys_create_tasks(
        self,
        position_v2,
        model,
        dlc_project_config,
        dlc_bootstrapped_session,
        skip_if_no_dlc,
    ):
        """A VideoFile restriction (and a key list) queue one task per video."""
        from spyglass.common import VideoFile

        PoseEstimSelection = position_v2.estim.PoseEstimSelection
        VidFileGroup = position_v2.video.VidFileGroup

        model_key = model.load(model_path=str(dlc_project_config))
        nwb_file_name = dlc_bootstrapped_session
        restr = {"nwb_file_name": nwb_file_name}
        vf_keys = (VideoFile & restr).fetch("KEY", as_dict=True)
        assert vf_keys, "bootstrap did not populate VideoFile"

        # restriction form
        keys = PoseEstimSelection().insert_from_videofile(
            model_id=model_key["model_id"], restriction=restr
        )
        assert len(keys) == len(vf_keys)  # one task per matched video
        pk_fields = ("model_id", "vid_group_id", "pose_estim_params_id")
        for k in keys:
            assert VidFileGroup() & {"vid_group_id": k["vid_group_id"]}
            # restrict on the PK only; task_mode is a secondary attr a
            # pre-existing row (shared container) may already hold.
            assert PoseEstimSelection() & {f: k[f] for f in pk_fields}

        # explicit key-list form is idempotent (skip_duplicates) and matches
        keys2 = PoseEstimSelection().insert_from_videofile(
            model_id=model_key["model_id"], videos=vf_keys
        )
        assert {k["vid_group_id"] for k in keys2} == {
            k["vid_group_id"] for k in keys
        }


class TestRequeuingAnExistingTask:
    """A second queue of one task either matches the stored row or diverges.

    A divergence goes to ``accept_divergence``, which declines without
    prompting in test mode, so these assert the declined path.
    """

    PK = ("model_id", "vid_group_id", "pose_estim_params_id")

    def _queue(self, tbl, model_id, vid_group_id, **kwargs):
        return tbl.insert_estimation_task(
            {
                "model_id": model_id,
                "vid_group_id": vid_group_id,
                "pose_estim_params_id": "default",
            },
            **kwargs,
        )

    def test_the_returned_key_is_the_primary_key_alone(
        self, PoseEstimSelection, stub_model, single_session_group
    ):
        """``task_mode`` is a secondary attribute and does not ride the key."""
        tbl = PoseEstimSelection()
        key = self._queue(
            tbl,
            stub_model["model_id"],
            single_session_group,
            task_mode="load",
            output_dir="",
        )

        assert set(key) == set(self.PK)
        (tbl & key).super_delete(warn=False, safemode=False)

    def test_a_differing_mode_raises_instead_of_being_dropped(
        self, PoseEstimSelection, stub_model, single_session_group
    ):
        """Re-queuing as ``trigger`` over a stored ``load`` row is refused.

        Refused because ``accept_divergence`` declines without prompting under
        test mode. Interactively the user may instead accept the stored
        ``load``, which is the branch no test covers.
        """
        tbl = PoseEstimSelection()
        key = self._queue(
            tbl,
            stub_model["model_id"],
            single_session_group,
            task_mode="load",
            output_dir="",
        )

        with pytest.raises(ValueError) as exc:
            self._queue(
                tbl,
                stub_model["model_id"],
                single_session_group,
                task_mode="trigger",
                output_dir="",
            )

        msg = str(exc.value)
        assert "its task_mode is 'load', not the requested 'trigger'" in msg
        assert "Delete the row" in msg
        # The stored row is untouched, which is the point of raising.
        assert (tbl & key).fetch1("task_mode") == "load"

        (tbl & key).super_delete(warn=False, safemode=False)

    def test_a_differing_output_dir_raises(
        self, PoseEstimSelection, stub_model, single_session_group, tmp_path
    ):
        """``output_dir`` is compared too, not only ``task_mode``."""
        tbl = PoseEstimSelection()
        key = self._queue(
            tbl,
            stub_model["model_id"],
            single_session_group,
            task_mode="load",
            output_dir=str(tmp_path / "first"),
        )

        with pytest.raises(ValueError, match="output_dir is"):
            self._queue(
                tbl,
                stub_model["model_id"],
                single_session_group,
                task_mode="load",
                output_dir=str(tmp_path / "second"),
            )

        (tbl & key).super_delete(warn=False, safemode=False)

    def test_an_identical_request_is_accepted(
        self, PoseEstimSelection, stub_model, single_session_group
    ):
        """Queuing the same task twice stays idempotent."""
        tbl = PoseEstimSelection()
        first = self._queue(
            tbl,
            stub_model["model_id"],
            single_session_group,
            task_mode="load",
            output_dir="",
        )
        second = self._queue(
            tbl,
            stub_model["model_id"],
            single_session_group,
            task_mode="load",
            output_dir="",
        )

        assert first == second
        assert len(tbl & first) == 1
        (tbl & first).super_delete(warn=False, safemode=False)


class TestPoseEstimMakeValidation:
    """Tests for PoseEstim.make() fail-fast validation."""

    def test_selection_refuses_a_group_with_no_session(
        self,
        position_v2,
        model,
        dlc_project_config,
        dlc_bootstrapped_session,
        tmp_path,
        skip_if_no_dlc,
    ):
        """Queuing on a group with no session is refused.

        Sets up the model, params and h5 output, with a `VidFileGroup` that
        is deliberately unlinked from any `Session` or `Nwbfile`.
        `PoseEstimSelection.insert1` resolves the group to exactly one
        `Nwbfile` and raises here, before `populate` does any work.
        """
        import pandas as pd

        PoseEstim = position_v2.estim.PoseEstim
        PoseEstimParams = position_v2.estim.PoseEstimParams
        PoseEstimSelection = position_v2.estim.PoseEstimSelection
        VidFileGroup = position_v2.video.VidFileGroup

        # 1. Import model via DLC (skip_if_no_dlc gate is already applied)
        model_key = model.load(str(dlc_project_config))

        # 2. Create a VidFileGroup with no File entries (no session link)
        vg_id = "pem_validate_no_nwb_8910"
        VidFileGroup().insert1(
            {"vid_group_id": vg_id, "description": "make() validation test"},
            skip_duplicates=True,
        )

        # 3. Use the default PoseEstimParams entry (always present from contents)
        params_id = (
            PoseEstimParams & {"pose_estim_params_id": "default"}
        ).fetch1("pose_estim_params_id")

        # 4. Create a real DLC-style h5 output in tmp_path
        scorer = "DLC_resnet50_TestSep8shuffle1_1"
        bodyparts = ["nose"]
        coords = ["x", "y", "likelihood"]
        columns = pd.MultiIndex.from_product(
            [[scorer], bodyparts, coords],
            names=["scorer", "bodyparts", "coords"],
        )
        df = pd.DataFrame([[1.0, 2.0, 0.99]], columns=columns)
        h5_path = tmp_path / f"{scorer}DLC_output.h5"
        df.to_hdf(str(h5_path), key="df_with_missing", mode="w")

        # 5. Queuing is where the group is checked: `insert1` resolves it to
        #    exactly one Nwbfile and refuses anything else, so a fileless
        #    group never reaches `populate`.
        selection_key = {
            "model_id": model_key["model_id"],
            "vid_group_id": vg_id,
            "pose_estim_params_id": params_id,
        }
        with pytest.raises(ValueError, match="Cannot queue pose estimation"):
            PoseEstimSelection().insert1(
                {
                    **selection_key,
                    "task_mode": "load",
                    "output_dir": str(tmp_path),
                },
                skip_duplicates=True,
            )

        assert not (PoseEstim() & selection_key)


class TestLoadDLCOutputTimestamps:
    """load_dlc_output must refuse frame-index fallback."""

    def test_raises_when_no_time_index_and_no_timestamps(
        self, position_v2, tmp_path
    ):
        """load_dlc_output raises ValueError when DLC h5 has no named time
        index and no timestamps are provided."""
        import pandas as pd

        PoseEstim = position_v2.estim.PoseEstim

        scorer = "DLC_resnet50_test"
        bodyparts = ["nose"]
        cols = pd.MultiIndex.from_product(
            [[scorer], bodyparts, ["x", "y", "likelihood"]],
            names=["scorer", "bodyparts", "coords"],
        )
        df = pd.DataFrame([[1.0, 2.0, 0.99]], columns=cols)
        h5_path = tmp_path / "no_timestamps.h5"
        df.to_hdf(str(h5_path), key="df_with_missing", mode="w")

        with pytest.raises(ValueError, match="[Tt]imestamp"):
            PoseEstim.load_dlc_output(
                dlc_output_path=str(h5_path),
                nwb_file_name=str(tmp_path / "out.nwb"),
            )

    @staticmethod
    def _stored_timestamps(nwb_path):
        """The timestamps `load_dlc_output` actually wrote."""
        from pynwb import NWBHDF5IO

        with NWBHDF5IO(str(nwb_path), mode="r", load_namespaces=True) as io:
            pose = io.read().processing["behavior"]["PoseEstimation"]
            series = list(pose.pose_estimation_series.values())[0]
            return np.asarray(series.timestamps[:])

    def test_uses_provided_timestamps(self, position_v2, tmp_path):
        """load_dlc_output uses explicitly-provided timestamps."""
        import pandas as pd

        PoseEstim = position_v2.estim.PoseEstim

        n = 5
        scorer = "DLC_resnet50_test"
        bodyparts = ["nose"]
        cols = pd.MultiIndex.from_product(
            [[scorer], bodyparts, ["x", "y", "likelihood"]],
            names=["scorer", "bodyparts", "coords"],
        )
        df = pd.DataFrame(
            [[float(i), float(i), 0.99] for i in range(n)], columns=cols
        )
        h5_path = tmp_path / "with_external_ts.h5"
        df.to_hdf(str(h5_path), key="df_with_missing", mode="w")

        ts = np.linspace(0.0, 1.0, n)
        nwb_path = PoseEstim.load_dlc_output(
            dlc_output_path=str(h5_path),
            nwb_file_name=str(tmp_path / "with_ts.nwb"),
            timestamps=ts,
        )

        assert Path(nwb_path).exists()
        np.testing.assert_allclose(self._stored_timestamps(nwb_path), ts)

    def test_uses_named_time_index(self, position_v2, tmp_path):
        """load_dlc_output uses df.index when it is named 'time'."""
        import pandas as pd

        PoseEstim = position_v2.estim.PoseEstim

        n = 5
        scorer = "DLC_resnet50_test"
        bodyparts = ["nose"]
        cols = pd.MultiIndex.from_product(
            [[scorer], bodyparts, ["x", "y", "likelihood"]],
            names=["scorer", "bodyparts", "coords"],
        )
        df = pd.DataFrame(
            [[float(i), float(i), 0.99] for i in range(n)], columns=cols
        )
        index = np.linspace(0.0, 1.0, n)
        df.index = pd.Index(index, name="time")
        h5_path = tmp_path / "with_time_index.h5"
        df.to_hdf(str(h5_path), key="df_with_missing", mode="w")

        nwb_path = PoseEstim.load_dlc_output(
            dlc_output_path=str(h5_path),
            nwb_file_name=str(tmp_path / "with_time_idx.nwb"),
        )

        assert Path(nwb_path).exists()
        np.testing.assert_allclose(self._stored_timestamps(nwb_path), index)


class TestNetworkIdentifiersInCI:
    """The same claims as the class below, without DeepLabCut installed.

    `TestNetworkIdentifiersComeFromModel` monkeypatches the real `deeplabcut`
    module and so carries `skip_if_no_dlc`, which means it never runs under
    `--no-pose`, which is every CI run. `run_dlc_inference` defers
    `from deeplabcut import analyze_videos` into the function body, so a fake
    module in `sys.modules` reaches it and the same assertions hold with no
    DLC present.

    The project still has to exist on disk: `run_dlc_inference` checks
    `resolve_model_path(...).exists()` and the `.yaml` suffix before it
    branches, independently of whether `deeplabcut` is real.
    """

    @pytest.fixture
    def fake_dlc(self, monkeypatch):
        """A stand-in `deeplabcut` that records its call and writes an h5."""
        import sys
        import types

        seen = {}

        def _analyze_videos(**kwargs):
            seen.update(kwargs)
            video = Path(kwargs["videos"][0])
            dest = Path(kwargs.get("destfolder") or video.parent)
            (dest / f"{video.stem}DLC_fake.h5").write_text("mock")
            return "DLC_fake"

        module = types.ModuleType("deeplabcut")
        module.analyze_videos = _analyze_videos
        monkeypatch.setitem(sys.modules, "deeplabcut", module)
        return seen

    @pytest.fixture
    def project_config(self, tmp_path):
        """A config.yaml that exists. Its contents are never read here --
        `run_dlc_inference` passes the path straight to `analyze_videos`."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("Task: ci\n")
        return cfg

    @staticmethod
    def _model_info(project_config):
        return {
            "model_id": "mdl-ci",
            "model_path": str(project_config),
            "shuffle": 3,
            "trainingsetindex": 2,
            "model_prefix": "",
        }

    def test_the_model_row_selects_the_network(
        self, pv2_estim, fake_dlc, project_config, mock_video_file, tmp_path
    ):
        """shuffle and trainingsetindex come from the model row."""
        from spyglass.position.v2.utils.nwb_io import PoseInferenceRunner

        PoseInferenceRunner().run_dlc_inference(
            self._model_info(project_config),
            str(mock_video_file),
            destfolder=str(tmp_path),
        )

        assert fake_dlc["shuffle"] == 3
        assert fake_dlc["trainingsetindex"] == 2
        assert fake_dlc["config"] == str(project_config)

    @pytest.mark.parametrize(
        "param", ["shuffle", "trainingsetindex", "model_prefix", "modelprefix"]
    )
    def test_a_caller_cannot_choose_the_network(
        self,
        pv2_estim,
        fake_dlc,
        project_config,
        mock_video_file,
        tmp_path,
        param,
    ):
        """These three name a trained snapshot, so a caller naming one is
        refused rather than quietly overridden."""
        from spyglass.position.v2.utils.nwb_io import PoseInferenceRunner

        with pytest.raises(ValueError, match="identify the trained network"):
            PoseInferenceRunner().run_dlc_inference(
                self._model_info(project_config),
                str(mock_video_file),
                destfolder=str(tmp_path),
                **{param: 1},
            )

        assert not fake_dlc


class TestNetworkIdentifiersComeFromModel:
    """`shuffle`, `trainingsetindex` and `model_prefix` belong to the model."""

    @pytest.fixture(autouse=True)
    def _require_dlc(self, skip_if_no_dlc):
        """`capture_analyze` imports DeepLabCut to patch `analyze_videos`.

        Autouse, so it is set up before the fixtures a test lists. A
        `skip_if_no_dlc` named after `capture_analyze` in a signature is too
        late: pytest sets up a test's fixtures in signature order, so the
        import raises before the gate can skip.
        """

    @pytest.fixture
    def runner(self, pv2_estim):
        from spyglass.position.v2.utils.nwb_io import PoseInferenceRunner

        return PoseInferenceRunner()

    @pytest.fixture
    def capture_analyze(self, monkeypatch):
        """Record what `analyze_videos` is handed."""
        import deeplabcut

        seen = {}

        def _fake(**kwargs):
            seen.update(kwargs)
            video = Path(kwargs["videos"][0])
            dest = Path(kwargs.get("destfolder") or video.parent)
            (dest / f"{video.stem}DLC_test.h5").write_text("mock")

        monkeypatch.setattr(deeplabcut, "analyze_videos", _fake)
        return seen

    def _model_info(self, dlc_project_config, **over):
        info = {
            "model_id": "mdl-test",
            "model_path": str(dlc_project_config),
            "shuffle": 3,
            "trainingsetindex": 2,
            "model_prefix": "",
        }
        info.update(over)
        return info

    def test_model_shuffle_reaches_analyze_videos(
        self,
        runner,
        capture_analyze,
        dlc_project_config,
        mock_video_file,
        tmp_path,
        skip_if_no_dlc,
    ):
        """The model's shuffle and trainingsetindex select the snapshot."""
        runner.run_dlc_inference(
            self._model_info(dlc_project_config),
            str(mock_video_file),
            destfolder=str(tmp_path),
        )
        assert capture_analyze["shuffle"] == 3
        assert capture_analyze["trainingsetindex"] == 2

    @pytest.mark.parametrize(
        "param", ["shuffle", "trainingsetindex", "model_prefix", "modelprefix"]
    )
    def test_caller_cannot_choose_the_network(
        self,
        runner,
        capture_analyze,
        dlc_project_config,
        mock_video_file,
        tmp_path,
        param,
        skip_if_no_dlc,
    ):
        """A network identifier in PoseEstimParams raises, naming the model."""
        with pytest.raises(ValueError, match="identify the trained network"):
            runner.run_dlc_inference(
                self._model_info(dlc_project_config),
                str(mock_video_file),
                destfolder=str(tmp_path),
                **{param: 1},
            )
        assert not capture_analyze

    def test_unknown_inference_param_raises(
        self,
        runner,
        capture_analyze,
        dlc_project_config,
        mock_video_file,
        tmp_path,
        skip_if_no_dlc,
    ):
        """A parameter the allow-list does not resolve raises."""
        with pytest.raises(ValueError, match="Unknown DLC inference"):
            runner.run_dlc_inference(
                self._model_info(dlc_project_config),
                str(mock_video_file),
                destfolder=str(tmp_path),
                batch_sizee=4,
            )
        assert not capture_analyze

    def test_either_snapshot_spelling_is_accepted(
        self,
        runner,
        capture_analyze,
        dlc_project_config,
        mock_video_file,
        tmp_path,
        skip_if_no_dlc,
    ):
        """`snapshotindex` resolves to DLC's `snapshot_index` API name."""
        runner.run_dlc_inference(
            self._model_info(dlc_project_config),
            str(mock_video_file),
            destfolder=str(tmp_path),
            snapshotindex=4,
        )
        assert capture_analyze["snapshot_index"] == 4


class TestOutputFileBelongsToThisRun:
    """`analyze_videos` names its output with the scorer it returns."""

    SCORER = "DLC_resnet50_thisrunNov1shuffle1_200"
    FOREIGN = "DLC_resnet50_othermodelNov1shuffle3_200"

    @pytest.fixture
    def runner(self, pv2_estim):
        from spyglass.position.v2.utils.nwb_io import PoseInferenceRunner

        return PoseInferenceRunner()

    def _analyze_writing(self, monkeypatch, scorers, returns):
        """Patch `analyze_videos` to write *scorers*, newest last."""
        import os
        import time

        import deeplabcut

        seen = {}

        def _fake(**kwargs):
            seen.update(kwargs)
            video = Path(kwargs["videos"][0])
            dest = Path(kwargs.get("destfolder") or video.parent)
            for i, scorer in enumerate(scorers):
                f = dest / f"{video.stem}{scorer}.h5"
                f.write_text("mock")
                os.utime(f, (time.time() + i, time.time() + i))
            return returns

        monkeypatch.setattr(deeplabcut, "analyze_videos", _fake)
        return seen

    def _model_info(self, dlc_project_config):
        return {
            "model_id": "mdl-test",
            "model_path": str(dlc_project_config),
            "shuffle": 1,
            "trainingsetindex": 0,
            "model_prefix": "",
        }

    def test_scorer_wins_over_a_newer_foreign_output(
        self,
        runner,
        monkeypatch,
        dlc_project_config,
        mock_video_file,
        tmp_path,
        skip_if_no_dlc,
    ):
        """A newer file from another model does not displace this run's."""
        seen = self._analyze_writing(
            monkeypatch, (self.SCORER, self.FOREIGN), self.SCORER
        )

        out = runner.run_dlc_inference(
            self._model_info(dlc_project_config),
            str(mock_video_file),
            destfolder=str(tmp_path),
        )

        stem = Path(seen["videos"][0]).stem
        assert Path(out).name == f"{stem}{self.SCORER}.h5"

    def test_output_resolves_when_no_scorer_is_returned(
        self,
        runner,
        monkeypatch,
        dlc_project_config,
        mock_video_file,
        tmp_path,
        skip_if_no_dlc,
    ):
        """A DLC that names no scorer still yields the run's own output."""
        seen = self._analyze_writing(monkeypatch, (self.SCORER,), None)

        out = runner.run_dlc_inference(
            self._model_info(dlc_project_config),
            str(mock_video_file),
            destfolder=str(tmp_path),
        )

        stem = Path(seen["videos"][0]).stem
        assert Path(out).name == f"{stem}{self.SCORER}.h5"

    def test_project_without_a_snapshot_names_no_scorer(
        self, dlc_project_config, skip_if_no_dlc
    ):
        """`scorer_for_model` yields None where DLC finds no snapshot."""
        from spyglass.position.utils.tool_strategies import ToolStrategyFactory

        strategy = ToolStrategyFactory.create_strategy("DLC")

        assert (
            strategy.scorer_for_model(self._model_info(dlc_project_config))
            is None
        )


class TestInferenceReadsTheEvaluatedSnapshot:
    """The model row's snapshot is the one inference loads."""

    @pytest.fixture(autouse=True)
    def _require_dlc(self, skip_if_no_dlc):
        """`capture_analyze` imports DeepLabCut to patch `analyze_videos`."""

    @pytest.fixture
    def runner(self, pv2_estim):
        from spyglass.position.v2.utils.nwb_io import PoseInferenceRunner

        return PoseInferenceRunner()

    @pytest.fixture
    def capture_analyze(self, monkeypatch):
        """Record what `analyze_videos` is handed."""
        import deeplabcut

        seen = {}

        def _fake(**kwargs):
            seen.update(kwargs)
            video = Path(kwargs["videos"][0])
            dest = Path(kwargs.get("destfolder") or video.parent)
            (dest / f"{video.stem}DLC_test.h5").write_text("mock")

        monkeypatch.setattr(deeplabcut, "analyze_videos", _fake)
        return seen

    def _snapshots(self, tmp_path, names):
        """Plant a train directory holding *names*."""
        import os

        train = tmp_path / "train"
        train.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names):
            f = train / name
            f.write_bytes(b"")
            os.utime(f, (1_600_000_000 + i, 1_600_000_000 + i))
        return train

    def _model_info(self, dlc_project_config, snapshot=None):
        return {
            "model_id": "mdl-snap",
            "model_path": str(dlc_project_config),
            "shuffle": 1,
            "trainingsetindex": 0,
            "model_prefix": "",
            "snapshot_path": str(snapshot) if snapshot else None,
        }

    def test_stored_snapshot_index_reaches_analyze_videos(
        self,
        runner,
        capture_analyze,
        dlc_project_config,
        mock_video_file,
        tmp_path,
        skip_if_no_dlc,
    ):
        """The row's snapshot selects the index inference asks for."""
        train = self._snapshots(
            tmp_path, ["snapshot-006.pt", "snapshot-010.pt"]
        )

        runner.run_dlc_inference(
            self._model_info(dlc_project_config, train / "snapshot-006.pt"),
            str(mock_video_file),
            destfolder=str(tmp_path),
        )

        assert capture_analyze["snapshot_index"] == 0

    def test_params_override_warns_about_the_score(
        self,
        runner,
        capture_analyze,
        dlc_project_config,
        mock_video_file,
        tmp_path,
        caplog,
        skip_if_no_dlc,
    ):
        """An override is honoured, and named as diverging from the score."""
        import logging

        train = self._snapshots(
            tmp_path, ["snapshot-006.pt", "snapshot-010.pt"]
        )

        # `_warn_msg` logs at debug in test mode, and spyglass's logger is
        # pinned to INFO, so capture this logger by name at DEBUG.
        with caplog.at_level(logging.DEBUG, logger="spyglass"):
            runner.run_dlc_inference(
                self._model_info(dlc_project_config, train / "snapshot-006.pt"),
                str(mock_video_file),
                destfolder=str(tmp_path),
                snapshot_index=1,
            )

        assert capture_analyze["snapshot_index"] == 1
        assert "snapshot-006.pt" in caplog.text
        assert "different snapshot" in caplog.text

    def test_a_row_without_a_snapshot_asks_for_no_index(
        self,
        runner,
        capture_analyze,
        dlc_project_config,
        mock_video_file,
        tmp_path,
        skip_if_no_dlc,
    ):
        """A row predating `snapshot_path` leaves DLC's own selection."""
        runner.run_dlc_inference(
            self._model_info(dlc_project_config),
            str(mock_video_file),
            destfolder=str(tmp_path),
        )

        assert "snapshot_index" not in capture_analyze
