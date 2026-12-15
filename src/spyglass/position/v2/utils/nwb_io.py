"""NWB I/O helpers and inference runner for pose estimation."""

import contextlib
import io
import pickle
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from spyglass.position.utils import suppress_print_from_package
from spyglass.position.utils.path_helpers import resolve_model_path
from spyglass.utils.mixins.base import BaseMixin

try:
    import ndx_pose
except ImportError:  # pragma: no cover
    ndx_pose = None  # pragma: no cover


def check_gpu_available(device: Union[str, None]) -> None:
    """Raise fast if a GPU device is requested but none is visible.

    Meant to be called at the top of ``PoseEstim.make_compute``, before any
    video conversion or model-loading work, so a missing/misconfigured GPU
    fails immediately with a clear message instead of surfacing deep inside
    ``torch.load`` as a cryptic ``pickle.UnpicklingError`` after several
    minutes of setup work (see issue #1676).

    Checks driver and runtime visibility only
    (``torch.cuda.is_available()``). A GPU that is present but held by
    another process still passes, since the device can be taken between the
    check and the use; :meth:`PoseInferenceRunner.run_dlc_inference` reports
    that case at load time.

    DLC 3.x on PyTorch is V2's only inference backend, so this lives
    alongside ``PoseInferenceRunner`` rather than in the tool-agnostic
    ``position/utils/`` package. V1 runs on TensorFlow and selects a device
    by integer ``gputouse``, so the ``device="cuda"`` convention checked here
    does not apply to it.

    Parameters
    ----------
    device : str or None
        The requested device string, e.g. ``"cuda"``, ``"cuda:0"``,
        ``"cpu"``, or ``None``. A no-op unless it requests a CUDA device.

    Raises
    ------
    RuntimeError
        If a CUDA device is requested but ``torch.cuda.is_available()`` is
        False.
    """
    if not device or "cuda" not in str(device).lower():
        return

    import torch  # pragma: no cover; CI has no GPU

    if not torch.cuda.is_available():  # pragma: no cover
        raise RuntimeError(  # pragma: no cover
            f"Requested device={device!r}, but no CUDA device is visible "
            "to PyTorch on this machine (torch.cuda.is_available() is "
            "False). Check GPU drivers and CUDA_VISIBLE_DEVICES, or use a "
            "CPU-configured PoseEstimParams entry (device='cpu')."
        )


class PoseInferenceRunner(BaseMixin):
    """Handles pose estimation inference execution for different tools."""

    @staticmethod
    def _unreadable_video_msg(video_path: str) -> str:
        """Build the actionable error for a video DLC cannot count frames for."""
        return (
            f"Video '{video_path}' reports a non-positive frame count via "
            "OpenCV metadata (cv2.CAP_PROP_FRAME_COUNT), which crashes "
            "DeepLabCut with '__len__() should return >= 0'. Automatic "
            "lossless conversion to mp4 was attempted but did not restore a "
            "readable frame count (the file is likely an mp4 with stripped "
            "metadata or is corrupt). Re-encode it, e.g.:\n"
            f"    ffmpeg -i '{video_path}' -c:v libx264 -pix_fmt yuv420p "
            "-an fixed.mp4\n"
            "then register the fixed video and re-run inference."
        )

    def _assert_countable_videos(self, videos: list) -> None:
        """Last-resort guard for videos DeepLabCut cannot count frames for.

        Shared :func:`ensure_mp4` converts every input DLC cannot count,
        including raw elementary streams and containers with unreadable
        metadata, so videos reaching this point are countable. It fires for
        the residual case a lossless remux cannot fix in place: an mp4 with
        stripped metadata, or a corrupt file. It turns DLC's opaque
        ``ValueError: __len__() should return
        >= 0`` into an actionable message instead of a mid-inference crash.

        Parameters
        ----------
        videos : list
            Video file paths (post-conversion) to validate.

        Raises
        ------
        ValueError
            If OpenCV reports a non-positive frame count for any video.
        """
        from spyglass.position.utils.general import dlc_reported_frame_count

        for vp in videos:
            count = dlc_reported_frame_count(vp)
            if count is None or count <= 0:
                raise ValueError(self._unreadable_video_msg(str(vp)))

    @staticmethod
    def _assert_zoo_catalog_readable():
        """Fail early if DLC's own backbone catalog is unparsable.

        ``video_inference_superanimal`` loads
        ``deeplabcut/modelzoo/models_to_framework.json`` internally. DLC
        3.0.0rc14 ships that file with a trailing comma, so it is invalid JSON
        and every zoo inference dies with a bare ``JSONDecodeError`` from deep
        inside DLC, pointing nowhere useful. Fixed upstream in 3.0.1.

        Raises
        ------
        RuntimeError
            With the offending path and both remedies.
        """
        import json
        from pathlib import Path as _Path

        try:
            import deeplabcut
        except ImportError:  # pragma: no cover - handled by the caller
            return

        catalog = (
            _Path(deeplabcut.__file__).parent
            / "modelzoo"
            / "models_to_framework.json"
        )
        if not catalog.exists():  # pragma: no cover - layout changed
            return
        try:
            json.loads(catalog.read_text())
        except json.JSONDecodeError as err:
            raise RuntimeError(
                f"DeepLabCut {getattr(deeplabcut, '__version__', '?')} ships an "
                f"invalid backbone catalog, so Model Zoo inference cannot run:\n"
                f"  {catalog}\n  {err}\n"
                "Fixed in DeepLabCut 3.0.1. Upgrade, or repair the file in "
                "place by removing the stray trailing comma."
            ) from err

    def _run_superanimal_inference(
        self, model_info, videos, destfolder=None, **kwargs
    ):
        """Run a DLC Model Zoo (SuperAnimal) model over videos.

        ``video_inference_superanimal`` takes the zoo names directly, with
        no config and no shuffle, and routes the engine by backbone itself.

        ``max_individuals`` defaults to **1**. SuperAnimal models are
        multi-animal by construction (DLC hardcodes ``multi_animal=True``), so
        their output always carries an ``individuals`` column level. Pinning it
        to one animal makes that level length-1, which
        ``dlc_io.squeeze_individuals`` collapses to the ordinary single-animal
        layout. Position derives one centroid and one orientation per entry.

        A higher value is unsupported: the extra level reaches the parser,
        which then requires ``allow_multi_animal``. On a video holding
        several animals, a value of 1 returns one detection, with no control
        over which.

        Returns
        -------
        str or list
            Path(s) to the ``.h5`` DLC wrote, as for the project path.

        Notes
        -----
        ``video_inference_superanimal`` does not return paths. DLC 3.0.3
        answers with a dict of video path to DataFrame, so returning its value
        verbatim sent the *input video* to the ``.h5`` parser, which reported
        ``Unsupported file format: .mp4``. The files are resolved from the
        output folder instead, by the same call the project path uses.
        """
        try:
            from deeplabcut.modelzoo.video_inference import (
                video_inference_superanimal,
            )
        except ImportError as e:  # pragma: no cover - env dependent
            raise ImportError(
                "DeepLabCut 3.x is required for Model Zoo inference"
            ) from e

        self._assert_zoo_catalog_readable()

        dataset = model_info["superanimal_name"]
        from spyglass.position.v2.utils.fetch_dlc_zoo import (
            resolve_backbone,
            resolve_detector,
        )

        backbone = model_info.get("zoo_backbone") or resolve_backbone(dataset)

        # PyTorch SuperAnimal inference is top-down and requires a detector;
        # DLC raises without one. `superanimal_humanbody` has none (bottom-up),
        # so None is valid there.
        detector = resolve_detector(dataset, kwargs.get("detector_name"))

        params = {
            "videos": [videos] if isinstance(videos, str) else videos,
            "superanimal_name": dataset,
            "model_name": backbone,
            "dest_folder": str(destfolder) if destfolder else None,
            "max_individuals": int(kwargs.get("max_individuals", 1)),
        }
        if detector:
            params["detector_name"] = detector
        for name in ("batch_size", "device", "pcutoff", "cropping"):
            if name in kwargs:
                params[name] = kwargs[name]

        if params["max_individuals"] != 1:
            self._warn_msg(
                f"max_individuals={params['max_individuals']} for {dataset}: "
                "Spyglass position tracks one animal per entry, so the extra "
                "`individuals` level will reach the parser and require "
                "allow_multi_animal=True."
            )

        self._info_msg(
            f"Running DLC Model Zoo inference [{dataset} / {backbone}"
            f"{f' + {detector}' if detector else ''}, "
            f"max_individuals={params['max_individuals']}]: {videos}"
        )
        video_inference_superanimal(**params)

        # The zoo entry point names no scorer, so the files are matched by the
        # primary output pattern alone.
        from spyglass.position.utils.tool_strategies import (
            ToolStrategyFactory,
        )

        strategy = ToolStrategyFactory.create_strategy("DLC")
        output_paths = []
        for vid_path in params["videos"]:
            vid_path = Path(vid_path)
            output_dir = Path(destfolder) if destfolder else vid_path.parent
            found = strategy.resolve_analyzed_file(output_dir, vid_path.stem)
            if found:
                output_paths.append(
                    str(max(found, key=lambda q: q.stat().st_mtime))
                )
            else:
                self._warn_msg(
                    f"No Model Zoo output found for {vid_path.stem} in "
                    f"{output_dir}"
                )

        if not output_paths:
            self._err_msg(
                f"No output files created for videos: {params['videos']}"
            )

        self._info_msg(f"Model Zoo inference complete: {output_paths}")
        return output_paths if len(output_paths) != 1 else output_paths[0]

    def run_dlc_inference(
        self,
        model_info: dict,
        video_path: Union[Path, str, list],
        save_as_csv: bool = False,
        destfolder: Union[Path, str, None] = None,
        **kwargs,
    ) -> Union[str, list]:
        """Run DLC inference on video(s).

        Parameters
        ----------
        model_info : dict
            Model table entry with model_path and metadata
        video_path : Union[Path, str, list]
            Video path(s) for inference
        save_as_csv : bool
            Save output as CSV
        destfolder : Union[Path, str, None]
            Destination folder for outputs
        **kwargs
            Additional DLC analyze_videos parameters

        Returns
        -------
        Union[str, list]
            Output file path(s)
        """
        if not isinstance(video_path, (list, tuple)):
            video_path = [video_path]

        for vp in video_path:
            if not Path(vp).exists():
                raise FileNotFoundError(f"Video not found: {vp}")
        videos = [str(vp) for vp in video_path]

        # DLC crashes with an opaque "__len__() should return >= 0" when
        # OpenCV cannot read a video's frame count (e.g. raw .h264 streams).
        # Auto-convert such videos to mp4 via the shared converter (same path
        # used at project creation) so inference proceeds without the user
        # backtracking. Converted mp4s go to pose_video_dir, as in V1, and
        # the source is preserved. The final check is a last-resort guard.
        from spyglass.position.utils.general import ensure_mp4
        from spyglass.settings import pose_video_dir

        videos = ensure_mp4(videos, pose_video_dir)
        self._assert_countable_videos(videos)

        # Zoo models are bare checkpoints, not projects: no config.yaml, no
        # shuffle, no trainingsetindex, so `analyze_videos` cannot run them.
        # DLC exposes a separate entry point for them.
        if model_info.get("superanimal_name"):
            return self._run_superanimal_inference(
                model_info, videos, destfolder, **kwargs
            )

        model_path = resolve_model_path(model_info["model_path"])
        if not model_path.exists():
            raise FileNotFoundError(f"Model config not found: {model_path}")
        if model_path.suffix not in [".yaml", ".yml"]:
            raise ValueError(
                f"DLC model path must be a config.yaml file, got: {model_path}"
            )

        analyze_params = {
            "config": str(model_path),
            "videos": [videos] if isinstance(videos, str) else videos,
            "save_as_csv": save_as_csv,
            "destfolder": str(destfolder) if destfolder else None,
            "shuffle": model_info.get("shuffle", 1),
            "trainingsetindex": model_info.get("trainingsetindex", 0),
        }
        if model_info.get("model_prefix"):
            analyze_params["modelprefix"] = model_info["model_prefix"]

        # These three select which trained snapshot `analyze_videos` loads, so
        # they come from the Model row.
        from_model = ("shuffle", "trainingsetindex", "model_prefix")
        claimed = sorted(p for p in (*from_model, "modelprefix") if p in kwargs)
        if claimed:
            raise ValueError(
                f"{claimed} identify the trained network and are read from "
                f"model {model_info.get('model_id')!r}, which uses shuffle "
                f"{analyze_params['shuffle']} and trainingsetindex "
                f"{analyze_params['trainingsetindex']}. Import or train a "
                "separate model to infer with a different network."
            )

        # Accept either spelling of a parameter DLC names two ways, then
        # refuse what neither spelling resolves.
        from spyglass.position.utils.tool_strategies import (
            ToolStrategyFactory,
        )

        strategy = ToolStrategyFactory.create_strategy("DLC")
        kwargs = strategy.append_aliases(kwargs)

        dlc_params = [
            "videotype",
            "in_random_order",
            "snapshot_index",
            "device",
            "batch_size",
            "dynamic",
            "robust_nframes",
            "cropping",
        ]
        known = set(dlc_params) | {"gputouse"}
        for primary, spellings in strategy.get_parameter_aliases().items():
            if primary in known:
                known.update(spellings)
        unknown = sorted(set(kwargs) - known)
        if unknown:
            raise ValueError(
                f"Unknown DLC inference parameter(s) {unknown} in "
                f"PoseEstimParams. Accepted: {sorted(known)}. A training "
                "parameter belongs in ModelParams."
            )

        for param in dlc_params:
            if param in kwargs:
                analyze_params[param] = kwargs[param]

        # The model row stores the snapshot its evaluation scored. Inference
        # reads that one, so the score describes this output.
        pinned = model_info.get("snapshot_path")
        position = (
            strategy.snapshot_position(strategy.resolve_stored_path(pinned))
            if pinned
            else None
        )
        if position is not None:
            asked = analyze_params.get("snapshot_index")
            if asked is None:
                analyze_params["snapshot_index"] = position
            elif asked != position:
                self._warn_msg(
                    f"PoseEstimParams asks for snapshot_index {asked}; model "
                    f"{model_info.get('model_id')!r} was evaluated on index "
                    f"{position} ({Path(pinned).name}). The stored evaluation "
                    "score describes a different snapshot than this run."
                )

        # GPU selection: route a legacy `gputouse` to the v2 `device` selector.
        from spyglass.position.utils.dlc_io import route_gputouse_to_device

        route_gputouse_to_device(
            kwargs, analyze_params, self._warn_msg, context="inference"
        )

        self._info_msg(
            f"Running DLC inference on {len(videos)} video(s) "
            f"[model={Path(model_path).parent.name}, "
            f"device={analyze_params.get('device', 'auto')}, "
            f"batch_size={analyze_params.get('batch_size', 'default')}]: "
            f"{videos}"
        )
        self._logger.debug("DLC parameters: %s", analyze_params)

        try:
            from deeplabcut import analyze_videos
        except ImportError as e:  # pragma: no cover
            raise ImportError(  # pragma: no cover
                "DeepLabCut is required for inference. "
                "Install with: pip install deeplabcut>=3.0"
            ) from e

        try:
            with (
                suppress_print_from_package(),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                # The return value is the scorer naming this run's output
                scorer = analyze_videos(**analyze_params)
        except (
            RuntimeError,
            OSError,
            ValueError,
            pickle.UnpicklingError,
        ) as e:
            # torch.load's weights_only unpickler reports any failure during
            # snapshot loading, a CUDA driver error included, as an
            # UnpicklingError citing arbitrary code execution. Detect the
            # common case of a busy or unavailable GPU and add a hint next to
            # the original message.
            hint = ""
            if "cuda" in str(e).lower():
                hint = (
                    " This looks like a GPU availability problem (busy, "
                    "locked by another process, or a driver/visibility "
                    "issue) rather than a bad model file. Check "
                    "`nvidia-smi` on the inference host, or retry with a "
                    "CPU PoseEstimParams entry (device='cpu')."
                )
            self._err_msg(f"DLC inference failed: {e}{hint}")
            raise

        output_folder = Path(destfolder) if destfolder else None
        output_paths = []
        for vid_path in videos:
            vid_path = Path(vid_path)
            output_dir = output_folder if output_folder else vid_path.parent
            output_files = strategy.resolve_analyzed_file(
                output_dir, vid_path.stem, scorer
            )
            if output_files:
                latest_output = max(
                    output_files, key=lambda p: p.stat().st_mtime
                )
                output_paths.append(str(latest_output))
                self._logger.debug(f"DLC created: {latest_output}")
            else:
                self._warn_msg(
                    f"No DLC output found for {vid_path.stem} in {output_dir}"
                )

        if not output_paths:
            self._err_msg(f"No output files created for videos: {videos}")

        self._info_msg(f"Inference complete. Output files: {output_paths}")
        return output_paths if len(output_paths) != 1 else output_paths[0]

    def run_sleap_inference(
        self,
        model_info: dict,
        video_path: Union[Path, str, list],
        destfolder: Union[Path, str, None] = None,
        **kwargs,
    ) -> Union[str, list]:
        """Run SLEAP inference on video(s).

        Parameters
        ----------
        model_info : dict
            Model table entry; ``model_path`` must point to a SLEAP model
            directory (contains ``training_config.json`` and
            ``best_model.h5`` or ``best_model``).
        video_path : Union[Path, str, list]
            Path(s) to video file(s) for inference.
        destfolder : Union[Path, str, None], optional
            Destination folder for output files. If None, saves alongside
            the video, by default None.
        **kwargs
            Forwarded to sleap-nn's ``run_inference``; relevant keys are
            ``batch_size``, ``peak_threshold``, ``integral_patch_size``, and
            ``device``.

        Returns
        -------
        Union[str, list]
            Path(s) to ``.analysis.h5`` file(s) produced by SLEAP. Falls
            back to ``.predictions.slp`` path if h5 export is unavailable.
            Names derive from the converted mp4, not the registered video.

        Raises
        ------
        FileNotFoundError
            If any video path or the model directory does not exist.
        ImportError
            If sleap-io is absent, or if sleap-nn provides ``run_inference``
            at neither supported module path.

        Notes
        -----
        Uses the PyTorch ``sleap-nn`` backend (SLEAP >= 1.5). Legacy
        TensorFlow model directories (``best_model.h5`` +
        ``training_config.json``) are loaded by converting the UNet weights
        to PyTorch automatically. The ``.analysis.h5`` is written via
        ``sleap_io.save_analysis_h5``, the path that also generates the test
        fixtures (see ``tests/_data/sleap/make_real_analysis_h5.py``).
        """
        if not isinstance(video_path, (list, tuple)):
            video_path = [video_path]

        for vp in video_path:
            if not Path(vp).exists():
                raise FileNotFoundError(f"Video not found: {vp}")

        model_path = resolve_model_path(model_info["model_path"])
        if not model_path.exists():
            raise FileNotFoundError(
                f"SLEAP model directory not found: {model_path}"
            )

        # Deferred import, as in the DLC path, to avoid startup cost.
        try:
            import sleap_io
        except ImportError as e:
            raise ImportError(
                "SLEAP (sleap-nn + sleap-io) is required for inference. "
                "Install with:\n"
                "  pip install '.[sleap]'\n"
                "or in a dedicated environment:\n"
                "  mamba env create -f environments/environment_sleap.yml"
            ) from e

        # Tool-specific entry-point resolution lives on the strategy, beside
        # SLEAP's other naming rules.
        from spyglass.position.utils.tool_strategies import (
            ToolStrategyFactory,
        )

        run_inference = ToolStrategyFactory.create_strategy(
            "SLEAP"
        ).resolve_run_inference()

        # Only forward parameters that run_inference accepts.
        infer_kwargs = {
            k: kwargs[k]
            for k in (
                "batch_size",
                "peak_threshold",
                "integral_patch_size",
                "device",
            )
            if k in kwargs
        }
        infer_kwargs.setdefault("device", "auto")

        # sleap-io raises "Unknown video file type" on a raw .h264 stream, so
        # convert first -- the DLC path does the same, above. Load mode must
        # look for the converted file's name, not the registered video's.
        from spyglass.position.utils.general import ensure_mp4
        from spyglass.settings import pose_video_dir

        video_path = ensure_mp4([str(vp) for vp in video_path], pose_video_dir)

        self._info_msg(f"Running SLEAP inference with model {model_path}")

        output_paths = []
        for vp in video_path:
            vp = Path(vp)
            output_folder = Path(destfolder) if destfolder else vp.parent
            output_folder.mkdir(parents=True, exist_ok=True)

            slp_path = output_folder / f"{vp.stem}.predictions.slp"
            h5_path = output_folder / f"{vp.stem}.analysis.h5"

            self._info_msg(f"Running SLEAP inference on {vp}")
            labels = run_inference(
                data_path=str(vp),
                model_paths=[str(model_path)],
                output_path=str(slp_path),
                make_labels=True,
                **infer_kwargs,
            )
            # run_inference writes the .slp; reload if it did not return Labels.
            if labels is None:
                labels = sleap_io.load_file(str(slp_path))

            # Export analysis h5 (preferred downstream format).
            sleap_io.save_analysis_h5(labels, str(h5_path))

            if h5_path.exists():
                output_paths.append(str(h5_path))
                self._info_msg(f"SLEAP analysis created: {h5_path}")
            elif slp_path.exists():
                output_paths.append(str(slp_path))
                self._warn_msg(
                    f"Analysis h5 not created; falling back to: {slp_path}"
                )
            else:
                self._warn_msg(f"No SLEAP output found for {vp}")

        self._info_msg(
            f"SLEAP inference complete. Output files: {output_paths}"
        )
        return output_paths if len(output_paths) != 1 else output_paths[0]


class NDXPoseBuilder(BaseMixin):
    """Handles building ndx-pose NWB structures."""

    def build_pose_estimation(
        self,
        pose_df: pd.DataFrame,
        bodyparts: list,
        scorer: str,
        model_id: str,
        skeleton_edges: list = None,
        description: str = None,
        original_videos: list = None,
        timestamps: np.ndarray = None,
        source_software: str = "DeepLabCut",
        unit: str = "cm",
        name: str = "PoseEstimation",
        skeleton_name: str = None,
        confidence_definition: str = None,
    ) -> tuple:
        """Build ndx-pose PoseEstimation and Skeleton from DLC DataFrame.

        Parameters
        ----------
        pose_df : pd.DataFrame
            DLC output DataFrame with MultiIndex columns
        bodyparts : list
            List of bodypart names
        scorer : str
            Scorer/model name from DLC output
        model_id : str
            Model identifier for naming
        skeleton_edges : list, optional
            List of [bodypart1, bodypart2] edge pairs
        description : str, optional
            Description for PoseEstimation object
        original_videos : list, optional
            List of original video identifiers
        timestamps : np.ndarray, optional
            Per-frame timestamps in seconds (required)
        source_software : str, optional
            Source software name for ndx-pose metadata, by default
            "DeepLabCut".
        unit : str, optional
            Coordinate unit stored in each PoseEstimationSeries, by default
            "cm".  Use "pixels" when coordinates have not been converted.
        name : str, optional
            Name of the PoseEstimation NWB object, by default "PoseEstimation".
            Pass a unique name per camera when storing several in one file.
        skeleton_name : str, optional
            Name of the Skeleton NWB object.  Defaults to
            ``f"skeleton_{model_id}"``; pass a unique name per camera to avoid
            collisions when several pose objects share one file.
        confidence_definition : str, optional
            What the confidence numbers mean, stored on every series. Defaults
            to the DLC likelihood. Pass the writing tool's
            ``PoseToolStrategy.confidence_definition``: SLEAP scores are
            confidence-map peaks and run above 1.

        Returns
        -------
        tuple
            (pose_estimation, skeleton) ndx-pose objects
        """
        if ndx_pose is None:  # pragma: no cover
            raise ImportError(  # pragma: no cover
                "ndx-pose is required to build pose structures. "
                "Install with: pip install ndx-pose>=0.2.0"
            )

        bp_index = {bp: i for i, bp in enumerate(bodyparts)}
        if skeleton_edges:
            edge_indices = [
                [bp_index[a], bp_index[b]]
                for a, b in skeleton_edges
                if a in bp_index and b in bp_index
            ]
            edge_array = (
                np.array(edge_indices, dtype="uint8")
                if edge_indices
                else np.array([], dtype="uint8").reshape(0, 2)
            )
        else:
            edge_array = np.array([], dtype="uint8").reshape(0, 2)

        skeleton = ndx_pose.Skeleton(
            name=skeleton_name or f"skeleton_{model_id}",
            nodes=bodyparts,
            edges=edge_array,
        )

        if timestamps is None:
            raise ValueError(
                "Real video timestamps are required for build_pose_estimation. "
                "Pass timestamps fetched from VideoFile.fetch_nwb()[0]"
                "['video_file'].timestamps."
            )
        if len(timestamps) != len(pose_df):
            raise ValueError(
                f"Timestamp length {len(timestamps)} does not match pose "
                f"frame count {len(pose_df)}; check video/pose alignment."
            )

        pose_series_list = []
        for bodypart in bodyparts:
            x = pose_df[(scorer, bodypart, "x")].values
            y = pose_df[(scorer, bodypart, "y")].values
            likelihood = pose_df[(scorer, bodypart, "likelihood")].values
            pose_data = np.column_stack([x, y])

            series = ndx_pose.PoseEstimationSeries(
                name=f"{bodypart}_pose",
                description=f"Pose estimation for {bodypart}",
                data=pose_data,
                unit=unit,
                reference_frame="(0,0) is top-left corner",
                timestamps=timestamps,
                confidence=likelihood,
                confidence_definition=(
                    confidence_definition or "DLC likelihood score"
                ),
            )
            pose_series_list.append(series)

        pose_estimation = ndx_pose.PoseEstimation(
            name=name,
            pose_estimation_series=pose_series_list,
            description=description or f"Pose estimation from model {model_id}",
            original_videos=original_videos or [],
            source_software=source_software,
            skeleton=skeleton,
            scorer=scorer,
        )

        return pose_estimation, skeleton

    def build_3d_pose_estimation(
        self,
        pose_3d_df: pd.DataFrame,
        bodyparts: list,
        timestamps: np.ndarray,
        model_id: str,
        skeleton_edges: list = None,
        name: str = "PoseEstimation_3d",
        description: str = "3D triangulated pose (rig coordinates, metres)",
        unit: str = "metres",
    ) -> tuple:
        """Build a 3-D ndx-pose PoseEstimation from a triangulated DataFrame.

        Parameters
        ----------
        pose_3d_df : pd.DataFrame
            3-level MultiIndex ``(scorer, bodypart, coord)`` DataFrame with
            ``x``, ``y``, ``z``, ``likelihood`` columns. ``scorer`` is
            typically ``"triangulated"``.
        bodyparts : list
            Ordered bodypart names.
        timestamps : np.ndarray
            Per-frame timestamps in seconds.
        model_id : str
            Model identifier used for skeleton naming.
        skeleton_edges : list, optional
            Edge pairs for the skeleton.
        name : str, optional
            Name of the PoseEstimation NWB object.
        description : str, optional
            Free-text description.
        unit : str, optional
            Coordinate unit, default ``"metres"``.

        Returns
        -------
        tuple
            ``(pose_estimation, skeleton)`` ndx-pose objects.
        """
        if ndx_pose is None:  # pragma: no cover
            raise ImportError(  # pragma: no cover
                "ndx-pose is required. Install with: pip install ndx-pose>=0.2.0"
            )

        scorer = pose_3d_df.columns.get_level_values(0)[0]

        bp_index = {bp: i for i, bp in enumerate(bodyparts)}
        if skeleton_edges:
            edge_indices = [
                [bp_index[a], bp_index[b]]
                for a, b in skeleton_edges
                if a in bp_index and b in bp_index
            ]
            edge_array = (
                np.array(edge_indices, dtype="uint8")
                if edge_indices
                else np.array([], dtype="uint8").reshape(0, 2)
            )
        else:
            edge_array = np.array([], dtype="uint8").reshape(0, 2)

        skeleton = ndx_pose.Skeleton(
            name=f"skeleton_{model_id}_3d",
            nodes=bodyparts,
            edges=edge_array,
        )

        pose_series_list = []
        for bp in bodyparts:
            x = pose_3d_df[(scorer, bp, "x")].values
            y = pose_3d_df[(scorer, bp, "y")].values
            z = pose_3d_df[(scorer, bp, "z")].values
            likelihood = pose_3d_df[(scorer, bp, "likelihood")].values
            pose_data = np.column_stack([x, y, z])

            series = ndx_pose.PoseEstimationSeries(
                name=f"{bp}_pose",
                description=f"3D pose estimation for {bp}",
                data=pose_data,
                unit=unit,
                reference_frame="rig_origin",
                timestamps=timestamps,
                confidence=likelihood,
                confidence_definition="triangulation quality (0=bad, 1=good)",
            )
            pose_series_list.append(series)

        pose_estimation = ndx_pose.PoseEstimation(
            name=name,
            pose_estimation_series=pose_series_list,
            description=description,
            original_videos=[],
            source_software="triangulation",
            skeleton=skeleton,
            scorer=scorer,
        )
        return pose_estimation, skeleton

    def store_to_nwb(
        self, pose_estimation, skeleton, analysis_abs_path: Union[Path, str]
    ) -> None:
        """Store pose estimation data to NWB file.

        Parameters
        ----------
        pose_estimation : ndx_pose.PoseEstimation
            Pose estimation object
        skeleton : ndx_pose.Skeleton
            Skeleton object
        analysis_abs_path : Union[Path, str]
            Absolute path to analysis NWB file
        """
        import pynwb

        with pynwb.NWBHDF5IO(
            path=str(analysis_abs_path), mode="a", load_namespaces=True
        ) as nwb_io:
            nwbf = nwb_io.read()
            if "behavior" not in nwbf.processing:
                behavior_module = nwbf.create_processing_module(
                    name="behavior",
                    description="Behavioral pose estimation data",
                )
            else:
                behavior_module = nwbf.processing["behavior"]

            # A single NWB file may hold several pose objects (e.g. one per
            # camera plus the 3D result).  ndx-pose stores all skeletons in one
            # ``Skeletons`` container, so append to it when it already exists
            # rather than creating a second container with the same name.
            if "Skeletons" in behavior_module.data_interfaces:
                behavior_module.data_interfaces["Skeletons"].add_skeletons(
                    [skeleton]
                )
            else:
                behavior_module.add(ndx_pose.Skeletons(skeletons=[skeleton]))
            behavior_module.add(pose_estimation)
            nwb_io.write(nwbf)

        self._logger.debug(
            f"Stored pose estimation in NWB: {analysis_abs_path}"
        )


def _populate_nwb_pose_estimation(
    nwbfile,
    df: pd.DataFrame,
    scorer: str,
    bodyparts: list,
    pose_estimation_name: str,
    dlc_output_path: Path,
    timestamps: np.ndarray,
) -> None:
    """Populate an NWBFile with a PoseEstimation object built from DLC data.

    Adds (or extends) the ``behavior`` processing module with a
    ``Skeletons`` container and a ``PoseEstimation`` container holding one
    ``PoseEstimationSeries`` per body-part.

    Parameters
    ----------
    nwbfile : pynwb.NWBFile
        Open NWB file to modify in-place.
    df : pd.DataFrame
        Multi-level DataFrame returned by ``parse_dlc_h5_output``.
    scorer : str
        DLC scorer/network name (top-level column label).
    bodyparts : list[str]
        Ordered list of body-part names.
    pose_estimation_name : str
        Name for the ``PoseEstimation`` NWB object.
    dlc_output_path : Path
        Source DLC output file (used for description strings).
    timestamps : np.ndarray
        Per-frame timestamps (seconds).
    """
    if ndx_pose is None:  # pragma: no cover
        raise ImportError(  # pragma: no cover
            "ndx-pose is required. Install with: pip install ndx-pose>=0.2.0"
        )

    if "behavior" not in nwbfile.processing:
        behavior_module = nwbfile.create_processing_module(
            name="behavior",
            description="Behavioral pose estimation data",
        )
    else:
        behavior_module = nwbfile.processing["behavior"]

    skeleton = ndx_pose.Skeleton(
        name=f"{pose_estimation_name}_skeleton",
        nodes=bodyparts,
        edges=np.array([], dtype="uint8").reshape(0, 2),
    )

    if "Skeletons" not in behavior_module.data_interfaces:
        behavior_module.add_data_interface(
            ndx_pose.Skeletons(skeletons=[skeleton])
        )
    else:
        behavior_module.data_interfaces["Skeletons"].skeletons.append(skeleton)

    pose_series_list = [
        ndx_pose.PoseEstimationSeries(
            name=f"{bp}_pose",
            description=f"Pose estimation for {bp}",
            data=np.column_stack(
                [
                    df[(scorer, bp, "x")].values,
                    df[(scorer, bp, "y")].values,
                ]
            ),
            unit="pixels",
            reference_frame="(0,0) is top-left corner",
            timestamps=timestamps,
            confidence=df[(scorer, bp, "likelihood")].values,
            confidence_definition="DLC likelihood score",
        )
        for bp in bodyparts
    ]

    behavior_module.add(
        ndx_pose.PoseEstimation(
            name=pose_estimation_name,
            pose_estimation_series=pose_series_list,
            description=f"Pose estimation from DLC: {dlc_output_path.name}",
            original_videos=[str(dlc_output_path.stem)],
            source_software="DeepLabCut",
            skeleton=skeleton,
            scorer=scorer,
        )
    )
