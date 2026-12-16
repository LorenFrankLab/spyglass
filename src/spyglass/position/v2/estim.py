"""DataJoint tables for pose estimation inference and pose output processing.

Typical workflow
----------------
1. Configure inference parameters and select a model + video group::

       PoseEstimParams.insert_params({...})          # or use default
       PoseEstimSelection().insert1({
           "model_id": ..., "vid_group_id": ...,
           "pose_estim_params_id": "default",
           "task_mode": "trigger", "output_dir": "/path/to/output"
       })
       PoseEstim().populate()

2. Configure pose processing (centroid, orientation, smoothing) and populate::

       PoseParams.insert_default()                   # or custom
       PoseSelection().insert1({
           **pose_estim_key, "pose_params_id": "default"
       })
       PoseV2().populate()

Results are registered in ``PositionOutput`` automatically and accessible via
``PositionOutput.fetch1_dataframe()``.
"""

import dataclasses
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import datajoint as dj
import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO

from spyglass.common import AnalysisNwbfile
from spyglass.common.common_behav import VideoFile
from spyglass.position.utils.dlc_io import dedupe_warnings, parse_dlc_h5_output
from spyglass.position.utils.sleap_io import (
    parse_sleap_analysis_h5,
    resolve_sleap_analysis_h5,
)
from spyglass.position.utils.validation import (
    validate_centroid_params,
    validate_orientation_params,
    validate_smoothing_params,
)
from spyglass.position.utils.path_helpers import resolve_model_path
from spyglass.position.utils.protocols import (
    default_pk_name,
    hash_params,
)
from spyglass.position.v2.train import (
    BodyPart,
    Model,
    ModelParams,
    ModelSelection,
    Skeleton,
)
from spyglass.position.v2.utils.device import resolve_cuda_device
from spyglass.position.v2.utils.nwb_io import (
    NDXPoseBuilder,
    PoseInferenceRunner,
    _populate_nwb_pose_estimation,
    check_gpu_available,
)
from spyglass.position.v2.utils.params import (
    CentroidParams,
    OrientationParams,
    PoseParameterSet,
    SmoothingParams,
    format_pose_params,
)
from spyglass.position.v2.utils.plotting import _plot_trajectory
from spyglass.position.v2.utils.pose_io import (
    canonicalize_pose_columns,
    pose_estimation_to_dataframe,
    to_merge_pose_layout,
)
from spyglass.position.v2.video import VidFileGroup
from spyglass.settings import pose_output_dir
from spyglass.utils import SpyglassMixin, logger
from spyglass.utils.dj_helper_fn import accept_divergence
from spyglass.utils.nwb_helper_fn import get_nwb_file

# ----------------------------- Optional imports ------------------------------
try:
    import ndx_pose
except ImportError:  # pragma: no cover
    ndx_pose = None  # pragma: no cover

# TODO: Rename to a shared prefix before release
schema = dj.schema("cbroz_position_v3_estim")


@schema
class PoseEstimParams(SpyglassMixin, dj.Lookup):
    """Parameters for pose estimation inference.

    Stores tool-specific inference parameters (e.g. ``batch_size``) as
    reusable named parameter sets. The compute ``device`` is not stored
    here. It is a runtime selection passed as
    ``PoseEstim().populate(..., make_kwargs={"device": ...})``, so identical
    parameter sets stay one row.

    Attributes
    ----------
    pose_estim_params_id : str
        Unique identifier for this parameter set (max 32 chars)
    params : json
        Tool-specific inference parameters dict
    params_hash : str
        Hash of params for deduplication
    """

    definition = """
    pose_estim_params_id: varchar(32)
    ---
    params: json          # tool-specific inference params
    params_hash: varchar(64)  # hash of parameters
    unique index (params_hash)
    """

    default_params = {}
    contents = [
        (
            "default",
            default_params,
            hash_params(default_params),
        ),
    ]

    @classmethod
    def insert_params(
        cls,
        params,
        params_id=None,
        skip_duplicates=True,
    ):
        """Insert a new inference parameter set.

        Parameters
        ----------
        params : dict
            Tool-specific inference parameters (e.g. ``batch_size``). The
            compute ``device`` is a runtime ``populate`` kwarg. Do not put it
            here.
        params_id : str, optional
            Name for this parameter set. If None, auto-generated using
            default_pk_name convention, by default None
        skip_duplicates : bool, optional
            Skip if entry already exists, by default True

        Returns
        -------
        dict
            Key with pose_estim_params_id
        """
        params_hash = hash_params(params)

        # Check if params already exist by hash
        existing = cls() & {"params_hash": params_hash}
        if existing:
            return existing.fetch1("KEY")

        if params_id is None:  # Use `pep-{YYYYMMDD}`
            params_id = default_pk_name(prefix="pep", include_hash=False)

        key = {
            "pose_estim_params_id": params_id,
            "params": params,
            "params_hash": params_hash,
        }
        cls.insert1(key, skip_duplicates=skip_duplicates)
        logger.info_msg(msg=f"Inserted PoseEstimParams: {params_id}")
        return {"pose_estim_params_id": params_id}


@schema
class PoseEstimSelection(SpyglassMixin, dj.Manual):
    """Selection table for pose estimation tasks.

    Pairs a trained Model with a VidFileGroup and inference parameters,
    specifying whether to trigger new inference or load existing results.

    Attributes
    ----------
    model_id : str
        Foreign key to Model table
    vid_group_id : str
        Foreign key to VidFileGroup table
    pose_estim_params_id : str
        Foreign key to PoseEstimParams table
    task_mode : enum
        'trigger' to run inference, 'load' to load existing tool-native output
        files (e.g. DLC .h5, SLEAP output) already on disk. Use 'load' when
        inference was run outside Spyglass but with a supported tool; use
        ``ImportedPose`` instead when results already exist in NWB format.
    output_dir : str
        Results directory (load: existing, trigger: destination)
    """

    definition = """
    -> Model
    -> VidFileGroup
    -> PoseEstimParams
    ---
    task_mode='trigger': enum('load', 'trigger')
    output_dir='': varchar(255)       # results dir
    """

    def insert(self, rows, **kwargs):
        """Insert inference tasks, each on a group inference can run as one row.

        Checked here rather than in ``insert1`` so a bulk insert carries the
        same guards. ``Table.insert1`` delegates to this method, so queuing
        one task is checked too. Each distinct group is checked once per call.

        Parameters
        ----------
        rows : sequence
            Entries to insert. Every dict carrying ``vid_group_id`` is
            checked.
        **kwargs
            Additional DataJoint insertion options.

        Raises
        ------
        ValueError
            If a video group does not resolve to exactly one ``Nwbfile``, or
            resolves to 2-D while holding more than one video.
        """
        checked = set()
        for row in rows:
            vid_group_id = (
                row.get("vid_group_id") if isinstance(row, dict) else None
            )
            if vid_group_id is None or vid_group_id in checked:
                continue
            self._check_inference_group(vid_group_id)
            checked.add(vid_group_id)

        super().insert(rows, **kwargs)

    @staticmethod
    def _check_inference_group(vid_group_id: str) -> None:
        """Refuse a video group inference cannot resolve to one pose table.

        ``VidFileGroup`` permits a multi-session group so one model can train
        across sessions (see ``ModelSelection``). Inference needs exactly one
        session, since ``PoseEstim``, ``PoseV2`` and ``PositionOutput`` each
        resolve a single ``nwb_file_name``. A group that resolves to 2-D
        needs exactly one video, since one row stores one pose table.

        Parameters
        ----------
        vid_group_id : str
            The group a task is being queued on.

        Raises
        ------
        ValueError
            If the group does not resolve to exactly one ``Nwbfile``, or
            resolves to 2-D while holding more than one video.

        Notes
        -----
        3-D is read through ``PoseEstim._is_3d_mode``, the same test
        ``make_compute`` branches on, so a group cannot queue as one shape and
        populate as the other.
        """
        try:
            VidFileGroup().get_nwb_file(vid_group_id)
        except ValueError as e:
            raise ValueError(
                f"Cannot queue pose estimation on video group "
                f"'{vid_group_id}': {e} Pose estimation requires a group "
                "whose videos all belong to one session. Multi-session "
                "groups are for model training (ModelSelection) only. "
                "Build a per-session group for inference, e.g. with "
                "PoseEstimSelection().insert_from_videofile()."
            ) from e

        group_key = {"vid_group_id": vid_group_id}
        if PoseEstim._is_3d_mode(group_key):
            return

        n_videos = len(VidFileGroup.File & group_key)
        if n_videos > 1:
            raise ValueError(
                f"Cannot queue 2-D pose estimation on video group "
                f"'{vid_group_id}': it holds {n_videos} videos. One row "
                "stores one pose table, and the 2-D path runs inference on "
                "every video in the group and then keeps whichever output "
                "file is newest by mtime. Queue one group per video, or make "
                "the group 3-D: give each file a distinct camera_index >= 0 "
                "and link a Calibration."
            )

    def insert_estimation_task(
        self,
        key,
        task_mode="trigger",
        params=None,
        output_dir=None,
        skip_duplicates=True,
    ):
        """Insert a pose estimation task.

        Parameters
        ----------
        key : dict
            Must include model_id and vid_group_id. May include
            pose_estim_params_id; if not, one is resolved from params.
        task_mode : str, optional
            'trigger' to run inference, 'load' to load existing results,
            by default 'trigger'
        params : dict, optional
            Tool-specific inference parameters (e.g. ``batch_size``). The
            compute ``device`` is a runtime ``populate`` kwarg. Do not put it
            here. Ignored if key already contains
            pose_estim_params_id.
        output_dir : str, optional
            Output directory. If None, inferred from model and video info
        skip_duplicates : bool, optional
            Keep an existing row that already matches the request, by default
            True. A row that *differs* prompts either way.

        Returns
        -------
        dict
            The primary key: ``model_id``, ``vid_group_id`` and
            ``pose_estim_params_id``. ``task_mode`` is deliberately absent --
            it is a secondary attribute, and returning it let a caller read
            back a mode the stored row does not hold.

        Raises
        ------
        ValueError
            If a row for this key already exists with a different
            ``task_mode`` or ``output_dir`` and the prompt to keep the stored
            value is declined. In test mode ``accept_divergence`` declines
            without prompting.

        Notes
        -----
        A differing row goes through ``accept_divergence``, as a divergent
        device or subject does, so keeping the stored row is a choice at the
        prompt rather than a delete. Accepting leaves the row untouched: the
        request is dropped, and populate runs what is stored.
        """
        # Resolve params to a PoseEstimParams entry
        if "pose_estim_params_id" not in key:
            params = params or {}
            params_key = PoseEstimParams.insert_params(
                params, skip_duplicates=True
            )
            key = {**key, **params_key}

        if output_dir is None:
            output_dir = self._infer_output_dir(key)

        if "vid_group_id" not in key:  # pragma: no cover
            raise ValueError(  # pragma: no cover
                "key must include 'vid_group_id'. "
                "Use VidFileGroup().insert1() to create a group first."
            )
        if not (
            VidFileGroup() & {"vid_group_id": key["vid_group_id"]}
        ):  # pragma: no cover
            raise ValueError(  # pragma: no cover
                f"VidFileGroup '{key['vid_group_id']}' not found. "
                "Create it first with VidFileGroup().insert1() or "
                "VidFileGroup.create_from_files()."
            )

        row = {
            **key,
            "task_mode": task_mode,
            "output_dir": str(output_dir),
        }
        pk = {k: key[k] for k in self.primary_key}

        existing = self & pk
        if existing:
            stored = existing.fetch1()
            for field in ("task_mode", "output_dir"):
                if stored[field] == row[field]:
                    continue
                if not accept_divergence(
                    field,
                    row[field],
                    stored[field],
                    self._test_mode,
                    self.camel_name,
                ):
                    raise ValueError(
                        f"A pose estimation task already exists for {pk} and "
                        f"its {field} is {stored[field]!r}, not the requested "
                        f"{row[field]!r}. The stored row is what populate "
                        "would run, so the request would be lost. Delete the "
                        "row and queue it again to change it."
                    )
            self._info_msg(
                "Pose estimation task already queued; nothing to insert."
            )
            return pk

        self.insert1(row, skip_duplicates=skip_duplicates)

        self._info_msg("Inserted entry into PoseEstimSelection")
        return pk

    def insert_from_videofile(
        self,
        model_id,
        videos=None,
        restriction=None,
        params=None,
        task_mode="trigger",
        output_dir=None,
        skip_duplicates=True,
    ):
        """Queue inference tasks directly from ``VideoFile`` keys/restriction.

        Convenience entry point for users who identify videos through the
        upstream ``VideoFile`` table rather than by path. One ``VidFileGroup``
        and one ``PoseEstimSelection`` task is created **per matched video**
        (single-camera inference). For multi-camera 3-D grouping, build the
        ``VidFileGroup`` explicitly (with ``camera_index``) and use
        :meth:`insert_estimation_task`.

        Parameters
        ----------
        model_id : str
            Trained ``Model`` to run.
        videos : dict or list[dict], optional
            One or more ``VideoFile`` key dicts. Mutually exclusive with
            *restriction*.
        restriction : dict or str, optional
            A DataJoint restriction applied to ``VideoFile``, e.g.
            ``{"nwb_file_name": "example_.nwb"}``. Mutually exclusive with
            *videos*.
        params : dict, optional
            Tool-specific inference params; resolved to one ``PoseEstimParams``
            entry shared by every queued task.
        task_mode : str, optional
            ``'trigger'`` (run inference) or ``'load'`` (read existing output),
            by default ``'trigger'``.
        output_dir : str, optional
            Output directory; inferred per task when None.
        skip_duplicates : bool, optional
            Skip tasks that already exist, by default True.

        Returns
        -------
        list[dict]
            One inserted ``PoseEstimSelection`` key per video.

        Raises
        ------
        ValueError
            If not exactly one of *videos*/*restriction* is given, or no
            ``VideoFile`` rows match the selector.
        """
        if (videos is None) == (restriction is None):
            raise ValueError(
                "Provide exactly one of 'videos' or 'restriction'."
            )

        selector = videos if videos is not None else restriction
        video_keys = (VideoFile & selector).fetch("KEY", as_dict=True)
        if not video_keys:
            raise ValueError(
                f"No VideoFile rows match: {selector!r}. "
                "Check the restriction against the VideoFile table."
            )

        # Resolve params once so every queued task shares one PoseEstimParams.
        params_key = PoseEstimParams.insert_params(
            params or {}, skip_duplicates=True
        )

        inserted = []
        for vkey in video_keys:
            description = "pose: " + ", ".join(
                f"{k}={v}" for k, v in vkey.items()
            )
            group_key = VidFileGroup().insert1(
                {"description": description, "files": [vkey]},
                skip_duplicates=True,
            )
            sel_key = self.insert_estimation_task(
                {"model_id": model_id, **group_key, **params_key},
                task_mode=task_mode,
                output_dir=output_dir,
                skip_duplicates=skip_duplicates,
            )
            inserted.append(sel_key)

        self._info_msg(
            f"Queued {len(inserted)} pose estimation task(s) for "
            f"model {model_id}."
        )
        return inserted

    @staticmethod
    def _infer_output_dir(key):
        """Infer output directory from model and video group info.

        The folder is not created here. ``make_compute`` creates it when
        trigger-mode inference is about to write into it, so a queued task
        that raises leaves nothing on disk.

        Parameters
        ----------
        key : dict
            Must include model_id and vid_group_id

        Returns
        -------
        str
            Inferred output directory path
        """
        model_id = key.get("model_id", "unknown_model")

        # Try to use the configured pose_output_dir
        base_dir = pose_output_dir
        if not base_dir:
            base_dir = Path.cwd() / "pose_estimation_output"

        output_dir = (
            Path(base_dir) / f"v2_{model_id}_{key.get('vid_group_id', '')}"
        )
        return str(output_dir)

    def _warn_suboptimal_model(self, chosen_model_id):
        """Best-effort nudge toward a better-scoring same-skeleton model.

        Warns (never blocks or raises) when an existing model for the same
        skeleton scores strictly better on the *same* comparable metric as the
        chosen model. Silent when the chosen model is already best, has no
        comparable metric, the best candidate uses a different metric, or on
        any lookup failure. An order is never fabricated.

        Parameters
        ----------
        chosen_model_id : str
            The model selected for this estimation task.
        """
        if not chosen_model_id:
            return
        try:
            skeleton_id = Model.skeleton_of(chosen_model_id)
            ranked = Model.rank_for_skeleton(skeleton_id)
        except Exception:
            return  # best-effort; a lookup failure never blocks selection

        chosen = next(
            (r for r in ranked if r.get("model_id") == chosen_model_id), None
        )
        if chosen is None or chosen.get("value") is None:
            return  # no comparable metric for the chosen model

        best = ranked[0]
        if best.get("model_id") == chosen_model_id:
            return  # chosen is already the best
        if best.get("metric") != chosen.get("metric"):
            return  # only same-metric comparisons count
        if best.get("value") is None or best.get("value") >= chosen["value"]:
            return  # not actually better

        self._warn_msg(
            f"A better-scoring model exists for this skeleton: "
            f"model_id='{best['model_id']}' "
            f"({best['metric']}={best['value']:g}) vs the chosen "
            f"{chosen['metric']}={chosen['value']:g}. To use it, pass "
            f"model_id='{best['model_id']}' in your selection key."
        )


@schema
class PoseEstim(SpyglassMixin, dj.Computed):
    """Pose estimation results from model inference on video files.

    Computed from PoseEstimSelection entries. Runs inference (trigger)
    or loads existing results (load), stores in NWB via AnalysisNwbfile.

    Uses helper classes for separation of concerns:
    - PoseInferenceRunner: DLC/SLEAP inference execution
    - NDXPoseBuilder: NWB serialization

    Attributes
    ----------
    model_id : str
        Foreign key via PoseEstimSelection -> Model
    vid_group_id : str
        Foreign key via PoseEstimSelection -> VidFileGroup
    analysis_file_name : str
        Foreign key to AnalysisNwbfile
    """

    definition = """
    -> PoseEstimSelection
    ---
    -> AnalysisNwbfile
    """

    # Dependency injection - default to real implementations
    # Tests can override these to inject stubs without unittest.mock.patch
    _inference_runner_cls = None  # Will be set to PoseInferenceRunner
    _nwb_builder_cls = None  # Will be set to NDXPoseBuilder

    @classmethod
    def _get_inference_runner_cls(cls):
        """Get the inference runner class, defaulting to PoseInferenceRunner."""
        if cls._inference_runner_cls is None:
            return PoseInferenceRunner
        return cls._inference_runner_cls

    @classmethod
    def _get_nwb_builder_cls(cls):
        """Get the NWB builder class, defaulting to NDXPoseBuilder."""
        if cls._nwb_builder_cls is None:
            return NDXPoseBuilder
        return cls._nwb_builder_cls

    def insert1(self, row, **kwargs):
        """Insert a single row, allowing direct inserts outside of populate.

        Defaults pose_estim_params_id to 'default' when not provided. Also
        creates a PoseEstimSelection entry (task_mode='load') if one doesn't
        already exist, so callers can insert with just {model_id, vid_group_id}.
        """
        kwargs.setdefault("allow_direct_insert", True)
        row = dict(row)
        row.setdefault("pose_estim_params_id", "default")

        sel_fields = ["model_id", "vid_group_id", "pose_estim_params_id"]
        sel_key = {k: row[k] for k in sel_fields if k in row}
        if len(sel_key) == 3 and not PoseEstimSelection() & sel_key:
            PoseEstimSelection().insert1(
                {**sel_key, "task_mode": "load", "output_dir": ""},
                skip_duplicates=True,
            )

        super().insert1(row, **kwargs)

    @staticmethod
    def load_dlc_output(
        dlc_output_path: Union[Path, str],
        nwb_file_name: Union[Path, str, None] = None,
        pose_estimation_name: str = "PoseEstimation",
        timestamps: np.ndarray = None,
    ) -> Path:
        """Load DLC inference output (h5 or csv) into NWB file with ndx-pose.

        Parameters
        ----------
        dlc_output_path : Union[Path, str]
            Path to DLC output file (.h5 or .csv)
        nwb_file_name : Union[Path, str, None], optional
            Name of NWB file to create/update. If None, generates a name based
            on the DLC output file, by default None
        pose_estimation_name : str, optional
            Name for the PoseEstimation object in NWB. Default: "PoseEstimation"
        timestamps : np.ndarray, optional
            Per-frame timestamps in seconds. Required unless the parsed DLC
            output carries a ``time`` index. Frame indices are never used as
            a fallback, so omitting both raises.

        Returns
        -------
        Path
            Path to the created/updated NWB file

        Raises
        ------
        ImportError
            If ndx-pose is not installed
        FileNotFoundError
            If dlc_output_path doesn't exist
        ValueError
            If the file format is not supported, or no timestamps are
            available from either ``timestamps`` or a ``time`` index

        Examples
        --------
        >>> # DLC output carries frame order only, so the timestamps come
        >>> # from the registered video's NWB.
        >>> stamps = (VideoFile & video_key).fetch_nwb()[0][
        ...     "video_file"
        ... ].timestamps[:]
        >>>
        >>> # Load DLC output into new NWB file
        >>> nwb_path = PoseEstim.load_dlc_output(
        ...     "video1DLC_resnet50_model_shuffle1_100.h5",
        ...     timestamps=stamps,
        ... )
        >>>
        >>> # Load into specific NWB file
        >>> nwb_path = PoseEstim.load_dlc_output(
        ...     "video1DLC_resnet50_model_shuffle1_100.h5",
        ...     nwb_file_name="analysis_20250101.nwb",
        ...     timestamps=stamps,
        ... )
        """
        if ndx_pose is None:  # pragma: no cover
            raise ImportError(  # pragma: no cover
                "ndx-pose is required to load DLC output into NWB. "
                "Install with: pip install ndx-pose>=0.2.0"
            )

        dlc_output_path = Path(dlc_output_path)
        if not dlc_output_path.exists():
            raise FileNotFoundError(f"DLC output not found: {dlc_output_path}")

        logger.debug(f"Loading DLC output: {dlc_output_path}")

        # Load DLC output data using consolidated parser
        df, scorer, bodyparts = parse_dlc_h5_output(dlc_output_path)

        logger.info_msg(
            f"DLC data: {len(bodyparts)} bodyparts, {len(df)} frames, "
            f"scorer: {scorer}"
        )

        # Determine NWB file path
        if nwb_file_name is None:
            nwb_file_name = (
                f"{dlc_output_path.stem}_analysis_{datetime.now():%Y%m%d}.nwb"
            )

        nwb_path = (
            Path(nwb_file_name)
            if Path(nwb_file_name).is_absolute()
            else dlc_output_path.parent / nwb_file_name
        )

        # Create or load NWB file
        if nwb_path.exists():
            logger.info_msg(f"Updating existing NWB file: {nwb_path}")
            io_mode = "r+"
        else:
            logger.info_msg(f"Creating new NWB file: {nwb_path}")
            io_mode = "w"

        # Resolve timestamps before opening the file (raises early on error)
        if df.index.name == "time":
            _timestamps = df.index.values
        elif timestamps is not None:
            _timestamps = timestamps
        else:
            raise ValueError(
                "No 'time' index in DLC output and no timestamps "
                "provided to load_dlc_output; refusing to fall back to "
                "frame indices. Pass timestamps fetched from the "
                "registered VideoFile NWB."
            )

        with NWBHDF5IO(
            str(nwb_path), mode=io_mode, load_namespaces=(io_mode != "w")
        ) as io:
            if io_mode == "r+":
                nwbfile = io.read()
            else:
                from pynwb import NWBFile

                nwbfile = NWBFile(
                    session_description=(
                        f"Pose estimation from DLC {dlc_output_path.name}"
                    ),
                    identifier=f"pose_{datetime.now():%Y%m%d%H%M%S}",
                    session_start_time=datetime.now(),
                )

            _populate_nwb_pose_estimation(
                nwbfile,
                df,
                scorer,
                bodyparts,
                pose_estimation_name,
                dlc_output_path,
                _timestamps,
            )
            io.write(nwbfile)

        logger.info_msg(f"DLC output loaded into NWB: {nwb_path}")
        return nwb_path

    @staticmethod
    def load_from_nwb(
        nwb_file_path: Union[Path, str],
        pose_estimation_name: str = None,
    ) -> dict:
        """Load pose estimation data from existing ndx-pose NWB file.

        This method validates and extracts metadata from NWB files that already
        contain ndx-pose PoseEstimation data, as written by SLEAP or by an
        earlier Spyglass run.

        Parameters
        ----------
        nwb_file_path : Union[Path, str]
            Path to NWB file containing ndx-pose PoseEstimation data
        pose_estimation_name : str, optional
            Name of specific PoseEstimation object to load. If None, uses the
            first PoseEstimation found, by default None

        Returns
        -------
        dict
            Dictionary with keys:
            - nwb_file_path: Path to the NWB file
            - pose_estimation_name: Name of the PoseEstimation object
            - bodyparts: List of bodypart names
            - n_frames: Number of frames
            - scorer: Scorer/software name
            - source_software: Source software (e.g., "DeepLabCut", "SLEAP")

        Raises
        ------
        ImportError
            If ndx-pose is not installed
        FileNotFoundError
            If nwb_file_path doesn't exist
        ValueError
            If NWB file doesn't contain valid ndx-pose data

        Examples
        --------
        >>> # Load pose data from SLEAP NWB file
        >>> metadata = PoseEstim.load_from_nwb("sleap_output.nwb")
        >>> print(f"Found {len(metadata['bodyparts'])} bodyparts")
        >>>
        >>> # Load specific PoseEstimation by name
        >>> metadata = PoseEstim.load_from_nwb(
        ...     "multi_pose.nwb",
        ...     pose_estimation_name="PoseEstimation_camera1"
        ... )
        """
        if ndx_pose is None:  # pragma: no cover
            raise ImportError(  # pragma: no cover
                "ndx-pose is required to load pose data from NWB. "
                "Install with: pip install ndx-pose>=0.2.0"
            )

        nwb_file_path = Path(nwb_file_path)
        logger.info_msg(f"Loading pose data from NWB: {nwb_file_path}")

        nwbfile = get_nwb_file(str(nwb_file_path))

        if "behavior" not in nwbfile.processing:  # pragma: no cover
            raise ValueError(  # pragma: no cover
                f"No behavior module in NWB file: {nwb_file_path}. "
                "Expected ndx-pose PoseEstimation data in behavior module."
            )

        behavior_module = nwbfile.processing["behavior"]

        # Find PoseEstimation objects
        pose_estimations = {
            name: obj
            for name, obj in behavior_module.data_interfaces.items()
            if isinstance(obj, ndx_pose.PoseEstimation)
        }

        if not pose_estimations:  # pragma: no cover
            raise ValueError(  # pragma: no cover
                f"No PoseEstimation objects found in NWB: {nwb_file_path}. "
                "File must contain ndx-pose.PoseEstimation data."
            )

        # Select PoseEstimation
        if pose_estimation_name is not None:
            if pose_estimation_name not in pose_estimations:  # pragma: no cover
                available = ", ".join(
                    pose_estimations.keys()
                )  # pragma: no cover
                raise ValueError(  # pragma: no cover
                    f"PoseEstimation '{pose_estimation_name}' not found in NWB."
                    f" Available: {available}"
                )
            pose_estimation = pose_estimations[pose_estimation_name]
            selected_name = pose_estimation_name
        else:
            selected_name = list(pose_estimations.keys())[0]
            pose_estimation = pose_estimations[selected_name]
            if len(pose_estimations) > 1:
                logger.warn_msg(
                    f"Multiple PoseEstimation objects found. "
                    f"Using '{selected_name}'. "
                    f"Available: {', '.join(pose_estimations.keys())}"
                )

        scorer = getattr(pose_estimation, "scorer", "unknown")
        source_software = getattr(pose_estimation, "source_software", "unknown")

        bodyparts = []
        n_frames = None

        for series in pose_estimation.pose_estimation_series.values():
            bodypart = series.name.replace("_pose", "")
            bodyparts.append(bodypart)
            if n_frames is None:
                n_frames = series.data.shape[0]

        metadata = {
            "nwb_file_path": nwb_file_path,
            "pose_estimation_name": selected_name,
            "bodyparts": bodyparts,
            "n_frames": n_frames,
            "scorer": scorer,
            "source_software": source_software,
        }

        logger.info_msg(
            f"Loaded pose data: {len(bodyparts)} bodyparts, {n_frames} frames, "
            f"source: {source_software}"
        )

        return metadata

    def fetch1_dataframe(self):
        """Fetch pose estimation data as a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            Pose data with MultiIndex columns ``(scorer, bodyparts,
            coords)`` where coords are [x, y, likelihood], or [x, y, z,
            likelihood] for a 3-D entry. ``PoseV2.fetch_pose_dataframe``
            drops the scorer level, which is what the merge table hands
            back. x and y units are **centimetres**
            (converted from pixels using the camera's meters_per_pixel
            calibration during ``make()``).  Likelihood is dimensionless.

        Raises
        ------
        ImportError
            If ndx-pose is not installed
        """
        pose_estimation, scorer, is_3d = self._fetch_pose_estimation()

        # Resolve tool-native series names to the canonical BodyPart namespace
        # on read, so a tool's own spelling yields canonical names
        # downstream.
        canon_map = BodyPart.canon_map()
        df = pose_estimation_to_dataframe(
            pose_estimation, scorer, is_3d, canon_map
        )

        self._logger.debug(
            f"Fetched {len(df)} frames of pose data (3d={is_3d})"
        )

        return df

    def coordinate_unit(self) -> str:
        """The unit this row's stored pose coordinates carry.

        Returns
        -------
        str
            ``'cm'`` where the camera's ``meters_per_pixel`` scaled the
            coordinates, ``'pixels'`` where the camera recorded none.

        Notes
        -----
        Read from the object :meth:`fetch1_dataframe` reads, which for a 3-D
        row is the triangulated one in cm rather than the per-camera objects
        beside it in pixels.
        """
        pose_estimation, _, _ = self._fetch_pose_estimation()
        series = list(pose_estimation.pose_estimation_series.values())
        return series[0].unit

    def _fetch_pose_estimation(self) -> tuple:
        """Open this row's analysis NWB and select its PoseEstimation object.

        Returns
        -------
        tuple of (ndx_pose.PoseEstimation, str, bool)
            The object the read path uses, its scorer label, and whether it
            holds 3-D coordinates.

        Raises
        ------
        ImportError
            If ndx-pose is not installed.
        ValueError
            If the file holds no ``behavior`` module or no ``PoseEstimation``.
        """
        if ndx_pose is None:  # pragma: no cover
            raise ImportError(  # pragma: no cover
                "ndx-pose is required to fetch pose data. "
                "Install with: pip install ndx-pose>=0.2.0"
            )

        nwb_file_name = self.fetch1("analysis_file_name")
        self._logger.debug("Fetching pose data from NWB: %s", nwb_file_name)

        # `fetch_nwb` resolves the path through Spyglass, which handles
        # DANDI streaming, logging and caching.
        nwb_data = self.fetch_nwb("analysis_file_name")[0]
        nwbfile = get_nwb_file(nwb_data["nwb2load_filepath"])

        if "behavior" not in nwbfile.processing:
            raise ValueError(
                f"No behavior module in NWB: {nwb_file_name}. "
                "The analysis file may be corrupted or was created by an "
                "older pipeline. Delete the PoseEstim entry and re-populate: "
                "``(PoseEstim & key).delete(); populate(key)``"
            )

        behavior_module = nwbfile.processing["behavior"]

        # Find PoseEstimation objects
        pose_estimations = {
            name: obj
            for name, obj in behavior_module.data_interfaces.items()
            if isinstance(obj, ndx_pose.PoseEstimation)
        }

        if not pose_estimations:
            raise ValueError(
                f"No PoseEstimation in NWB: {nwb_file_name}. "
                "Expected an ndx-pose PoseEstimation object in the behavior "
                "processing module. Delete the PoseEstim entry and "
                "re-populate: ``(PoseEstim & key).delete(); populate(key)``"
            )

        # Use first PoseEstimation (or could select by name)
        pose_estimation = list(pose_estimations.values())[0]
        scorer = getattr(pose_estimation, "scorer", "DLC_scorer")

        # Prefer the 3D object when available (produced by _make_3d).
        pose_3d = pose_estimations.get("PoseEstimation_3d")
        if pose_3d is not None:
            pose_estimation = pose_3d
            scorer = "triangulated"
            is_3d = True
        else:
            is_3d = False

        return pose_estimation, scorer, is_3d

    @staticmethod
    def _model_info_with_params(model_info: dict, tool_params: dict) -> dict:
        """Fold the ``ModelParams`` fields inference reads into a ``Model`` row.

        Parameters
        ----------
        model_info : dict
            Row fetched from ``Model``.
        tool_params : dict
            ``ModelParams.params`` for that row's parameter set.

        Returns
        -------
        dict
            Copy of *model_info* carrying the zoo markers and the three
            identifiers that select a trained network.

        Notes
        -----
        ``Model`` declares none of these as columns; they reach it through
        ``ModelSelection`` and feed ``ModelParams.params_hash``.
        """
        tool_params = tool_params or {}
        return {
            **model_info,
            "superanimal_name": tool_params.get("superanimal_name"),
            "zoo_backbone": tool_params.get("zoo_backbone"),
            "shuffle": tool_params.get("shuffle", 1),
            "trainingsetindex": tool_params.get("trainingsetindex", 0),
            "model_prefix": tool_params.get("model_prefix", ""),
        }

    def make_fetch(self, key, device=None):
        """Read every upstream input needed for pose estimation.

        Read-only. DataJoint re-runs this method inside the transaction and
        ``DeepHash``es the result, which verifies upstream data did not change
        during ``make_compute``. Every query for both the 2D and 3D paths is
        resolved here.

        Parameters
        ----------
        key : dict
            Primary key from PoseEstimSelection
        device : str, optional
            Compute device for inference (e.g. ``"cuda:0"``, ``"cpu"``).
            A runtime selection, not a stored or hashed parameter. It is
            folded into a copy of the fetched inference params and never
            persisted, so identical parameter sets stay one row. Pass it via
            ``populate``'s
            ``make_kwargs``, e.g.
            ``PoseEstim().populate(sel_key, make_kwargs={"device": "cuda:0"})``.
            DataJoint routes ``make_kwargs`` to ``make_fetch`` only, so the
            value is folded into ``inference_params`` here.  When ``None``
            (default), the tool auto-selects a device.

        Returns
        -------
        list
            ``[fetched]``, a single dict consumed by :meth:`make_compute`.

        Raises
        ------
        ValueError
            If the VidFileGroup has no registered Nwbfile parent.
        """
        if ndx_pose is None:  # pragma: no cover
            raise ImportError(  # pragma: no cover
                "ndx-pose is required for pose estimation. "
                "Install with: pip install ndx-pose>=0.2.0"
            )

        # Fetch selection entry
        task_mode, output_dir = (PoseEstimSelection & key).fetch1(
            "task_mode", "output_dir"
        )

        # Fetch model info to determine tool type (use only model_id)
        model_key = {"model_id": key["model_id"]}
        model_info = (Model() & model_key).fetch1()
        model_params_key = {
            "model_params_id": model_info["model_params_id"],
            "tool": model_info["tool"],
        }
        tool_info = (ModelParams() & model_params_key).fetch1()
        tool = tool_info["tool"]

        # Zoo models have no DLC project, so they cannot go through
        # `analyze_videos`. Carry the marker set at import on the row that
        # already reaches the inference runner, rather than re-querying
        # ModelParams deeper in the stack (make_compute performs no DB reads).
        model_info = self._model_info_with_params(
            model_info, tool_info.get("params")
        )

        # Fetch inference params from PoseEstimParams
        inference_params = (PoseEstimParams & key).fetch1("params")
        inference_params = inference_params or {}

        # Device is a runtime override, not a stored/hashed param: inject it
        # into a copy so the persisted inference params are never mutated.
        if device is not None:
            inference_params = {**inference_params, "device": device}

        # Resolve video paths (needed for trigger mode inference)
        video_paths = []
        for vf_key in (VidFileGroup.File & key).fetch("KEY"):
            vf_entry = (VideoFile & vf_key).fetch1()
            if vf_entry.get("path"):
                video_paths.append(vf_entry["path"])

        # Resolve nwb_file_name via the VidFileGroup → Session link, failing
        # fast (before any expensive I/O) if it does not resolve to exactly
        # one. PoseEstimSelection.insert1 already gates this; the check
        # remains for rows written by other means. Keep the underlying cause:
        # a group spanning two sessions and a group whose videos were never
        # registered need distinguishable messages.
        try:
            nwb_file_name = VidFileGroup().get_nwb_file(key["vid_group_id"])[
                "nwb_file_name"
            ]
        except ValueError as e:
            if "Expected exactly 1 common NWB file" in str(e):
                raise ValueError(
                    f"Cannot store pose estimation: {e} Pose estimation "
                    "requires a single-session video group; multi-session "
                    "groups are for model training only."
                ) from e
            raise ValueError(
                "Cannot store pose estimation: no registered Nwbfile linked "
                f"to VidFileGroup '{key['vid_group_id']}'. Ensure the video "
                "files in this group are registered in VideoFile and linked "
                "to a Session via TaskEpoch. Use "
                "VidFileGroup().get_nwb_file() to verify before populating."
            ) from e

        is_3d = self._is_3d_mode(key)

        fetched = {
            "task_mode": task_mode,
            "output_dir": output_dir,
            "tool": tool,
            "model_info": model_info,  # lets run_inference skip its own query
            "inference_params": inference_params,
            "video_paths": video_paths,
            "nwb_file_name": nwb_file_name,
            "is_3d": is_3d,
            "store_ctx": self._fetch_store_context(key),
        }

        if is_3d:
            fetched["ctx_3d"] = self._fetch_3d_context(key)
        else:
            fetched["cam_idxs"] = list(
                (VidFileGroup.File & key).fetch("camera_index")
            )
            fetched["has_calibration"] = bool(VidFileGroup.Calibration & key)
            fetched["canon_map"] = BodyPart.canon_map()
            fetched["meters_per_pixel"] = self._fetch_meters_per_pixel(key)

        return [fetched]

    def make_compute(self, key, fetched):
        """Run inference and assemble the pose data to be stored.

        Database-free: every query is resolved by :meth:`make_fetch`.  This is
        the long-running stage (GPU inference, triangulation) and runs outside
        the transaction, so it holds no table lock. Tool output is written to
        disk here; only database access is barred.

        Parameters
        ----------
        key : dict
            Primary key from PoseEstimSelection.
        fetched : dict
            Output of :meth:`make_fetch`.

        Returns
        -------
        list
            ``[fetched, computed]``, passed as positional arguments to
            :meth:`make_insert`.

        Raises
        ------
        ValueError
            If trigger mode is requested with no registered video files.
        FileNotFoundError
            If no tool output files can be located.
        RuntimeError
            If trigger mode requests a CUDA device that is not visible to
            PyTorch (see :func:`~spyglass.position.v2.utils.nwb_io.
            check_gpu_available`), or if no visible CUDA device has enough
            free memory (see :func:`~spyglass.position.v2.utils.device.
            resolve_cuda_device`).
        """
        task_mode = fetched["task_mode"]
        output_dir = fetched["output_dir"]
        tool = fetched["tool"]
        inference_params = dict(fetched["inference_params"])
        video_paths = fetched["video_paths"]

        # Consumed by the parser, not by the tool: pop it so it is never
        # forwarded into analyze_videos as an unknown kwarg.
        allow_multi_animal = bool(
            inference_params.pop("allow_multi_animal", False)
        )

        self._logger.debug(
            "PoseEstim.make_compute: "
            + f"tool={tool}, mode={task_mode}, output_dir={output_dir}"
        )

        if task_mode == "trigger":
            check_gpu_available(inference_params.get("device"))
            # A bare "cuda" means cuda:0 to PyTorch, which on a shared
            # multi-GPU host is an arbitrary pick that may be the one
            # saturated device (issue #1676). Resolve to the least-loaded
            # GPU at dispatch. Copied, not mutated in place: the fetched
            # params mirror a stored PoseEstimParams row, and the chosen
            # index is a runtime detail that must not leak back into it.
            resolved_device = resolve_cuda_device(
                inference_params.get("device")
            )
            if resolved_device != inference_params.get("device"):
                inference_params = {
                    **inference_params,
                    "device": resolved_device,
                }
            if output_dir:
                # The tool writes here. `_infer_output_dir` returns the
                # path without creating it.
                Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Branch: 3D triangulation vs standard 2D path.
        if fetched["is_3d"]:
            self._info_msg(
                "3D mode detected. Running per-camera triangulation."
            )
            return [
                fetched,
                self._compute_3d(
                    key,
                    fetched["ctx_3d"],
                    task_mode,
                    output_dir,
                    inference_params,
                    tool,
                    model_info=fetched["model_info"],
                ),
            ]

        # --- 2D path (single camera or multi-camera without calibration) ------

        if len(fetched["cam_idxs"]) > 1 and not fetched["has_calibration"]:
            # Not "the first camera": the output file is chosen by mtime
            # below. `PoseEstimSelection.insert` refuses such a group, so
            # this row predates that check or was written around it.
            self._warn_msg(
                "Multiple camera files and no Calibration entry. This row "
                "stores one pose table, taken from whichever output file is "
                "newest by mtime rather than from a named camera."
            )

        output_file_info = None
        if task_mode == "trigger":
            if not video_paths:
                raise ValueError(
                    f"No video files registered for vid_group_id="
                    f"{key['vid_group_id']}. Cannot trigger inference "
                    "without registered video files in VideoFile table."
                )
            model_key = {"model_id": key["model_id"]}
            destfolder = output_dir if output_dir else None
            output_file_info = self.run_inference(
                model_key,
                video_paths if len(video_paths) > 1 else video_paths[0],
                destfolder=destfolder,
                model_info=fetched["model_info"],
                tool=tool,
                **inference_params,
            )

        # Find output files using tool-specific logic, drop ``None``
        output_files = [
            f
            for f in self._find_output_files(
                tool,
                video_paths,
                output_dir,
                output_file_info,
                fetched["model_info"],
            )
            if f is not None
        ]

        if not output_files:
            raise FileNotFoundError(
                f"No output files found for {tool} inference. "
                f"Video paths: {video_paths}, output_dir: {output_dir}. "
                "For DLC, check that analyze_videos completed without error "
                "and that output_dir matches the destfolder used during "
                "inference. You can re-trigger by setting task_mode='trigger' "
                "in PoseEstimSelection and calling populate() again."
            )

        # Use the most recent output file
        primary_output_file = max(
            output_files, key=lambda p: Path(p).stat().st_mtime
        )
        self._info_msg(f"Loading {tool} output: {primary_output_file}")

        # Load pose data using tool-specific loader. Multi-animal output is
        # rejected unless the user opted in via inference params -- Spyglass
        # position derives one centroid/orientation per entry.
        pose_df, scorer, bodyparts = self._load_pose_data(
            tool,
            primary_output_file,
            allow_multi_animal=allow_multi_animal,
        )

        # Single boundary: reconcile tool-native names with the canonical
        # BodyPart namespace so every downstream stage speaks one spelling.
        pose_df, bodyparts = canonicalize_pose_columns(
            pose_df, bodyparts, fetched["canon_map"]
        )
        self._info_msg(
            f"Pose data: {len(bodyparts)} bodyparts, {len(pose_df)} frames, "
            f"scorer: {scorer}"
        )

        # Convert pixel coordinates to centimetres using camera calibration
        from spyglass.position.utils.pose_processing import convert_to_cm

        meters_per_pixel = fetched["meters_per_pixel"]
        if meters_per_pixel is None:
            self._info_msg(
                "No camera calibration; leaving coordinates in pixels"
            )
        else:
            self._info_msg(
                "Converting coordinates to cm "
                f"(meters_per_pixel={meters_per_pixel})"
            )
            pose_df = convert_to_cm(pose_df, meters_per_pixel)

        return [
            fetched,
            {"pose_df": pose_df, "bodyparts": bodyparts, "scorer": scorer},
        ]

    def make_insert(self, key, fetched, computed):
        """Write the analysis NWB file and insert the row.

        Runs inside a transaction. Every database write lives here,
        including ``AnalysisNwbfile.add``.

        Parameters
        ----------
        key : dict
            Primary key from PoseEstimSelection.
        fetched : dict
            Output of :meth:`make_fetch`.
        computed : dict
            Output of :meth:`make_compute`.
        """
        nwb_file_name = fetched["nwb_file_name"]
        store_ctx = fetched["store_ctx"]

        if fetched["is_3d"]:
            analysis_file_name = self._store_3d_estimation_nwb(
                key,
                computed["cam_dfs"],
                computed["cam_indices"],
                computed["pose_3d_df"],
                computed["bodyparts"],
                computed["scorer"],
                nwb_file_name,
                ctx=store_ctx,
            )
            self.insert1({**key, "analysis_file_name": analysis_file_name})
            self._logger.debug("PoseEstim (3D) entry inserted.")
            return

        analysis_file_name = self._store_estimation_nwb(
            key,
            computed["pose_df"],
            computed["bodyparts"],
            computed["scorer"],
            nwb_file_name,
            fetched["meters_per_pixel"],
            ctx=store_ctx,
        )
        self.insert1({**key, "analysis_file_name": analysis_file_name})
        self._logger.debug("PoseEstim entry inserted.")

    def _find_output_files(
        self,
        tool: str,
        video_paths: list,
        output_dir: str,
        output_file_info: Union[str, list, None] = None,
        model_info: dict = None,
    ) -> list:
        """Find output files using tool-specific strategy pattern.

        Parameters
        ----------
        tool : str
            Tool name (e.g., 'DLC')
        video_paths : list
            List of video file paths that were analyzed
        output_dir : str
            User-specified output directory (may be empty)
        output_file_info : Union[str, list, None]
            Output from run_inference (actual paths created)
        model_info : dict, optional
            ``Model`` row folded with its ``ModelParams`` fields, which names
            the scorer a load-mode lookup matches on.

        Returns
        -------
        list
            One entry per entry in ``video_paths``, with placeholder for video
            without output.
        """
        # Import strategy factory
        from spyglass.position.utils.tool_strategies import ToolStrategyFactory

        # Get strategy for this tool
        try:
            strategy = ToolStrategyFactory.create_strategy(tool)
        except ValueError as e:
            available_tools = ToolStrategyFactory.get_available_tools()
            raise ValueError(
                f"Tool '{tool}' not supported. Available: {available_tools}"
            ) from e

        # Use strategy's output file discovery
        return strategy.find_output_files(
            video_paths=video_paths,
            output_dir=output_dir,
            output_file_info=output_file_info,
            model_info=model_info,
        )

    def _load_pose_data(
        self, tool: str, output_file: str, allow_multi_animal: bool = False
    ):
        """Load pose data using tool-specific loaders.

        Parameters
        ----------
        tool : str
            Tool name (e.g., 'DLC', 'SLEAP')
        output_file : str
            Path to output file
        allow_multi_animal : bool, optional
            Accept DLC multi-animal output (an extra ``individuals`` column
            level, as every SuperAnimal / Model Zoo model emits). Default False.
            Carried from ``PoseEstimParams``; see
            :func:`~spyglass.position.utils.dlc_io.squeeze_individuals`.

        Returns
        -------
        tuple
            (pose_df, scorer, bodyparts) where pose_df has a 3-level
            MultiIndex (scorer, bodypart, coord) consistent with the DLC
            format expected by the rest of the pipeline.
        """
        if tool == "DLC":
            return parse_dlc_h5_output(
                output_file,
                return_metadata=True,
                allow_multi_animal=allow_multi_animal,
            )
        elif tool == "SLEAP":
            df_2level, scorer, bodyparts = parse_sleap_analysis_h5(
                resolve_sleap_analysis_h5(output_file), return_metadata=True
            )
            # Promote to 3-level MultiIndex (scorer, bodypart, coord) so the
            # downstream pipeline (convert_to_cm, build_pose_estimation, etc.)
            # works unchanged.
            df_2level.columns = pd.MultiIndex.from_tuples(
                [(scorer, bp, coord) for bp, coord in df_2level.columns],
                names=["scorer", "bodyparts", "coords"],
            )
            return df_2level, scorer, bodyparts
        else:
            raise ValueError(f"Unsupported tool for data loading: {tool}")

    def run_inference(
        self,
        model_key: dict,
        video_path: Union[Path, str, list],
        save_as_csv: bool = False,
        destfolder: Union[Path, str, None] = None,
        model_info: dict = None,
        tool: str = None,
        **kwargs,
    ) -> Union[str, list]:
        """Run pose estimation inference on video(s) using a trained model.

        Parameters
        ----------
        model_key : dict
            Primary key for the Model table entry (must include 'model_id')
        video_path : Union[Path, str, list]
            Path to video file(s) for inference
        save_as_csv : bool, optional
            Whether to save output as CSV, by default False
        destfolder : Union[Path, str, None], optional
            Destination folder for output files, by default None
        model_info : dict, optional
            Pre-fetched ``Model`` row.  Supplied by :meth:`make_compute` (via
            :meth:`make_fetch`) so the tri-part sequence performs no database
            reads outside ``make_fetch``.  When ``None`` (direct calls), the
            row is fetched here.
        tool : str, optional
            Pre-fetched tool name, paired with ``model_info``.
        **kwargs
            Additional parameters for underlying inference function

        Returns
        -------
        Union[str, list]
            Path(s) to output file(s)
        """
        if model_info is None or tool is None:
            if not Model() & model_key:
                raise ValueError(
                    f"Model not found in database: {model_key}. "
                    "Please import model first using Model.load()"
                )

            model_info = (Model() & model_key).fetch1()
            model_params_key = {
                "model_params_id": model_info["model_params_id"],
                "tool": model_info["tool"],
            }
            params_info = (ModelParams() & model_params_key).fetch1()
            tool = params_info["tool"]
            model_info = self._model_info_with_params(
                model_info, params_info.get("params")
            )

        self._logger.debug(f"Running inference with {tool} model: {model_key}")

        if tool == "DLC":
            runner = self._get_inference_runner_cls()()
            return runner.run_dlc_inference(
                model_info, video_path, save_as_csv, destfolder, **kwargs
            )
        elif tool == "SLEAP":
            runner = self._get_inference_runner_cls()()
            return runner.run_sleap_inference(
                model_info, video_path, destfolder, **kwargs
            )
        elif tool == "ndx-pose":
            raise NotImplementedError(
                "Inference from ndx-pose NWB files not yet supported. "
                "Please use the original DLC project for inference."
            )
        else:
            raise NotImplementedError(
                f"Inference not supported for tool: {tool}"
            )

    @staticmethod
    def _fetch_meters_per_pixel(key: dict) -> Optional[float]:
        """Fetch meters_per_pixel from the NWB CameraDevice for the group.

        Used only by the single-camera 2D path. The 3D triangulation path
        derives real-world coordinates directly from camera extrinsics and
        does not call this method.

        Returns None when the CameraDevice records no usable calibration,
        which leaves coordinates in pixels and stores them with unit
        ``'pixels'``. A value of zero or less counts as unusable: it would
        scale every coordinate to zero.

        Errors reading the NWB file are not caught. An unset settings
        directory or an unreadable path is a configuration problem, and
        substituting a scale factor for it would store pixel values labelled
        as centimetres.

        Parameters
        ----------
        key : dict
            Must include ``vid_group_id``.

        Returns
        -------
        float or None
            Metres represented by one pixel, or None if uncalibrated.

        Raises
        ------
        ValueError
            If no VideoFile entries exist for the group.
        """
        vf_keys = (VidFileGroup.File & key).fetch("KEY", as_dict=True)
        if not vf_keys:
            raise ValueError(
                f"No VideoFile entries found for vid_group_id="
                f"'{key['vid_group_id']}'. Cannot fetch meters_per_pixel."
            )
        # Deliberately not wrapped: a path or config failure here is broken
        # setup, not an uncalibrated camera, and must surface before
        # inference rather than becoming a fabricated scale factor.
        nwb_data = (VideoFile & vf_keys[0]).fetch_nwb()[0]
        device = getattr(nwb_data.get("video_file"), "device", None)
        recorded = getattr(device, "meters_per_pixel", None)

        if recorded is None or float(recorded) <= 0:
            logger.warn_msg(
                "No usable meters_per_pixel on the VideoFile CameraDevice "
                f"for vid_group_id='{key['vid_group_id']}' (got "
                f"{recorded!r}). Coordinates stay in pixels and are stored "
                "with unit 'pixels'. Expected for tutorial or bootstrap "
                "sessions without a calibrated camera."
            )
            return None

        return float(recorded)

    @staticmethod
    def _fetch_video_timestamps(key: dict) -> np.ndarray:
        """Fetch per-frame timestamps from the first VideoFile in the group.

        Parameters
        ----------
        key : dict
            Must include vid_group_id.

        Returns
        -------
        np.ndarray
            Per-frame timestamps in seconds.

        Raises
        ------
        ValueError
            If no VideoFile entries exist or timestamps cannot be retrieved.
        OSError
            If the NWB file cannot be read. ``FileNotFoundError`` from a
            missing file is one of these.
        """
        vf_keys = (VidFileGroup.File & key).fetch("KEY", as_dict=True)
        if not vf_keys:
            raise ValueError(
                f"No VideoFile entries found for vid_group_id="
                f"'{key['vid_group_id']}'. Cannot fetch real timestamps."
            )
        try:
            # hdmf warns once per legacy Device.model string, so one NWB
            # read yields several lines about a single schema fact.
            with dedupe_warnings():
                nwb_data = (VideoFile & vf_keys[0]).fetch_nwb()[0]
            ts = np.asarray(nwb_data["video_file"].timestamps)
        except (KeyError, AttributeError) as e:
            # Only a session whose NWB object IDs are synthetic falls back.
            # An OSError (an unreadable or absent file) and a TypeError (a
            # bad argument, an unset settings dir say) both propagate: the
            # frame-count fallback would answer either with a time base
            # starting at zero instead of at session time, which misaligns
            # pose against every other series in the session.
            logger.warning(
                f"NWB timestamp lookup failed for vid_group_id="
                f"'{key['vid_group_id']}' ({type(e).__name__}: {e}); "
                "falling back to video-file frame count."
            )
            ts = None  # fall through to video-file fallback below

        if ts is not None and len(ts) > 0:
            return ts

        # Fallback: derive timestamps from the actual video file (e.g. for
        # tutorial/bootstrap sessions whose NWB object IDs are synthetic).
        # Uses the already-converted mp4 (the same one DLC inference runs
        # on) via the shared ensure_mp4, not the raw registered
        # VideoFile.path directly: OpenCV reports a negative frame count for
        # a raw H.264 elementary stream rather than raising, which is why
        # ensure_mp4 and find_mp4 exist.
        video_path = (VideoFile & vf_keys[0]).fetch1("path")
        if video_path:
            try:
                from spyglass.position.utils.general import ensure_mp4
                from spyglass.settings import pose_video_dir

                countable_path = ensure_mp4([video_path], pose_video_dir)[0]

                import cv2

                cap = cv2.VideoCapture(str(countable_path))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                if n_frames > 0:
                    return np.arange(n_frames) / fps
            except Exception as e:
                # Video-file fallback failed; surface as a warning before the
                # ValueError below (which reports the overall failure).
                logger.warning(
                    f"Timestamp fallback via cv2 for video '{video_path}' "
                    f"failed: {e}"
                )

        raise ValueError(
            f"Could not fetch timestamps for vid_group_id="
            f"'{key['vid_group_id']}': NWB object lookup failed and "
            "video file fallback also failed."
        )

    @staticmethod
    def _is_3d_mode(key: dict) -> bool:
        """Return True when the group has ≥2 cameras with distinct indices ≥ 0 and a Calibration.

        Parameters
        ----------
        key : dict
            Must include ``vid_group_id``.

        Returns
        -------
        bool
        """
        file_rows = (VidFileGroup.File & key).fetch(
            "camera_index", as_dict=False
        )
        distinct_cams = [ci for ci in file_rows if ci >= 0]
        if len(set(distinct_cams)) < 2:
            return False
        return bool(VidFileGroup.Calibration & key)

    @staticmethod
    def _load_camera_calibrations(key: dict) -> dict:
        """Load per-camera calibration dicts from VidFileGroup → Calibration.

        Parameters
        ----------
        key : dict
            Must include ``vid_group_id``.

        Returns
        -------
        dict
            Mapping camera_index → ``{"intrinsics": dict, "extrinsics": dict}``.

        Raises
        ------
        ValueError
            If no calibration entry exists or a camera slot has no row.
        """
        from spyglass.position.v2.video import Calibration

        calib_link = VidFileGroup.Calibration & key
        if not calib_link:
            raise ValueError(
                f"No Calibration linked to vid_group_id='{key['vid_group_id']}'."
            )
        calib_key = calib_link.fetch1("KEY")
        cam_rows = (Calibration.Camera & calib_key).fetch(
            "camera_index", "intrinsics", "extrinsics", as_dict=True
        )
        return {
            r["camera_index"]: {
                "intrinsics": r["intrinsics"],
                "extrinsics": r["extrinsics"],
            }
            for r in cam_rows
        }

    def _fetch_store_context(self, key: dict) -> dict:
        """Collect the upstream metadata the NWB-store helpers need.

        Gathers every database read performed while building an analysis NWB
        file, so the tri-part ``make`` can resolve them all in
        :meth:`make_fetch` rather than inside the transaction.

        Parameters
        ----------
        key : dict
            Primary key from PoseEstimSelection.

        Returns
        -------
        dict
            ``model_info``, ``skeleton_edges``, ``video_paths``, and
            ``vid_timestamps``.
        """
        model_info = (
            Model * ModelParams & {"model_id": key["model_id"]}
        ).fetch1()
        # ModelParams carries a nullable skeleton_id, and both shipped
        # defaults leave it NULL. Skeleton's primary key is a varchar, so no
        # row can match: restricting on None finds nothing and fetch1 raises.
        skeleton_id = model_info["skeleton_id"]
        skeleton_edges = (
            (Skeleton & {"skeleton_id": skeleton_id}).fetch1().get("edges", [])
            if skeleton_id
            else []
        )

        return {
            "model_info": model_info,
            "skeleton_edges": skeleton_edges,
            # ndx-pose defines original_videos as video paths, so each
            # File row resolves to the path VideoFile registered for it.
            "video_paths": [
                path
                for vf_key in (VidFileGroup.File & key).fetch("KEY")
                if (path := (VideoFile & vf_key).fetch1("path"))
            ],
            "vid_timestamps": self._fetch_video_timestamps(key),
        }

    def _make_3d(
        self,
        key: dict,
        task_mode: str,
        output_dir: str,
        inference_params: dict,
        nwb_file_name: str,
        tool: str,
        video_paths: list,
    ) -> str:
        """Run multi-camera 3D triangulation and store results in NWB.

        Thin wrapper retained for direct calls: resolves the database context,
        runs :meth:`_compute_3d`, and stores the result.  The tri-part
        ``make`` calls those stages separately so the triangulation runs
        outside the transaction.

        Parameters
        ----------
        key : dict
            Primary key from PoseEstimSelection.
        task_mode, output_dir, inference_params, nwb_file_name, tool : ...
            As resolved in ``make_fetch()``.
        video_paths : list
            Video file paths (may be empty if task_mode != 'trigger').

        Returns
        -------
        str
            ``analysis_file_name`` for the created NWB file.
        """
        ctx_3d = self._fetch_3d_context(key)
        computed = self._compute_3d(
            key, ctx_3d, task_mode, output_dir, inference_params, tool
        )
        return self._store_3d_estimation_nwb(
            key,
            computed["cam_dfs"],
            computed["cam_indices"],
            computed["pose_3d_df"],
            computed["bodyparts"],
            computed["scorer"],
            nwb_file_name,
        )

    def _fetch_3d_context(self, key: dict) -> dict:
        """Collect per-camera database inputs for 3D triangulation.

        Parameters
        ----------
        key : dict
            Primary key from PoseEstimSelection.

        Returns
        -------
        dict
            ``cam_indices`` (sorted list), ``ci_to_video_path`` (camera_index →
            path), ``cam_calibrations``, and ``inference_p`` (PoseEstimParams
            ``params`` blob, defaulted to ``{}``).
        """
        file_rows = (VidFileGroup.File & key).fetch(
            "KEY", "camera_index", as_dict=True
        )
        cam_indices = sorted(
            {r["camera_index"] for r in file_rows if r["camera_index"] >= 0}
        )

        # Map camera_index → VideoFile key, then resolve each to a path.
        ci_to_vf = {
            r["camera_index"]: {
                k: v for k, v in r.items() if k != "camera_index"
            }
            for r in file_rows
            if r["camera_index"] >= 0
        }
        ci_to_video_path = {
            ci: (VideoFile & vf_key).fetch1().get("path", "")
            for ci, vf_key in ci_to_vf.items()
        }

        return {
            "cam_indices": cam_indices,
            "ci_to_video_path": ci_to_video_path,
            "cam_calibrations": self._load_camera_calibrations(key),
            "inference_p": (PoseEstimParams & key).fetch1("params") or {},
        }

    def _compute_3d(
        self,
        key: dict,
        ctx_3d: dict,
        task_mode: str,
        output_dir: str,
        inference_params: dict,
        tool: str,
        model_info: dict = None,
    ) -> dict:
        """Run per-camera inference and triangulate to 3D.

        Database-free when ``model_info`` is supplied: every query is then
        resolved by :meth:`_fetch_3d_context` and :meth:`make_fetch`.

        Parameters
        ----------
        key : dict
            Primary key from PoseEstimSelection.
        ctx_3d : dict
            Output of :meth:`_fetch_3d_context`.
        task_mode, output_dir, inference_params, tool : ...
            As resolved in ``make_fetch()``.
        model_info : dict, optional
            Pre-fetched ``Model`` row forwarded to :meth:`run_inference` so it
            skips its own query.  ``None`` (direct calls) lets it self-fetch.

        Returns
        -------
        dict
            ``cam_dfs``, ``cam_indices``, ``pose_3d_df``, ``bodyparts``,
            ``scorer``.
        """
        from spyglass.position.v2.utils.triangulation import triangulate_pose_df

        cam_indices = ctx_3d["cam_indices"]
        ci_to_video_path = ctx_3d["ci_to_video_path"]

        cam_dfs: dict = {}
        cam_bodyparts: list = []
        cam_scorer: str = "triangulated"

        for ci in cam_indices:
            cam_video_path = ci_to_video_path[ci]

            # Run or find per-camera output.
            cam_output_info = None
            if task_mode == "trigger" and cam_video_path:
                model_key = {"model_id": key["model_id"]}
                cam_output_info = self.run_inference(
                    model_key,
                    cam_video_path,
                    destfolder=output_dir or None,
                    model_info=model_info,
                    tool=tool if model_info is not None else None,
                    **inference_params,
                )

            cam_outputs = [
                f
                for f in self._find_output_files(
                    tool,
                    [cam_video_path] if cam_video_path else [],
                    output_dir,
                    cam_output_info,
                    model_info,
                )
                if f is not None
            ]
            if not cam_outputs:
                raise FileNotFoundError(
                    f"No output found for camera_index={ci}, "
                    f"video={cam_video_path}"
                )
            cam_file = max(cam_outputs, key=lambda p: Path(p).stat().st_mtime)
            df, scorer, bodyparts = self._load_pose_data(tool, cam_file)

            cam_dfs[ci] = df
            cam_bodyparts = bodyparts
            cam_scorer = scorer

        inference_p = ctx_3d["inference_p"]

        from spyglass.position.utils.general import flatten_multiindex

        # Flatten each camera DF to (bodypart, coord) for triangulation.
        cam_flat = {ci: flatten_multiindex(df) for ci, df in cam_dfs.items()}

        pose_3d_df = triangulate_pose_df(
            cam_flat,
            ctx_3d["cam_calibrations"],
            cam_bodyparts,
            min_confidence=inference_p.get("min_confidence", 0.6),
            max_reproj_error=inference_p.get("max_reproj_error", 5.0),
        )

        # Extrinsics are in metres; convert to cm for consistency with 2D path.
        for bp in cam_bodyparts:
            for coord in ("x", "y", "z"):
                pose_3d_df[("triangulated", bp, coord)] *= 100.0

        return {
            "cam_dfs": cam_dfs,
            "cam_indices": cam_indices,
            "pose_3d_df": pose_3d_df,
            "bodyparts": cam_bodyparts,
            "scorer": cam_scorer,
        }

    @staticmethod
    def _tool_nwb_metadata(model_info: dict) -> tuple:
        """Resolve the ndx-pose metadata that depends on the writing tool.

        Both are hard-coded to DeepLabCut's answer in the builder's defaults,
        which is wrong for every other tool: SLEAP's confidence numbers are
        confidence-map peaks rather than likelihoods bounded by 1.

        Parameters
        ----------
        model_info : dict
            Joined ``Model * ModelParams`` row, read for its ``tool``.

        Returns
        -------
        tuple of (str, str or None)
            ``source_software`` and ``confidence_definition``. The tool's own
            name and ``None`` where no strategy is registered for it, which
            leaves the builder on its defaults.
        """
        from spyglass.position.utils.tool_strategies import (
            ToolStrategyFactory,
        )

        try:
            strategy = ToolStrategyFactory.create_strategy(model_info["tool"])
        except (ValueError, KeyError):
            return model_info.get("tool", "unknown"), None

        return strategy.source_software, strategy.confidence_definition

    def _store_3d_estimation_nwb(
        self,
        key: dict,
        cam_dfs: dict,
        cam_indices: list,
        pose_3d_df: pd.DataFrame,
        bodyparts: list,
        scorer: str,
        nwb_file_name: str,
        ctx: dict = None,
    ) -> str:
        """Store per-camera 2D poses and 3D triangulated pose in one NWB file.

        Parameters
        ----------
        key : dict
            Primary key.
        cam_dfs : dict
            camera_index → MultiIndex pose DataFrame (2D, in pixels).
        cam_indices : list
            Sorted camera slot indices.
        pose_3d_df : pd.DataFrame
            3-level MultiIndex DataFrame ``(triangulated, bodypart, coord)``
            with ``x, y, z, likelihood``.
        bodyparts, scorer : list, str
            Bodypart names and scorer string.
        nwb_file_name : str
            Source NWB file name.

        Returns
        -------
        str
            analysis_file_name.
        """
        ctx = ctx or self._fetch_store_context(key)

        analysis_file_name = AnalysisNwbfile().create(nwb_file_name)
        nwb_analysis_file = AnalysisNwbfile()

        vid_timestamps = ctx["vid_timestamps"]
        builder = self._get_nwb_builder_cls()()

        skeleton_edges = ctx["skeleton_edges"]
        source_sw, confidence_def = self._tool_nwb_metadata(ctx["model_info"])

        analysis_abs_path = nwb_analysis_file.get_abs_path(analysis_file_name)

        # Per-camera 2D PoseEstimation objects.
        for ci in cam_indices:
            cam_pe, cam_skel = builder.build_pose_estimation(
                pose_df=cam_dfs[ci],
                bodyparts=bodyparts,
                scorer=scorer,
                model_id=key["model_id"],
                skeleton_edges=skeleton_edges,
                description=f"2D pose estimation from camera {ci} (pixels)",
                timestamps=vid_timestamps,
                unit="pixels",
                name=f"PoseEstimation_cam{ci}",
                skeleton_name=f"skeleton_{key['model_id']}_cam{ci}",
                source_software=source_sw,
                confidence_definition=confidence_def,
            )
            builder.store_to_nwb(cam_pe, cam_skel, analysis_abs_path)

        # 3D triangulated PoseEstimation object (coords in cm).
        pose_3d_obj, skel_3d = builder.build_3d_pose_estimation(
            pose_3d_df=pose_3d_df,
            bodyparts=bodyparts,
            timestamps=vid_timestamps,
            model_id=key["model_id"],
            skeleton_edges=skeleton_edges,
            unit="cm",
            description="3D triangulated pose (rig coordinates, cm)",
        )
        builder.store_to_nwb(pose_3d_obj, skel_3d, analysis_abs_path)

        nwb_analysis_file.add(
            nwb_file_name=nwb_file_name,
            analysis_file_name=analysis_file_name,
        )
        return analysis_file_name

    def _store_estimation_nwb(
        self,
        key: dict,
        pose_df: pd.DataFrame,
        bodyparts: list,
        scorer: str,
        nwb_file_name: str,
        meters_per_pixel: float = None,
        ctx: dict = None,
    ) -> str:
        """Store pose estimation data in AnalysisNwbfile using helper classes.

        Parameters
        ----------
        key : dict
            Primary key
        pose_df : pd.DataFrame
            DLC output DataFrame with MultiIndex columns.  Coordinates must
            already be in centimetres when meters_per_pixel is provided.
        bodyparts : list
            List of bodypart names
        scorer : str
            Scorer/model name from DLC output
        nwb_file_name : str
            Name of the source NWB file
        meters_per_pixel : float, optional
            Camera calibration factor encoded into the NWB description so
            the conversion can be recovered without re-querying VideoFile.
        ctx : dict, optional
            Pre-fetched upstream metadata from :meth:`_fetch_store_context`.
            Supplied by :meth:`make_insert` so the tri-part sequence resolves
            every query in ``make_fetch``.  When ``None`` (direct calls), the
            context is fetched here.

        Returns
        -------
        str
            The analysis_file_name for the created NWB file
        """
        ctx = ctx or self._fetch_store_context(key)

        model_info = ctx["model_info"]
        skeleton_edges = ctx["skeleton_edges"]
        video_paths = ctx["video_paths"]
        vid_timestamps = ctx["vid_timestamps"]

        # `create` writes a file that make_insert's transaction cannot
        # take back, so the lengths are compared before it. The builder
        # checks them again for callers that reach it directly.
        if vid_timestamps is not None and len(vid_timestamps) != len(pose_df):
            raise ValueError(
                f"Timestamp length {len(vid_timestamps)} does not match pose "
                f"frame count {len(pose_df)}; check video/pose alignment."
            )

        # Create analysis NWB file
        analysis_file_name = AnalysisNwbfile().create(nwb_file_name)
        nwb_analysis_file = AnalysisNwbfile()
        builder = self._get_nwb_builder_cls()()

        source_sw, confidence_def = self._tool_nwb_metadata(model_info)

        if meters_per_pixel is not None:
            coord_unit = "cm"
            description = (
                f"Pose estimation from model {key['model_id']}. "
                f"Coordinates in cm (meters_per_pixel={meters_per_pixel:.8f})."
            )
        else:
            coord_unit = "pixels"
            description = f"Pose estimation from model {key['model_id']}"

        pose_estimation, nwb_skeleton = builder.build_pose_estimation(
            pose_df=pose_df,
            bodyparts=bodyparts,
            scorer=scorer,
            model_id=key["model_id"],
            skeleton_edges=skeleton_edges,
            description=description,
            original_videos=video_paths,
            timestamps=vid_timestamps,
            source_software=source_sw,
            unit=coord_unit,
            confidence_definition=confidence_def,
        )

        # Store to NWB using helper class
        analysis_abs_path = nwb_analysis_file.get_abs_path(analysis_file_name)
        builder.store_to_nwb(pose_estimation, nwb_skeleton, analysis_abs_path)

        nwb_analysis_file.add(
            nwb_file_name=nwb_file_name,
            analysis_file_name=analysis_file_name,
        )

        self._info_msg(f"Stored pose estimation in NWB: {analysis_file_name}")
        return analysis_file_name


@schema
class PoseParams(SpyglassMixin, dj.Lookup):
    """Parameters for pose processing (orientation, centroid, smoothing).

    Attributes
    ----------
    pose_params_id : str
        Name for this parameter set
    orient : dict
        Orientation calculation parameters
    centroid : dict
        Centroid calculation parameters
    smoothing : dict
        Smoothing and interpolation parameters
    """

    definition = """
    pose_params_id: varchar(32)
    ---
    orient: json  # Orientation calculation params
    centroid: json  # Centroid calculation params
    smoothing: json  # Smoothing/interpolation params
    """

    # Supported orient methods and their required keys
    orient_methods = {
        "two_pt": ["bodypart1", "bodypart2"],
        "bisector": ["led1", "led2", "led3"],
        "none": [],
    }

    # Supported centroid methods: n_points, required point keys, extra keys
    centroid_methods = {
        "1pt": {
            "n_points": 1,
            "required_point_keys": None,  # any single key
            "extra_required": [],
        },
        "2pt": {
            "n_points": 2,
            "required_point_keys": None,  # any two keys
            "extra_required": ["max_LED_separation"],
        },
        "4pt": {
            "n_points": 4,
            "required_point_keys": {
                "greenLED",
                "redLED_C",
                "redLED_L",
                "redLED_R",
            },
            "extra_required": ["max_LED_separation"],
        },
    }

    # Smoothing methods, validated at runtime via SMOOTHING_METHODS
    smoothing_required = ["likelihood_thresh"]

    @classmethod
    def insert_default(cls, **kwargs):
        """Insert default parameter set for 2-LED tracking (green + red).

        This is the standard Frank Lab configuration with:
        - Two-point orientation (points from redLED_C to greenLED)
        - Two-point centroid (average of red and green)
        - Moving average smoothing with interpolation

        bodypart1 is the front (green) marker; bodypart2 is the rear (red)
        marker.  ``two_pt_orientation`` returns the angle of the vector from
        bodypart2 to bodypart1, so the orientation points from rear to front,
        the same as the V1 ``DLCOrientationParams`` default.
        """
        default_params = {
            "pose_params_id": "default",
            "orient": {
                "method": "two_pt",
                "bodypart1": "greenLED",
                "bodypart2": "redLED_C",
                "interpolate": True,
                "smooth": True,
                "smoothing_params": {
                    "std_dev": 0.001,  # 1ms Gaussian smoothing
                },
            },
            "centroid": {
                "method": "2pt",
                "points": {
                    "point1": "redLED_C",
                    "point2": "greenLED",
                },
                "max_LED_separation": 12.0,  # cm
            },
            "smoothing": {
                "interpolate": True,
                "interp_params": {
                    "max_pts_to_interp": 10,
                    "max_cm_to_interp": 15.0,
                },
                "smooth": True,
                "smoothing_params": {
                    "method": "moving_avg",
                    "smoothing_duration": 0.05,  # 50ms window
                },
                "likelihood_thresh": 0.95,
                "velocity_smoothing_std_dev": 0.1,  # 100ms
                # Mask jumps and short valid islands, as V1's
                # DLCSmoothInterpParams default does
                "max_cm_between_pts": 20,
                "num_inds_to_span": 20,
            },
        }
        cls.insert1(default_params, **kwargs)

    @classmethod
    def insert_4LED_default(cls, **kwargs):
        """Insert default for 4-LED tracking (1 green + 3 red).

        Standard Frank Lab 4-LED configuration:
        - Bisector orientation (perpendicular to left/right LEDs)
        - 4-point centroid (priority-based averaging)
        - Moving average smoothing with interpolation
        """
        params_4led = {
            "pose_params_id": "4LED_default",
            "orient": {
                "method": "bisector",
                "led1": "redLED_L",
                "led2": "redLED_R",
                "led3": "greenLED",
                "interpolate": True,
                "smooth": True,
                "smoothing_params": {
                    "std_dev": 0.001,  # 1ms Gaussian smoothing
                },
            },
            "centroid": {
                "method": "4pt",
                "points": {
                    "greenLED": "greenLED",
                    "redLED_C": "redLED_C",
                    "redLED_L": "redLED_L",
                    "redLED_R": "redLED_R",
                },
                "max_LED_separation": 12.0,  # cm, matching V1
            },
            "smoothing": {
                "interpolate": True,
                "interp_params": {
                    "max_pts_to_interp": 10,
                    "max_cm_to_interp": 15.0,
                },
                "smooth": True,
                "smoothing_params": {
                    "method": "moving_avg",
                    "smoothing_duration": 0.05,  # 50ms window
                },
                "likelihood_thresh": 0.95,
            },
        }
        cls.insert1(params_4led, **kwargs)

    @classmethod
    def insert_single_LED(cls, **kwargs):
        """Insert params for single LED tracking (no orientation).

        For cases where only position tracking is needed:
        - No orientation calculation
        - 1-point centroid (passthrough)
        - Savitzky-Golay smoothing
        """
        params_single = {
            "pose_params_id": "single_LED",
            "orient": {
                "method": "none",
            },
            "centroid": {
                "method": "1pt",
                # `compute_pose_outputs` indexes the pose frame by this
                # name, so it must be one the 1LED skeleton carries.
                "points": {
                    "point1": "whiteLED",
                },
            },
            "smoothing": {
                "interpolate": True,
                "interp_params": {
                    "max_pts_to_interp": 5,
                    "max_cm_to_interp": 10.0,
                },
                "smooth": True,
                "smoothing_params": {
                    "method": "savgol",
                    "window_length": 11,
                    "polyorder": 3,
                },
                "likelihood_thresh": 0.95,
            },
        }
        cls.insert1(params_single, **kwargs)

    @classmethod
    def insert_no_smoothing(cls, **kwargs):
        """Insert params with no smoothing (raw pose only).

        For testing or when smoothing is not desired:
        - Two-point orientation (no smoothing)
        - Two-point centroid
        - No interpolation or smoothing
        """
        params_raw = {
            "pose_params_id": "no_smoothing",
            "orient": {
                "method": "two_pt",
                "bodypart1": "greenLED",
                "bodypart2": "redLED_C",
                "interpolate": False,
                "smooth": False,
            },
            "centroid": {
                "method": "2pt",
                "points": {
                    "point1": "redLED_C",
                    "point2": "greenLED",
                },
                "max_LED_separation": 12.0,  # cm, matching V1
            },
            "smoothing": {
                "interpolate": False,
                "smooth": False,
                "likelihood_thresh": 0.95,
            },
        }
        cls.insert1(params_raw, **kwargs)

    def insert1(self, key, **kwargs):
        """Insert pose parameters with validation.

        Standard DataJoint insert1 interface with added parameter validation.
        Validates orientation, centroid, and smoothing params before insertion.

        Parameters
        ----------
        key : dict
            Parameter dictionary with:
            - pose_params_id: str (name for parameter set)
            - orient: dict (orientation parameters)
            - centroid: dict (centroid parameters)
            - smoothing: dict (smoothing parameters)
        **kwargs
            Additional DataJoint insertion options

        Examples
        --------
        >>> # Standard DataJoint interface
        >>> PoseParams().insert1({
        ...     "pose_params_id": "my_config",
        ...     "orient": {
        ...         "method": "two_pt", "bodypart1": "nose", "bodypart2": "tail"
        ...     },
        ...     "centroid": {"method": "1pt", "points": {"point1": "nose"}},
        ...     "smoothing": {
        ...         "interpolate": False,
        ...         "smooth": False,
        ...         "likelihood_thresh": 0.9,
        ...     },
        ... })

        >>> # Or use class method
        >>> PoseParams.insert1({
        ...     "pose_params_id": "my_config",
        ...     "orient": {"method": "none"},
        ...     "centroid": {"method": "1pt", "points": {"point1": "nose"}},
        ...     "smoothing": {
        ...         "interpolate": False,
        ...         "smooth": False,
        ...         "likelihood_thresh": 0.9,
        ...     }
        ... })
        """
        # Validate parameter structure
        required_keys = {"pose_params_id", "orient", "centroid", "smoothing"}
        missing_keys = required_keys - set(key.keys())
        if missing_keys:
            raise ValueError(f"Missing required keys: {missing_keys}")

        # Extract and validate each component using validation.py functions.
        # Each field may be a typed dataclass or a plain dict; validate_*
        # functions accept both and _to_dict_if_dataclass normalises.
        orient = key["orient"]
        centroid = key["centroid"]
        smoothing = key["smoothing"]

        if orient is not None:
            validate_orientation_params(orient)
        if centroid is not None:
            validate_centroid_params(centroid)
        if smoothing is not None:
            validate_smoothing_params(smoothing)

        # Serialize typed dataclasses to plain dicts before DB insertion.
        key = dict(key)
        for field_name in ("orient", "centroid", "smoothing"):
            val = key[field_name]
            if (
                val is not None
                and dataclasses.is_dataclass(val)
                and not isinstance(val, type)
            ):
                key[field_name] = val.to_dict()

        # Call parent insert1 with validated parameters
        # Use the DataJoint Table base class directly
        return dj.Table.insert1(self, key, **kwargs)

    @classmethod
    def insert_custom(cls, params_name, orient, centroid, smoothing, **kwargs):
        """Convenience method for parameter insertion with individual arguments.

        Accepts plain dicts or typed dataclasses from
        :mod:`spyglass.position.utils.validation`
        (e.g. :class:`~TwoPtOrientParams`, :class:`~TwoPtCentroidParams`,
        :class:`~SmoothingParams`).  Typed dataclasses are automatically
        serialized to dicts before validation and database insertion.

        Parameters
        ----------
        params_name : str
            Name for this parameter set
        orient : dict or OrientParams
            Orientation calculation parameters
        centroid : dict or CentroidParams
            Centroid calculation parameters
        smoothing : dict or SmoothingParams
            Smoothing and interpolation parameters
        **kwargs
            Additional DataJoint insertion options

        Examples
        --------
        >>> # Plain dict API
        >>> PoseParams.insert_custom(
        ...     params_name="my_config",
        ...     orient={
        ...         "method": "two_pt", "bodypart1": "nose", "bodypart2": "tail"
        ...     },
        ...     centroid={"method": "1pt", "points": {"point1": "nose"}},
        ...     smoothing={
        ...         "interpolate": False,
        ...         "smooth": False,
        ...         "likelihood_thresh": 0.9,
        ...     },
        ... )

        >>> # Typed dataclass API
        >>> from spyglass.position.utils.validation import (
        ...     TwoPtOrientParams, OnePtCentroidParams, SmoothingParams
        ... )
        >>> PoseParams.insert_custom(
        ...     params_name="typed_config",
        ...     orient=TwoPtOrientParams(bodypart1="nose", bodypart2="tail"),
        ...     centroid=OnePtCentroidParams(points={"point1": "nose"}),
        ...     smoothing=SmoothingParams(
        ...         likelihood_thresh=0.9, interpolate=False, smooth=False
        ...     ),
        ... )
        """
        params_dict = {
            "pose_params_id": params_name,
            "orient": orient,
            "centroid": centroid,
            "smoothing": smoothing,
        }
        kwargs.setdefault("skip_duplicates", True)
        cls.insert1(params_dict, **kwargs)

    @classmethod
    def insert_custom_dict(
        cls, params_name, orient, centroid, smoothing, **kwargs
    ):
        """Alias for :meth:`insert_custom`."""
        return cls.insert_custom(
            params_name, orient, centroid, smoothing, **kwargs
        )

    def print_params(self, key=None, do_print=True):
        """Pretty-print one row's orient/centroid/smoothing configuration.

        Parameters
        ----------
        key : dict or str, optional
            A restriction ``dict`` (e.g. ``{"pose_params_id": "default"}``)
            or a bare ``pose_params_id`` string. When None, ``self`` must
            already resolve to a single row.
        do_print : bool, optional
            If True (default), print the formatted text to stdout.

        Returns
        -------
        str
            The formatted text (also printed when ``do_print`` is True).
        """
        if key is None:
            row = self.fetch1()
        else:
            if isinstance(key, str):
                key = {"pose_params_id": key}
            row = (self & key).fetch1()
        text = format_pose_params(row, name=row.get("pose_params_id"))
        if do_print:
            print(text)
        return text


@schema
class PoseSelection(SpyglassMixin, dj.Manual):
    """Pairing of PoseEstim and PoseParams for pose processing."""

    definition = """
    -> PoseEstim
    -> PoseParams
    """

    def insert1(self, key, **kwargs):
        """Insert pose selection with automatic centroid method validation.

        Validates that the centroid method in PoseParams is appropriate
        for the skeleton associated with the PoseEstim's model.

        Parameters
        ----------
        key : dict
            Primary key: ``model_id``, ``vid_group_id``,
            ``pose_estim_params_id`` and ``pose_params_id``
        **kwargs
            Additional DataJoint insertion options
        """
        skeleton_entry, params_info = self._skeleton_and_params(key)

        # Refuse before populate: a parameter naming a body part the skeleton
        # does not have reaches compute as a bare KeyError, hours later.
        self._validate_param_bodyparts(key, skeleton_entry, params_info)
        self._validate_centroid_method(key, skeleton_entry, params_info)

        super().insert1(key, **kwargs)

    def _skeleton_and_params(self, key) -> tuple:
        """Resolve this key's skeleton and its pose parameters.

        Walks ``PoseEstimSelection -> Model -> ModelSelection -> ModelParams``
        for the ``skeleton_id``, which is nullable and NULL in both shipped
        ``ModelParams`` defaults.

        Parameters
        ----------
        key : dict
            Primary key being inserted.

        Returns
        -------
        tuple of (datajoint.Table or None, dict)
            The ``Skeleton`` restriction, or ``None`` where the model names no
            skeleton or the named one is absent, and the ``PoseParams`` row.
        """
        pose_estim_key = {
            k: v
            for k, v in key.items()
            if k in PoseEstimSelection.heading.names
        }
        model_id = (PoseEstimSelection & pose_estim_key).fetch1("model_id")

        model_info = (Model & {"model_id": model_id}).fetch1()
        model_selection_key = {
            k: v
            for k, v in model_info.items()
            if k in ModelSelection.heading.names
        }
        skeleton_id = (
            ModelParams & (ModelSelection & model_selection_key)
        ).fetch1("skeleton_id")

        params_info = (
            PoseParams & {"pose_params_id": key["pose_params_id"]}
        ).fetch1()

        if not skeleton_id:
            return None, params_info

        skeleton_entry = Skeleton & {"skeleton_id": skeleton_id}
        if len(skeleton_entry) == 0:
            self._warn_msg(
                f"Skeleton '{skeleton_id}' not found. Skipping validation."
            )
            return None, params_info

        return skeleton_entry, params_info

    @staticmethod
    def _param_bodyparts(params_info: dict) -> set:
        """Body-part names the pose parameters refer to.

        Parameters
        ----------
        params_info : dict
            A ``PoseParams`` row.

        Returns
        -------
        set of str
            Names from ``orient`` (two-point or bisector) and the values of
            ``centroid['points']``.
        """
        named = set()

        orient = params_info.get("orient") or {}
        for field in ("bodypart1", "bodypart2", "led1", "led2", "led3"):
            if orient.get(field):
                named.add(orient[field])

        centroid = params_info.get("centroid") or {}
        for point in (centroid.get("points") or {}).values():
            if point:
                named.add(point)

        return named

    def _validate_param_bodyparts(self, key, skeleton_entry, params_info):
        """Refuse parameters naming a body part the skeleton does not have.

        Every shipped ``PoseParams`` default names Frank Lab LEDs, so a
        SLEAP skeleton built from other nodes passes the centroid check and
        then fails in compute with a bare ``KeyError``.

        Comparison is on normalized labels: ``compute_pose_outputs`` resolves
        parameter names against the frame's actual columns, so a variant
        spelling of a part the skeleton does have is not a failure.

        Parameters
        ----------
        key : dict
            Primary key being inserted.
        skeleton_entry : datajoint.Table or None
            From :meth:`_skeleton_and_params`. ``None`` skips the check.
        params_info : dict
            A ``PoseParams`` row.

        Raises
        ------
        ValueError
            If a named body part has no counterpart in the skeleton.
        """
        if skeleton_entry is None:
            return

        named = self._param_bodyparts(params_info)
        if not named:
            return

        from spyglass.position.v2.utils.skeleton import normalize_label

        available = {
            normalize_label(bp) for bp in skeleton_entry.get_bodyparts()
        }
        missing = sorted(
            bp for bp in named if normalize_label(bp) not in available
        )
        if not missing:
            return

        skeleton_id = skeleton_entry.fetch1("skeleton_id")
        raise ValueError(
            f"Pose parameters '{key['pose_params_id']}' name body part(s) "
            f"{missing}, which skeleton '{skeleton_id}' does not have: "
            f"{sorted(skeleton_entry.get_bodyparts())}. Populate would read "
            "these as DataFrame columns and fail. Choose a PoseParams entry "
            "matching this skeleton, or insert one naming its body parts."
        )

    def _validate_centroid_method(self, key, skeleton_entry, params_info):
        """Warn when the centroid method does not suit the skeleton.

        Parameters
        ----------
        key : dict
            Primary key being inserted.
        skeleton_entry : datajoint.Table or None
            From :meth:`_skeleton_and_params`. ``None`` skips the check.
        params_info : dict
            A ``PoseParams`` row.
        """
        if skeleton_entry is None:
            return

        centroid_params = params_info["centroid"]
        if not centroid_params:
            return

        skeleton_id = skeleton_entry.fetch1("skeleton_id")
        pose_params_key = {"pose_params_id": key["pose_params_id"]}

        suggested_method = skeleton_entry.get_centroid_method()
        actual_method = centroid_params.get("method")

        if actual_method is None:
            self._warn_msg(
                f"No centroid method specified in "
                f"'{pose_params_key['pose_params_id']}'. "
                f"Skeleton '{skeleton_id}' suggests: '{suggested_method}'"
            )
        elif actual_method != suggested_method:
            bodyparts = skeleton_entry.get_bodyparts()
            self._warn_msg(
                f"Centroid method '{actual_method}' in "
                f"'{pose_params_key['pose_params_id']}' may not be optimal "
                f"for skeleton '{skeleton_id}' (bodyparts: {bodyparts}). "
                f"Suggested method: '{suggested_method}'"
            )
        else:
            self._info_msg(
                f"Centroid method '{actual_method}' in "
                f"'{pose_params_key['pose_params_id']}' matches skeleton "
                f"'{skeleton_id}' suggestion"
            )


@schema
# TODO: Rename PoseV2 to PosV2. The table holds position, orientation and
# velocity, so "Pose" names only one of its three outputs, and the pose
# itself lives upstream in PoseEstim. Renaming is deferred because beta
# testers already have populated PoseV2 rows.
class PoseV2(SpyglassMixin, dj.Computed):
    """Processed pose derivatives (orientation, centroid, velocity).

    The recording session is not an attribute here. ``PoseV2`` reaches its
    videos through ``VidFileGroup``, whose ``vid_group_id`` collapses a set of
    ``VideoFile`` rows into one opaque ID, so ``nwb_file_name`` and ``epoch``
    do not ride down the primary key. ``DLCPosV1`` references ``VideoFile``
    directly and does carry them. Use :meth:`fetch_by_epoch` to select
    entries by session or epoch (issue #1680).
    """

    definition = """
    -> PoseSelection
    ---
    -> AnalysisNwbfile
    orient_object_id='': varchar(40)
    centroid_object_id='': varchar(40)
    velocity_object_id='': varchar(40)
    smoothed_pose_object_id='': varchar(40)
    """

    def fetch_by_epoch(self, restriction=True):
        """Restrict these entries to those recorded in matching epochs.

        ``PoseV2``'s key carries ``vid_group_id``, not ``nwb_file_name`` /
        ``epoch``, so selecting entries by recording session means going back
        out through ``VidFileGroup.File`` to the videos. This does that walk
        for you.

        Parameters
        ----------
        restriction : dict, str, or query expression, optional
            Any restriction valid on ``TaskEpoch``, e.g.
            ``{"nwb_file_name": "sub_2023_.nwb"}`` for a whole session, or
            ``{"nwb_file_name": ..., "epoch": 1}`` for one epoch. Default
            ``True`` (every epoch), which returns all entries whose video group
            resolves to a registered session.

        Returns
        -------
        PoseV2
            ``self`` restricted to entries whose videos fall in a matching
            epoch. Chain ``.fetch1_dataframe()`` to read one out.

        Examples
        --------
        >>> # Every PoseV2 entry for one session
        >>> PoseV2().fetch_by_epoch({"nwb_file_name": "sub_2023_.nwb"})
        >>>
        >>> # One epoch, straight to a dataframe
        >>> df = PoseV2().fetch_by_epoch(
        ...     {"nwb_file_name": "sub_2023_.nwb", "epoch": 1}
        ... ).fetch1_dataframe()
        >>>
        >>> # Compose with other restrictions as usual
        >>> (PoseV2 & {"pose_params_id": "default"}).fetch_by_epoch(
        ...     {"nwb_file_name": "sub_2023_.nwb"}
        ... )

        Notes
        -----
        A video group may hold several videos (one per camera on a 3-D rig, or
        several epochs). Matching *any* of them selects the entry, and the
        result is deduplicated to one row per ``PoseV2`` entry.
        """
        from spyglass.common import TaskEpoch

        groups = dj.U("vid_group_id") & (
            VidFileGroup.File & (TaskEpoch & restriction)
        )
        return self & groups

    def fetch1_dataframe(self):
        """Fetch processed pose data as pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with processed pose data. Columns:
            - time: timestamps (index)
            - position_x: centroid x-coordinate (cm)
            - position_y: centroid y-coordinate (cm)
            - orientation: head orientation (radians)
            - velocity_x: x-component of velocity (cm/s)
            - velocity_y: y-component of velocity (cm/s)
            - speed: Euclidean speed (cm/s)

        Examples
        --------
        >>> df = (PoseV2 & key).fetch1_dataframe()
        >>> print(df.head())
                position_x  position_y  orientation  velocity_x  velocity_y  speed
        time
        0.0          10.5        12.3         1.57         0.0         0.0    0.0
        0.033        10.6        12.4         1.58         3.0         0.0    3.0
        ...

        Notes
        -----
        - Returns smoothed centroid position (not raw)
        - Orientation is in radians, range [-π, π]
        - speed is Euclidean magnitude of (velocity_x, velocity_y)
        """
        _ = self.ensure_single_entry()

        nwb_data = self.fetch_nwb(
            "orient_object_id",
            "centroid_object_id",
            "velocity_object_id",
            "analysis_file_name",
        )[0]
        centroid_series = nwb_data["centroid"].spatial_series["centroid"]
        orient_series = nwb_data["orient"].spatial_series["orientation"]
        velocity_series = nwb_data["velocity"].time_series["velocity"]

        timestamps = centroid_series.timestamps[:]

        centroid_data = centroid_series.data[:]  # (n, 2) or (n, 3)
        orientation_data = orient_series.data[:]  # (n,)
        velocity_data = np.asarray(velocity_series.data[:])
        # Supported velocity layouts:
        # - 2D current: (n, 3) -> vx, vy, speed
        # - 3D current: (n, 4) -> vx, vy, vz, speed
        # - (n,) -> speed only
        # - partially populated: (n, 1|2|3)
        is_3d = centroid_data.shape[1] == 3

        n_timestamps = len(timestamps)

        if velocity_data.ndim == 1:
            speed = velocity_data.astype(float)
            velocity_x = np.full(n_timestamps, np.nan, dtype=float)
            velocity_y = np.full(n_timestamps, np.nan, dtype=float)
            velocity_z = np.full(n_timestamps, np.nan, dtype=float)
        else:
            n_cols = velocity_data.shape[1]
            velocity_x = velocity_data[:, 0].astype(float)
            velocity_y = (
                velocity_data[:, 1].astype(float)
                if n_cols >= 2
                else np.full(n_timestamps, np.nan, dtype=float)
            )
            velocity_z = (
                velocity_data[:, 2].astype(float)
                if is_3d and n_cols >= 3
                else np.full(n_timestamps, np.nan, dtype=float)
            )

            if is_3d:
                if n_cols >= 4:
                    speed = velocity_data[:, 3].astype(float)
                elif n_cols >= 3:
                    speed = np.sqrt(
                        velocity_x**2 + velocity_y**2 + velocity_z**2
                    )
                else:
                    speed = np.full(n_timestamps, np.nan, dtype=float)
            else:
                if n_cols >= 3:
                    speed = velocity_data[:, 2].astype(float)
                elif n_cols >= 2:
                    speed = np.sqrt(velocity_x**2 + velocity_y**2)
                else:
                    speed = velocity_data[:, 0].astype(float)

        if is_3d:
            df = pd.DataFrame(
                {
                    "position_x": centroid_data[:, 0],
                    "position_y": centroid_data[:, 1],
                    "position_z": centroid_data[:, 2],
                    "orientation": orientation_data,
                    "velocity_x": velocity_x,
                    "velocity_y": velocity_y,
                    "velocity_z": velocity_z,
                    "speed": speed,
                },
                index=pd.Index(timestamps, name="time"),
            )
        else:
            df = pd.DataFrame(
                {
                    "position_x": centroid_data[:, 0],
                    "position_y": centroid_data[:, 1],
                    "orientation": orientation_data,
                    "velocity_x": velocity_x,
                    "velocity_y": velocity_y,
                    "speed": speed,
                },
                index=pd.Index(timestamps, name="time"),
            )

        return df

    def plot_trajectory(self, key=None, ax=None, **kwargs):
        """Scatter-plot this entry's processed trajectory, colored by speed.

        Thin wrapper: fetches the processed dataframe via
        ``fetch1_dataframe`` and delegates drawing to ``_plot_trajectory``
        (a 3D scatter when the data carries a ``position_z`` column).

        Parameters
        ----------
        key : dict, optional
            Restriction identifying a single PoseV2 entry. When given, it is
            applied before fetching. Without one, ``self`` must already
            resolve to a single row.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on (see ``_plot_trajectory``).
        **kwargs
            Forwarded to ``_plot_trajectory``.

        Returns
        -------
        matplotlib.axes.Axes
            The axes the trajectory was drawn on.
        """
        query = (self & key) if key is not None else self
        df = query.fetch1_dataframe()
        return _plot_trajectory(df, ax=ax, **kwargs)

    def fetch_pose_dataframe(self):
        """Fetch raw bodypart pose coordinates from the linked PoseEstim entry.

        Returns
        -------
        pd.DataFrame
            MultiIndex DataFrame with ``(bodyparts, coords)`` columns, each
            body part carrying ``video_frame_ind``, ``x``, ``y`` and
            ``likelihood``, or ``z`` after ``y`` for a 3-D entry.

        Notes
        -----
        This is the layout ``PositionOutput.fetch_pose_dataframe`` promises for
        every pipeline, not ``PoseEstim.fetch1_dataframe``'s own: a caller
        holding a ``merge_id`` cannot know which pipeline wrote the entry.
        :func:`~spyglass.position.v2.utils.pose_io.to_merge_pose_layout` does
        the recast.
        """
        _ = self.ensure_single_entry()
        key = self.fetch1("KEY")
        df = (PoseEstim & key).fetch1_dataframe()
        return to_merge_pose_layout(df)

    def fetch_video_paths(self) -> list:
        """Return all valid video paths in the VidFileGroup.

        Returns
        -------
        list of str
            Absolute paths to all existing video files in the group.

        Raises
        ------
        ValueError
            If a ``VideoFile`` row in the group records no path, or if no
            path in the group exists on disk.

        Notes
        -----
        A row with no path is an unfinished registration, not a video the
        group does not have. Dropping it silently shrinks the group, and the
        count is what :meth:`fetch_video_path` reads to decide whether one
        video answers for the entry.
        """
        _ = self.ensure_single_entry()
        vid_group_id = self.fetch1("vid_group_id")
        video_rows = (
            VidFileGroup.File & {"vid_group_id": vid_group_id}
        ) * VideoFile
        paths = list(video_rows.fetch("path"))

        if any(not p for p in paths):
            raise ValueError(
                f"{sum(1 for p in paths if not p)} of {len(paths)} VideoFile "
                f"rows in vid_group_id='{vid_group_id}' record no path. "
                "Register the video files before using this entry; a row "
                "with no path is an incomplete registration, and skipping it "
                "would make the group look smaller than it is."
            )

        valid_paths = [p for p in paths if Path(p).exists()]
        if not valid_paths:
            raise ValueError(
                f"No valid video paths found for vid_group_id='{vid_group_id}'."
            )
        return valid_paths

    def fetch_video_path(self) -> str:
        """Return the one video path this entry is about.

        The singular accessor the ``PositionOutput`` dispatcher calls. A
        VidFileGroup may hold several videos (a 3-D group has one per
        camera) and there is no way to pick among them, so such a group is
        refused rather than answered arbitrarily. Use
        ``fetch_video_paths`` for every video in the group.

        Returns
        -------
        str
            Absolute path to the group's single existing video file.

        Raises
        ------
        ValueError
            If the group holds no valid video path, or holds more than one
            video.

        Notes
        -----
        The count is the group's ``VideoFile`` rows, taken before the
        on-disk filter. Counting what survives that filter let a three-camera
        group with one file on disk answer as though it held one video.
        """
        vid_group_id = self.fetch1("vid_group_id")
        n_videos = len(VidFileGroup.File & {"vid_group_id": vid_group_id})
        if n_videos > 1:
            raise ValueError(
                f"vid_group_id='{vid_group_id}' holds {n_videos} videos, so "
                "there is no single video path to return. Call "
                "fetch_video_paths() for a multi-camera group."
            )

        return self.fetch_video_paths()[0]

    def make_video(
        self,
        output_path: Union[Path, str, None] = None,
        cm_to_pixels: Union[float, None] = None,
        percent_frames: float = 1.0,
        **kwargs,
    ) -> str:
        """Generate a video with pose overlay from a PoseV2 entry.

        Fetches processed centroid/orientation from this PoseV2 entry, raw
        bodypart positions and likelihoods from the linked PoseEstim entry,
        and the source video from VidFileGroup → VideoFile. Renders each
        frame with matplotlib overlays using
        ``spyglass.position.utils.make_video.VideoMaker``.

        Parameters
        ----------
        output_path : Union[Path, str, None], optional
            Path for the output video file. Defaults to
            ``<video_stem>_pose.mp4`` next to the source video.
        cm_to_pixels : float or None, optional
            Centimetres one pixel spans. Read from the group's
            ``CameraDevice`` when None, which is the default --
            ``meters_per_pixel * 100``, as V1 passes it
            (``v1/position_dlc_selection.py``). A hard 1.0 drew the
            centimetre values as pixel counts.
        percent_frames : float, optional
            Fraction of video frames to process (0.0–1.0), by default 1.0.
        **kwargs
            Additional keyword arguments forwarded to VideoMaker (e.g.
            ``batch_size``, ``crop``, ``debug``).

        Returns
        -------
        str
            Absolute path to the output video file.

        Raises
        ------
        KeyError
            If the table restriction does not resolve to exactly one entry.
        ValueError
            If no video path is registered for the VidFileGroup.
        FileNotFoundError
            If the source video file does not exist on disk.

        Examples
        --------
        >>> output = (PoseV2() & key).make_video()
        >>> print(output)
        '/data/videos/session_pose.mp4'

        >>> # Crop to a region and process half the frames
        >>> output = (PoseV2() & key).make_video(
        ...     output_path="/tmp/cropped.mp4",
        ...     crop=(100, 600, 50, 450),
        ...     percent_frames=0.5,
        ... )
        """
        from datajoint.hash import key_hash

        from spyglass.position.utils.make_video import VideoMaker

        _ = self.ensure_single_entry()

        # --- processed pose data ---
        df = self.fetch1_dataframe()

        timestamps = df.index.values
        position_mean = df[["position_x", "position_y"]].values
        orientation_mean = df["orientation"].values

        # --- source video path ---
        entry = self.fetch1()
        vid_group_id = entry["vid_group_id"]

        video_rows = (
            VidFileGroup.File & {"vid_group_id": vid_group_id}
        ) * VideoFile
        paths = video_rows.fetch("path")
        valid_paths = [p for p in paths if p and Path(p).exists()]
        if not valid_paths:
            raise ValueError(
                f"No valid video path found for vid_group_id='{vid_group_id}'. "
                "Ensure VideoFile entries have a 'path' field populated."
            )
        video_path = valid_paths[0]
        if len(valid_paths) > 1:
            # A 3-D group holds one video per camera; the overlay is drawn on
            # one of them. A 2-D group cannot get here holding several --
            # `PoseEstimSelection.insert` refuses that.
            self._warn_msg(
                f"Multiple videos in group '{vid_group_id}'; "
                f"drawing on: {video_path}"
            )

        # --- scale ---
        if cm_to_pixels is None:
            meters_per_pixel = PoseEstim._fetch_meters_per_pixel(
                {"vid_group_id": vid_group_id}
            )
            if meters_per_pixel is None:
                cm_to_pixels = 1.0
                self._warn_msg(
                    "No meters_per_pixel on this group's CameraDevice, so "
                    "the overlay is drawn with cm_to_pixels=1.0: the stored "
                    "values are plotted as pixel counts and the dots will "
                    "not sit on the animal. Record the camera scale, or pass "
                    "cm_to_pixels explicitly."
                )
            else:
                cm_to_pixels = meters_per_pixel * 100

        # A row made by populate holds one pose row per NWB video timestamp
        # (`nwb_io._populate_nwb_pose_estimation`), so the row number is the
        # frame number. The timestamps themselves are session clock times --
        # 1687474800.08, not 0, 1, 2 -- so reading them as frame indices
        # matched no frame at all and every frame rendered bare.
        video_frame_inds = np.arange(len(df))
        position_time = timestamps

        # --- raw bodypart positions + likelihoods from PoseEstim ---
        bodypart_centroids: dict = {}
        likelihoods: dict = {}
        estim_restriction = {
            k: entry[k]
            for k in ("model_id", "vid_group_id", "pose_estim_params_id")
            if k in entry
        }
        if PoseEstim() & estim_restriction:
            try:
                pose_df = (PoseEstim() & estim_restriction).fetch1_dataframe()
                idx = pd.IndexSlice
                scorer = pose_df.columns.get_level_values(0)[0]
                bodyparts = pose_df.columns.get_level_values(1).unique()
                for bp in bodyparts:
                    bodypart_centroids[bp] = pose_df.loc[
                        :, idx[scorer, bp, ["x", "y"]]
                    ].values
                    likelihoods[bp] = pose_df.loc[
                        :, idx[scorer, bp, "likelihood"]
                    ].values
            except (KeyError, IndexError, ValueError, TypeError) as e:
                self._warn_msg(
                    f"Could not load raw pose for overlay: {e}. "
                    "Proceeding without bodypart dots."
                )

        # --- output path ---
        if output_path is None:
            src = Path(video_path)
            output_path = src.parent / f"{src.stem}_pose.mp4"
        output_path = str(output_path)

        VideoMaker(
            video_filename=str(video_path),
            position_mean=position_mean,
            orientation_mean=orientation_mean,
            bodypart_centroids=bodypart_centroids,
            position_time=position_time,
            video_frame_inds=video_frame_inds,
            likelihoods=likelihoods or None,
            output_video_filename=output_path,
            cm_to_pixels=cm_to_pixels,
            percent_frames=percent_frames,
            key_hash=key_hash(entry),
            **kwargs,
        )
        return output_path

    def make_fetch(self, key):
        """Read the raw pose DataFrame and processing parameters.

        Read-only: the tri-part contract forbids writes here, and DataJoint
        re-runs this method inside the transaction to verify (via ``DeepHash``)
        that upstream data did not change during ``make_compute``.

        Parameters
        ----------
        key : dict
            Primary key from PoseSelection.

        Returns
        -------
        list
            ``[nwb_file_name, pose_df, params]``, passed as positional
            arguments to :meth:`make_compute`.

        Raises
        ------
        ValueError
            If the ``PoseEstim`` row stores coordinates in a unit other than
            centimetres.
        """
        pose_estim = PoseEstim & key
        unit = pose_estim.coordinate_unit()
        if unit != "cm":
            raise ValueError(
                f"PoseEstim row {key.get('model_id')!r} stores coordinates "
                f"in {unit!r}, not cm, so its camera recorded no usable "
                "meters_per_pixel. PoseV2 labels its output cm and cm/s, and "
                "reads PoseParams distances (max_LED_separation, "
                "max_cm_to_interp) as centimetres: against pixel coordinates "
                "those thresholds reject every frame, giving an all-NaN "
                "position stored under a centimetre label. Record "
                "meters_per_pixel on the session's CameraDevice, then delete "
                "and re-populate the PoseEstim row."
            )

        nwb_file_name = self._get_nwb_file_name(key)
        pose_df = pose_estim.fetch1_dataframe()
        params = (PoseParams & key).fetch1()

        return [nwb_file_name, pose_df, params]

    def make_compute(self, key, nwb_file_name, pose_df, params):
        """Compute orientation, centroid, velocity, and speed.

        Pure: no database access. Delegates to ``compute_pose_outputs``,
        which holds every scientific processing step in the V2 pipeline.

        Parameters
        ----------
        key : dict
            Primary key from PoseSelection.
        nwb_file_name : str or None
            Parent NWB file name, threaded through to :meth:`make_insert`.
        pose_df : pd.DataFrame
            Raw pose DataFrame from :meth:`make_fetch`.
        params : dict
            PoseParams entry from :meth:`make_fetch`.

        Returns
        -------
        list
            ``[nwb_file_name, outputs]``, passed as positional arguments to
            :meth:`make_insert`.
        """
        from spyglass.position.utils.pose_processing import compute_pose_outputs

        self._info_msg(f"Processing pose for: {key['model_id']}")
        outputs = compute_pose_outputs(
            pose_df,
            params["orient"],
            params["centroid"],
            params["smoothing"],
        )

        return [nwb_file_name, outputs]

    def make_insert(self, key, nwb_file_name, outputs):
        """Write the analysis NWB file and insert the row.

        Runs inside a transaction. Every database write lives here,
        including ``AnalysisNwbfile.add``.

        Parameters
        ----------
        key : dict
            Primary key from PoseSelection.
        nwb_file_name : str
            Parent NWB file name from :meth:`make_compute`, used to name the
            analysis file. Not stored as an attribute. See
            :meth:`fetch_by_epoch` for selecting entries by session.
        outputs : dict
            Result of ``compute_pose_outputs``.
        """
        self._info_msg("Storing results in NWB...")
        analysis_file_name, obj_ids = self._store_pose_nwb(
            {**key, "nwb_file_name": nwb_file_name},
            outputs["orientation"],
            outputs["centroid"],
            outputs["velocity_2d"],  # compute_pose_outputs key; (n, 2)
            outputs["speed"],
            outputs["timestamps"],
            outputs["sampling_rate"],
        )
        self.insert1(
            {
                **key,
                "analysis_file_name": analysis_file_name,
                "orient_object_id": obj_ids["orient"],
                "centroid_object_id": obj_ids["centroid"],
                "velocity_object_id": obj_ids["velocity"],
                "smoothed_pose_object_id": obj_ids["smoothed_pose"],
            }
        )

        from spyglass.position.position_merge import PositionOutput

        pose_v2_parts = [
            p
            for p in PositionOutput.parts(as_objects=True)
            if "pose_v2" in p.full_table_name
        ]
        if pose_v2_parts:
            PositionOutput._merge_insert(
                [key],
                part_name="PoseV2",
                skip_duplicates=True,
            )
        self._info_msg("Pose processing complete!")

    def _apply_likelihood_threshold(
        self, pose_df: pd.DataFrame, likelihood_thresh: float
    ) -> pd.DataFrame:
        from spyglass.position.utils.pose_processing import (
            apply_likelihood_threshold,
        )

        return apply_likelihood_threshold(pose_df, likelihood_thresh)

    @staticmethod
    def _get_nwb_file_name(key: dict):
        """Return the nwb_file_name common to this VidFileGroup's videos.

        Delegates to ``VidFileGroup.get_nwb_file()``, which confirms all
        videos share one NWB parent. A lookup failure propagates: the only
        consumer, ``_store_pose_nwb``, passes the value to
        ``AnalysisNwbfile.create()``, which rejects ``None``.

        Parameters
        ----------
        key : dict
            Must include ``vid_group_id``.

        Returns
        -------
        str
            The common parent NWB file name.

        Raises
        ------
        ValueError
            If the group does not resolve to exactly one ``Nwbfile``.
        """
        return VidFileGroup().get_nwb_file(key["vid_group_id"])["nwb_file_name"]

    def _calculate_orientation(
        self,
        pose_df: pd.DataFrame,
        orient_params: dict,
        timestamps: np.ndarray,
        sampling_rate: float,
    ) -> np.ndarray:
        """Calculate orientation from pose data.

        Parameters
        ----------
        pose_df : pd.DataFrame
            Pose DataFrame
        orient_params : dict
            Orientation parameters
        timestamps : np.ndarray
            Timestamps for each frame
        sampling_rate : float
            Sampling rate in Hz

        Returns
        -------
        np.ndarray
            Orientation in radians, shape (n_frames,)
        """
        from spyglass.position.utils.orientation import (
            bisector_orientation,
            no_orientation,
            smooth_orientation,
            two_pt_orientation,
        )

        method = orient_params["method"]

        # Flatten MultiIndex to single-level for utility functions
        pose_flat = self._flatten_multiindex(pose_df)

        # Calculate raw orientation based on method
        if method == "two_pt":
            orientation = two_pt_orientation(
                pose_flat,
                point1=orient_params["bodypart1"],
                point2=orient_params["bodypart2"],
            )
        elif method == "bisector":
            orientation = bisector_orientation(
                pose_flat,
                led1=orient_params["led1"],
                led2=orient_params["led2"],
                led3=orient_params["led3"],
            )
        elif method == "none":
            orientation = no_orientation(pose_flat)
        else:
            raise ValueError(
                f"Unknown orientation method: {method}"
            )  # pragma: no cover

        # Apply smoothing if requested
        if orient_params.get("smooth", False):
            smooth_params = orient_params.get("smoothing_params", {})
            std_dev = smooth_params.get("std_dev", 0.001)
            interpolate = orient_params.get("interpolate", True)

            orientation = smooth_orientation(
                orientation, timestamps, std_dev, interpolate
            )

        return orientation

    def _calculate_centroid(
        self, pose_df: pd.DataFrame, centroid_params: dict
    ) -> np.ndarray:
        """Calculate centroid from pose data.

        Parameters
        ----------
        pose_df : pd.DataFrame
            Pose DataFrame
        centroid_params : dict
            Centroid parameters

        Returns
        -------
        np.ndarray
            Centroid positions, shape (n_frames, 2)
        """
        from spyglass.position.utils.centroid import calculate_centroid

        # Flatten MultiIndex
        pose_flat = self._flatten_multiindex(pose_df)

        # Calculate centroid
        max_sep = centroid_params.get("max_LED_separation", None)
        centroid = calculate_centroid(
            pose_flat, centroid_params["points"], max_sep
        )

        return centroid

    def _smooth_position(
        self,
        position: np.ndarray,
        timestamps: np.ndarray,
        sampling_rate: float,
        smooth_params: dict,
    ) -> np.ndarray:
        """Apply interpolation and smoothing to position data.

        Parameters
        ----------
        position : np.ndarray
            Position array, shape (n_frames, 2)
        timestamps : np.ndarray
            Timestamps
        sampling_rate : float
            Sampling rate in Hz
        smooth_params : dict
            Smoothing parameters

        Returns
        -------
        np.ndarray
            Smoothed position, shape (n_frames, 2)
        """
        from spyglass.position.utils.interpolation import (
            get_smoothing_function,
            interp_position,
        )
        from spyglass.position.utils.orientation import get_span_start_stop

        # Create DataFrame for processing
        pos_df = pd.DataFrame(position, columns=["x", "y"], index=timestamps)

        # Step 1: Interpolation
        if smooth_params.get("interpolate", False):
            interp_params = smooth_params.get("interp_params", {})

            # Find NaN spans
            is_nan = np.isnan(pos_df["x"]) | np.isnan(pos_df["y"])
            if np.any(is_nan):
                nan_indices = np.where(is_nan)[0]
                nan_spans = get_span_start_stop(nan_indices)

                pos_df = interp_position(
                    pos_df,
                    nan_spans,
                    max_pts_to_interp=interp_params.get(
                        "max_pts_to_interp", None
                    ),
                    max_cm_to_interp=interp_params.get(
                        "max_cm_to_interp", None
                    ),
                )

        # Step 2: Smoothing
        if smooth_params.get("smooth", False):
            smoothing_params = smooth_params["smoothing_params"]
            method = smoothing_params["method"]
            smooth_func = get_smoothing_function(method)

            # Apply smoothing based on method
            if method == "moving_avg":
                pos_df = smooth_func(
                    pos_df,
                    smoothing_duration=smoothing_params["smoothing_duration"],
                    sampling_rate=sampling_rate,
                )
            elif method == "savgol":
                pos_df = smooth_func(
                    pos_df,
                    window_length=smoothing_params["window_length"],
                    polyorder=smoothing_params.get("polyorder", 3),
                )
            elif method == "gaussian":
                pos_df = smooth_func(
                    pos_df,
                    std_dev=smoothing_params["std_dev"],
                    sampling_rate=sampling_rate,
                )

        return pos_df[["x", "y"]].values

    @staticmethod
    def _calculate_velocity(
        position: np.ndarray,
        timestamps: np.ndarray,
        smooth_std_dev: float = None,
    ) -> tuple:
        from spyglass.position.utils.velocity import compute_velocity

        return compute_velocity(
            position, timestamps, smooth_std_dev=smooth_std_dev
        )

    @staticmethod
    def _flatten_multiindex(pose_df: pd.DataFrame) -> pd.DataFrame:
        from spyglass.position.utils.general import flatten_multiindex

        return flatten_multiindex(pose_df)

    def _store_pose_nwb(
        self,
        key: dict,
        orientation: np.ndarray,
        centroid: np.ndarray,
        velocity: np.ndarray,
        speed: np.ndarray,
        timestamps: np.ndarray,
        sampling_rate: float,
    ) -> tuple:
        """Store processed pose data in NWB file.

        Accepts either 2D centroid/velocity ``(n, 2)`` or 3D ``(n, 3)``.

        Parameters
        ----------
        key : dict
            Primary key (must include ``nwb_file_name``).
        orientation : np.ndarray
            Orientation in radians, shape ``(n,)``.
        centroid : np.ndarray
            Centroid positions.  Shape ``(n, 2)`` for 2D (x, y) or
            ``(n, 3)`` for 3D (x, y, z) in cm.
        velocity : np.ndarray
            Velocity vector matching centroid dimensionality.
            Shape ``(n, 2)`` → columns ``(vx, vy, speed)`` stored.
            Shape ``(n, 3)`` → columns ``(vx, vy, vz, speed)`` stored.
        speed : np.ndarray
            Scalar Euclidean speed, shape ``(n,)``, cm/s.
        timestamps : np.ndarray
            Timestamps.
        sampling_rate : float
            Sampling rate in Hz.

        Returns
        -------
        tuple
            ``(analysis_file_name, obj_ids)`` where ``obj_ids`` has keys
            ``'orient'``, ``'centroid'``, ``'velocity'``, ``'smoothed_pose'``.
        """
        import pynwb

        METERS_PER_CM = 0.01
        is_3d = centroid.ndim == 2 and centroid.shape[1] == 3

        a_fname = AnalysisNwbfile().create(key["nwb_file_name"])
        nwb_analysis_file = AnalysisNwbfile()

        ref_frame = "rig_origin" if is_3d else "(0,0) is top left"
        centroid_desc = (
            "Centroid position (x, y, z) in cm"
            if is_3d
            else "Centroid position (x, y) in cm"
        )

        position = pynwb.behavior.Position(name="centroid")
        position.create_spatial_series(
            name="centroid",
            timestamps=timestamps,
            data=centroid,
            reference_frame=ref_frame,
            conversion=METERS_PER_CM,
            description=centroid_desc,
            comments="Calculated from pose estimation bodyparts",
        )

        orientation_ts = pynwb.behavior.CompassDirection(name="orientation")
        orientation_ts.create_spatial_series(
            name="orientation",
            timestamps=timestamps,
            data=orientation,
            conversion=1.0,
            unit="radians",
            description="Animal orientation in radians (XY-plane heading)",
            comments="Counter-clockwise from positive x-axis, range [-π, π]",
        )

        # Store velocity + speed as one timeseries:
        # 2D: [vx, vy, speed] (n, 3)
        # 3D: [vx, vy, vz, speed] (n, 4)
        velocity_data = np.column_stack([velocity, speed])
        vel_desc = (
            "x_velocity, y_velocity, z_velocity, speed"
            if is_3d
            else "x_velocity, y_velocity, speed"
        )
        velocity_ts = pynwb.behavior.BehavioralTimeSeries(name="velocity")
        velocity_ts.create_timeseries(
            name="velocity",
            timestamps=timestamps,
            data=velocity_data,
            unit="cm/s",
            description=vel_desc,
            comments="Velocity vector and scalar Euclidean speed in cm/s",
        )

        smoothed_pose = pynwb.behavior.Position(name="smoothed_pose")
        smoothed_pose.create_spatial_series(
            name="smoothed_position",
            timestamps=timestamps,
            data=centroid,
            reference_frame=ref_frame,
            conversion=METERS_PER_CM,
            description="Smoothed position in cm",
            comments="Interpolated and smoothed centroid position",
        )

        obj_ids = {
            "orient": nwb_analysis_file.add_nwb_object(a_fname, orientation_ts),
            "centroid": nwb_analysis_file.add_nwb_object(a_fname, position),
            "velocity": nwb_analysis_file.add_nwb_object(a_fname, velocity_ts),
            "smoothed_pose": nwb_analysis_file.add_nwb_object(
                a_fname, smoothed_pose
            ),
        }

        nwb_analysis_file.add(
            nwb_file_name=key["nwb_file_name"],
            analysis_file_name=a_fname,
        )

        return a_fname, obj_ids
