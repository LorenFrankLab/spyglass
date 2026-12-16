"""DataJoint tables for grouping video files used in pose estimation.

Typical workflow
----------------
1. Create a video file group from a session epoch or explicit file list::

       VidFileGroup.create_from_epoch(
           nwb_file_name="subject20230101.nwb", epoch=1
       )
       # or from an explicit list of paths
       VidFileGroup.create_from_files(
           ["video1.mp4", "video2.mp4"],
           description="two-camera run 1"
       )

2. The resulting ``vid_group_id`` is used as a foreign key in
   ``PoseEstimSelection`` to link a model to its input videos.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import datajoint as dj
from datajoint.hash import key_hash

from spyglass.common import VideoFile
from spyglass.common.common_device import CameraDevice
from spyglass.utils import SpyglassMixin


# Parameter dataclasses for methods with 5+ parameters
@dataclass
class VideoGroupParams:
    """Parameter object for video group creation from directory."""

    directory: Union[str, Path]
    description: str
    vid_group_id: Optional[str] = None
    pattern: str = "*.mp4"
    recursive: bool = False


# TODO: Rename to a shared prefix before release; "cbroz_" is a
# developer namespace and "v3" does not match the pipeline's name.
schema = dj.schema("cbroz_position_v3_video")


def _subject_in_path(subject_id: str, video_path: str) -> bool:
    """Whether *subject_id* appears in *video_path* as its own token.

    A bare substring test matches a longer name: subject ``J1`` is inside
    ``/videos/J16_20210529_run1.mp4``, which links a model to the wrong
    animal silently. A match therefore requires the characters either side to
    be non-alphanumeric. ``\\b`` is not usable, since ``_`` is a word
    character and ``J1_2021...`` is the common spelling.

    Parameters
    ----------
    subject_id : str
        The session's subject.
    video_path : str
        Path as it appears in the DLC config's ``video_sets``.

    Returns
    -------
    bool
        True when the subject appears as a whole token.
    """
    for match in re.finditer(re.escape(subject_id), video_path):
        before = video_path[match.start() - 1] if match.start() else ""
        after = video_path[match.end() : match.end() + 1]
        if not before.isalnum() and not after.isalnum():
            return True
    return False


# ---------------------------------------------------------------------------
# Multi-camera rig and calibration
# ---------------------------------------------------------------------------


@schema
class CameraRig(SpyglassMixin, dj.Manual):
    """Physical multi-camera rig configuration.

    A rig groups one or more cameras that are physically co-located and used
    together for a recording.  Each camera slot is described by
    :class:`CameraRig.Camera`, which links a zero-based index to a
    :class:`~spyglass.common.common_device.CameraDevice` entry, the
    authoritative source for camera identity and ``meters_per_pixel``.

    Insert order: :class:`~spyglass.common.common_device.CameraDevice` →
    :class:`CameraRig` → :class:`CameraRig.Camera` → :class:`Calibration` →
    :class:`Calibration.Camera`.

    Attributes
    ----------
    camera_rig_id : str
        Human-readable name for the rig (e.g. ``"stereo_rig_1"``).
    description : str
        Free-text description of the rig.
    n_cameras : int
        Number of camera slots in this rig.
    """

    definition = """
    camera_rig_id: varchar(32)      # human-readable rig name
    ---
    description: varchar(255)       # free-text description
    n_cameras: int                  # expected number of cameras in rig
    """

    class Camera(dj.Part):
        """Individual camera slot in a rig.

        Each slot maps a zero-based index (the camera's position in the rig)
        to a :class:`~spyglass.common.common_device.CameraDevice` entry, which
        is the authoritative source for camera identity and
        ``meters_per_pixel``.

        Attributes
        ----------
        camera_rig_id : str
            Foreign key to the parent :class:`CameraRig`.
        camera_index : int
            Zero-based camera slot index within the rig.
        camera_name : str
            Foreign key to :class:`~spyglass.common.common_device.CameraDevice`
            Must exist there before inserting into this table.
        """

        definition = """
        -> master
        camera_index: int           # 0-based camera slot in rig
        ---
        -> CameraDevice             # physical camera device (source of truth)
        """


@schema
class Calibration(SpyglassMixin, dj.Manual):
    """Camera calibration parameters for a :class:`CameraRig`.

    Per-camera intrinsic and extrinsic parameters are stored in the
    :class:`Calibration.Camera` part table.

    Intrinsics (per camera)
    -----------------------
    ``fx``, ``fy``
        Focal length in pixels along x and y axes.
    ``cx``, ``cy``
        Principal point (optical centre) in pixels.
    ``dist_coeffs``
        Radial and tangential distortion coefficients ``[k1, k2, p1, p2]``.

    Extrinsics (per camera, relative to rig origin)
    ------------------------------------------------
    ``R``
        3×3 rotation matrix (camera-to-rig).
    ``t``
        3-element translation vector in metres (camera-to-rig).

    Attributes
    ----------
    camera_rig_id : str
        Foreign key to the parent :class:`CameraRig`.
    calibration_id : str
        Human-readable identifier, e.g. ``"2026-05-01"`` or ``"run1"``.
    calibration_date : date
        Date the calibration was performed.
    notes : str
        Optional free-text notes.
    """

    definition = """
    -> CameraRig
    calibration_id: varchar(32)     # e.g. date-stamped ID or 'run1'
    ---
    calibration_date: date          # date calibration was performed
    notes = '': varchar(255)        # optional free-text notes
    """

    class Camera(dj.Part):
        """Per-camera intrinsic and extrinsic parameters.

        Intrinsics dict format::

            {
                "fx": float, "fy": float,
                "cx": float, "cy": float,
                "dist_coeffs": [k1, k2, p1, p2],
            }

        Extrinsics dict format::

            {
                "R": [[...], [...], [...]],  # 3x3 rotation matrix
                "t": [tx, ty, tz],           # translation in metres
            }

        Attributes
        ----------
        camera_rig_id : str
            Inherited from :class:`CameraRig` via the parent
            :class:`Calibration`.
        camera_index : int
            Foreign key to :class:`CameraRig.Camera`. The camera slot must
            be registered in the rig before calibration can be stored.
        intrinsics : dict
            Focal length, principal point, and distortion coefficients.
        extrinsics : dict
            Rotation matrix and translation relative to rig origin.
        image_size : list
            ``[width_px, height_px]`` of calibration images.
        """

        definition = """
        -> master
        -> CameraRig.Camera         # enforces slot exists in the rig
        ---
        intrinsics: blob            # dict: fx, fy, cx, cy, dist_coeffs
        extrinsics: blob            # dict: R (3x3), t (3,) camera-to-rig
        image_size: blob            # [width_px, height_px]
        """


# ---------------------------------------------------------------------------
# Video file groups
# ---------------------------------------------------------------------------


# Design note: VidFileGroup lives in the position schema (not common)
# because Calibration is tightly coupled to the pose pipeline.
# A future refactor could split them if VidFileGroup is needed elsewhere.


@schema
class VidFileGroup(SpyglassMixin, dj.Manual):
    definition = """
    vid_group_id: varchar(32)
    ---
    description: varchar(255)
    """

    class File(dj.Part):
        definition = """
        -> master
        -> VideoFile
        ---
        camera_index = -1: tinyint   # 0-based camera slot; -1 for single-cam groups
        """

    class ExternalVideo(dj.Part):
        """Training media that is not, and may never be, in ``VideoFile``.

        Model provenance for pretrained imports. Two cases motivate it:

        - **Pilot / scoping videos**, recorded to test whether tracking is
          feasible. Registrable in principle, but they are not recording
          sessions, so a ``Session`` row does not describe them.
        - **DLC Model Zoo models**, whose training videos do not exist
          publicly. DLC ships those configs with ``video_sets:`` empty, so
          there is a *source* but no paths at all.

        Recording them here keeps the media documented and queryable without
        claiming they are sessions. A fabricated ``Session`` is
        indistinguishable from real data downstream.

        These are **not** ``File`` rows, so a group holding only these has no
        session link, and ``get_nwb_file()`` still refuses it, so such a
        model never backs a ``PoseV2`` entry.

        Attributes
        ----------
        external_video_id : int
            0-based index within the group.
        path : str, optional
            Original path, when one is known. NULL for zoo models.
        source : str
            Where it came from, e.g. ``'dlc-modelzoo:superanimal_topviewmouse'``
            or ``'external-project'``.
        note : str
            Free text.
        """

        definition = """
        -> master
        external_video_id: int          # 0-based index within the group
        ---
        path = NULL : varchar(255)      # original path, when known
        source = '' : varchar(255)      # e.g. dlc-modelzoo:<name>
        note = ''   : varchar(255)
        """

    class Calibration(dj.Part):
        """Optional calibration set linked to a multi-camera video group.

        Associates a :class:`~spyglass.position.v2.video.Calibration` entry
        with a video group, enabling per-camera intrinsic/extrinsic lookup
        during 3-D pose reconstruction.
        """

        definition = """
        -> master
        -> Calibration
        """

    def insert(self, rows, **kwargs):
        """Insert each row through :meth:`insert1`, so validation runs.

        ``dj.Table.insert1`` delegates to ``insert``, so a plain
        ``insert([...])`` would otherwise reach the database without
        resolving the files or deriving the group id.

        Parameters
        ----------
        rows : iterable
            Rows to insert, each as :meth:`insert1` accepts them.

        Returns
        -------
        list[dict]
            One ``{"vid_group_id": ...}`` per row, in order.
        """
        return [self.insert1(row, **kwargs) for row in rows]

    def insert1(self, key, **kwargs):
        """Insert video file group with automatic ID generation.

        If vid_group_id is not provided, it is derived by hashing the
        resolved ``VideoFile`` keys via key_hash (deterministic across
        processes, and independent of the order they were passed in).

        Parameters
        ----------
        key : dict
            Dictionary with 'vid_group_id' (str or int, optional),
            'description' (str), and files (list of VideoFile keys)
        **kwargs
            Additional arguments passed to parent insert1()

        Returns
        -------
        dict
            Dictionary with the inserted vid_group_id as a str

        Raises
        ------
        TypeError
            If *key* is not a dictionary.
        ValueError
            If files were requested but none resolve to a ``VideoFile`` entry
            and no ``external_videos`` were given, or if ``camera_indices``
            does not match the number of requested files.

        Examples
        --------
        >>> VidFileGroup().insert1({
        ...     "vid_group_id": "my_video_group",
        ...     "description": "Training videos for model X"
        ... })
        {'vid_group_id': 'my_video_group'}
        >>>
        >>> VidFileGroup().insert1({"description": "Auto-ID group"})
        {'vid_group_id': 'a3f2c1d4e5b6a7f8'}
        """
        # NOTE: Allowing a descriptive group ID relies on users to enforce
        # list uniqueness and consistency. The hash fallback provides a
        # deterministic ID fallback, but doesn't prevent duplicates.

        if not isinstance(key, dict):  # Typing gate-keep
            raise TypeError(f"Key must be a dictionary, got {type(key)}")

        # Unpack input
        description_key = dict(description=key.get("description", ""))

        # Validate files all exist in VideoFile table
        files = key.get("files", [])  # Allow single dict or list of dicts
        file_list = [files] if isinstance(files, dict) else files
        if len(file_list) and not isinstance(file_list[0], dict):
            file_list = [  # If strings, try to fetch keys from paths
                VideoFile().fetch_key_from_path(str(f)) for f in file_list
            ]

        # Argument check before any lookup: a length mismatch is knowable
        # from the inputs alone, and rejecting it here keeps a caller's
        # camera_indices[i] paired with file_list[i] below.
        camera_indices = key.get("camera_indices")
        if camera_indices is not None and len(camera_indices) != len(file_list):
            raise ValueError(
                f"camera_indices length ({len(camera_indices)}) must match "
                f"number of requested video files ({len(file_list)})."
            )

        # Resolve each requested file on its own, keeping input order, so a
        # caller's camera_indices[i] belongs to file_list[i]. A single
        # relational fetch returns database order instead.
        resolved = []
        for entry in file_list:
            matches = (VideoFile() & entry).fetch("KEY", as_dict=True)
            resolved.append(matches[0] if len(matches) == 1 else None)

        vid_files = [pk for pk in resolved if pk is not None]
        external_videos = key.get("external_videos") or []
        if file_list and not vid_files and not external_videos:
            # The ID is derived from the resolved files, so a group with none
            # of its requested videos would take the hash of an empty list --
            # the same value for every such group, which `skip_duplicates`
            # then folds together.
            raise ValueError(
                "None of the requested video files resolve to a VideoFile "
                f"entry: {files}\n\nRegister the session's videos first with "
                "`VideoFile().insert_from_nwbfile(nwb_file_name)`, or pass "
                "them as `external_videos` to record media that is not a "
                "Spyglass session."
            )
        if len(vid_files) != len(file_list):
            missing = [f for f, pk in zip(file_list, resolved) if pk is None]
            self._warn_msg(
                "Some provided files did not resolve to exactly one "
                f"VideoFile entry. Unresolved: {missing}"
            )

        vid_group_key = dict(
            vid_group_id=str(  # Allows user-specified ID or hash fallback
                key.get("vid_group_id")
                # Sorted: the ID identifies the set of files, so it must not
                # depend on the order they were passed in.
                or key_hash(
                    {
                        "files": sorted(
                            vid_files, key=lambda d: tuple(sorted(d.items()))
                        ),
                        # An external-only group has no File rows, so its
                        # media is the only identity it carries. Hashing the
                        # files alone gave every such group the same ID.
                        "external": sorted(
                            str(e.get("path") if isinstance(e, dict) else e)
                            for e in external_videos
                        ),
                    }
                )
            )
        )
        existing = self & vid_group_key
        if existing:
            existing_vids = (self.File() & vid_group_key).fetch("nwb_file_name")
            self._warn_msg(
                f"Video group with ID '{vid_group_key['vid_group_id']}' already "
                f"exists with {len(existing_vids)} files:\n\t{existing_vids}\n"
                "Skipping insert."
            )
            return vid_group_key

        # Build per-file rows, pairing each camera_index with the file the
        # caller gave at that position.
        file_rows = []
        for position, pk in enumerate(resolved):
            if pk is None:
                continue
            row = dict(vid_group_key, **pk)
            if camera_indices is not None:
                row["camera_index"] = int(camera_indices[position])
            file_rows.append(row)

        # Provenance for training media not in VideoFile. Accepts plain
        # paths or dicts with path/source/note. See ExternalVideo's docstring.
        external_rows = []
        for i, ext in enumerate(external_videos):
            ext = ext if isinstance(ext, dict) else {"path": str(ext)}
            external_rows.append(
                dict(
                    vid_group_key,
                    external_video_id=i,
                    path=ext.get("path"),
                    source=ext.get("source", ""),
                    note=ext.get("note", ""),
                )
            )

        # Not super().insert1: that delegates to self.insert, which
        # routes back here.
        super().insert([dict(vid_group_key, **description_key)], **kwargs)
        self.File().insert(file_rows)
        if external_rows:
            self.ExternalVideo().insert(external_rows)

        return vid_group_key

    @classmethod
    def create_from_files(
        cls,
        video_files: List[Union[str, Path, Dict]],
        description: str,
        vid_group_id: Union[str, None] = None,
        camera_indices: Optional[List[int]] = None,
    ) -> dict:
        """Create a video group from a list of video files.

        Parameters
        ----------
        video_files : List[Union[str, Path, Dict]]
            Video file paths, or ``VideoFile`` primary-key dicts. Paths are
            resolved through ``VideoFile.fetch_key_from_path``, which requires
            the file to exist on disk; keys are matched directly.
        description : str
            Description of the video group.
        vid_group_id : Union[str, None], optional
            Video group ID.  When ``None``, derived by hashing the resolved
            ``VideoFile`` keys, so the ID identifies the set of videos.
        camera_indices : List[int], optional
            Zero-based camera slot index for each entry in *video_files*.
            Must have the same length as *video_files* when provided.
            Defaults to ``-1`` (single-camera sentinel) for all files.

        Returns
        -------
        dict
            Dictionary with 'vid_group_id' key.

        Raises
        ------
        ValueError
            If *video_files* is empty, videos are not found in VideoFile, or
            *camera_indices* length does not match *video_files*.

        Examples
        --------
        >>> # Single-camera group (camera_index defaults to -1)
        >>> group_key = VidFileGroup.create_from_files(
        ...     video_files=["/path/to/video.mp4"],
        ...     description="single-cam run"
        ... )
        >>> # Multi-camera group with explicit indices
        >>> group_key = VidFileGroup.create_from_files(
        ...     video_files=["/cam0.mp4", "/cam1.mp4"],
        ...     description="stereo run",
        ...     camera_indices=[0, 1],
        ... )
        """
        if not video_files:
            raise ValueError("video_files list cannot be empty")

        # One pass through `insert1`, which resolves the files, derives the ID
        # from the resolved set, and inserts the group with its membership.
        # Inserting the group first and calling `add_files` after hashed an
        # empty list, so every auto-generated ID was the same constant.
        return cls().insert1(
            {
                "vid_group_id": vid_group_id,
                "description": description,
                "files": video_files,
                "camera_indices": camera_indices,
            },
            skip_duplicates=True,
        )

    @classmethod
    def create_from_directory(cls, params: VideoGroupParams) -> dict:
        """Create a video group from all videos in a directory.

        Parameters
        ----------
        params : VideoGroupParams
            Consolidated parameters for video group creation

        Returns
        -------
        dict
            Dictionary with 'vid_group_id' key

        Raises
        ------
        ValueError
            If directory doesn't exist or no videos found

        Examples
        --------
        >>> # Create group from directory with defaults
        >>> group_key = VidFileGroup.create_from_directory(
        ...     VideoGroupParams(
        ...         directory="/path/to/videos",
        ...         description="All training videos"
        ...     )
        ... )
        >>>
        >>> # Create with custom pattern and recursive search
        >>> group_key = VidFileGroup.create_from_directory(
        ...     VideoGroupParams(
        ...         directory="/path/to/videos",
        ...         description="AVI files recursively",
        ...         pattern="*.avi",
        ...         recursive=True
        ...     )
        ... )
        """
        directory = Path(params.directory)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        if not directory.is_dir():
            raise ValueError(f"Path is not a directory: {directory}")

        # Find video files
        if params.recursive:
            video_files = list(directory.rglob(params.pattern))
        else:
            video_files = list(directory.glob(params.pattern))

        if not video_files:
            raise ValueError(
                f"No video files found matching pattern '{params.pattern}' "
                f"in {directory}"
            )

        cls()._info_msg(
            f"Found {len(video_files)} video files in {directory} "
            f"matching '{params.pattern}'"
        )

        return cls.create_from_files(
            video_files=video_files,
            description=params.description,
            vid_group_id=params.vid_group_id,
        )

    @classmethod
    def add_files(
        cls,
        vid_group_id: str,
        video_files: List[Union[str, Path]],
        camera_indices: Optional[List[int]] = None,
    ) -> List:
        """Add video files to an existing video group.

        Parameters
        ----------
        vid_group_id : str
            Video group ID to add files to.
        video_files : List[Union[str, Path]]
            List of video file paths to add.
        camera_indices : List[int], optional
            Zero-based camera slot index for each file in *video_files*.
            Defaults to ``-1`` (single-camera sentinel) for all files.

        Returns
        -------
        list
            List of inserted file rows.

        Raises
        ------
        ValueError
            If the video group doesn't exist or *camera_indices* length
            does not match the number of found video files.  Videos not
            found in VideoFile are skipped with a warning.

        Examples
        --------
        >>> VidFileGroup.add_files("grp1", ["/path/to/new_video.mp4"])
        >>> VidFileGroup.add_files(
        ...     "grp1", ["/cam0.mp4", "/cam1.mp4"], camera_indices=[0, 1]
        ... )
        """
        if not (cls() & {"vid_group_id": vid_group_id}):
            raise ValueError(f"Video group not found: {vid_group_id}")

        resolved = []
        for video_path in video_files:
            try:
                key = VideoFile().fetch_key_from_path(str(video_path))
                resolved.append(key)
            except (ValueError, FileNotFoundError):
                cls()._warn_msg(
                    f"Video not found in VideoFile table, skipping: {video_path}"
                )

        if (
            camera_indices is not None
            and resolved
            and len(camera_indices) != len(resolved)
        ):
            raise ValueError(
                f"camera_indices length ({len(camera_indices)}) must match "
                f"number of found video files ({len(resolved)})."
            )

        inserts = []
        for i, vf_key in enumerate(resolved):
            row = dict(vf_key, vid_group_id=vid_group_id)
            if camera_indices is not None:
                row["camera_index"] = int(camera_indices[i])
            inserts.append(row)

        cls().File().insert(inserts, skip_duplicates=True)
        return inserts

    @classmethod
    def create_from_dlc_config(
        cls,
        config_path: Union[str, Path],
        description: str = None,
        vid_group_id: Union[str, None] = None,
        vid_file_matches: Optional[Dict[str, Optional[Dict[str, str]]]] = None,
        external_videos: bool = False,
    ) -> dict:
        """Create a VidFileGroup from a DLC project config.yaml.

        Matches each video path in the config against a Spyglass session via
        three passes (subject+date → NWB stem → basename).  Any path that
        cannot be resolved automatically must be supplied via
        ``vid_file_matches``; a ``ValueError`` naming the unresolved paths and
        a copy-paste re-run snippet is raised otherwise.

        Calls ``VideoFile.update_entries()`` first, so a row ingested before
        ``VideoFile.path`` existed is matchable by the time narrowing reads
        it. That is a no-op once every row holds a path.

        Parameters
        ----------
        config_path : Union[str, Path]
            Path to the DLC config.yaml file.
        description : str, optional
            Description for the VidFileGroup.
            Defaults to ``"DLC project: <Task> (<date>)"``.
        vid_group_id : str, optional
            Video group ID.  When ``None``, derived by hashing the resolved
            ``VideoFile`` keys, so the ID identifies the set of videos.
        external_videos : bool, optional
            Record unresolved paths as :class:`VidFileGroup.ExternalVideo` rows
            instead of raising. For pretrained-model imports whose training
            videos are not Spyglass sessions: pilot or scoping footage, or zoo
            models whose videos do not exist. Default False, so the strict
            behaviour is unchanged unless a caller opts out.

            The resulting group has no ``File`` rows, so it has no session link
            and cannot back inference; that guard is untouched.
        vid_file_matches : dict, optional
            Explicit overrides for video paths that automatic matching cannot
            resolve.  Keys are video path strings exactly as they appear in
            ``video_sets`` of the DLC config; values are VideoFile primary-key
            dicts (must include at least ``"nwb_file_name"``).  Paths already
            resolved by automatic matching are ignored::

                VidFileGroup.create_from_dlc_config(
                    config_path="/path/to/config.yaml",
                    vid_file_matches={
                        "/nimbus/.../video_A.mp4": {
                            "nwb_file_name": "SC38_20230606_.nwb",
                            "epoch": 1,
                            "video_file_num": 0,
                        },
                    },
                )

        Returns
        -------
        dict
            Dictionary with ``vid_group_id`` key.

        Raises
        ------
        FileNotFoundError
            If config_path does not exist.
        ValueError
            If any video path could not be matched and no override was
            supplied via ``vid_file_matches``.
        """
        from spyglass.position.utils.yaml_io import load_yaml

        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"DLC config not found: {config_path}")

        config = load_yaml(config_path)

        task = config.get("Task", "unknown")
        date = config.get("date", "unknown")
        video_paths = list(config.get("video_sets", {}).keys())

        if description is None:
            description = f"DLC project: {task} ({date})"

        from spyglass.common import Nwbfile, Session

        # Fill any null VideoFile.path before matching. Pass 2 narrows by
        # comparing stored paths, so a row ingested before the column existed
        # matches nothing and the import fails on a path that is registered.
        # The scan `fetch_key_from_path` declines by default is affordable
        # here: importing a project is rare and interactive, and this is one
        # query once every row has a path. A failure to backfill is reported
        # and does not stop the import, which has other passes to try.
        try:
            VideoFile.update_entries()
        except Exception as err:  # noqa: BLE001
            cls()._warn_msg(
                f"Could not backfill VideoFile.path: {type(err).__name__}: "
                f"{err}\nMatching continues; run VideoFile.update_entries() "
                "to see the full report."
            )

        # matched: video_path -> VideoFile PK dict
        #   {"nwb_file_name": ..., "epoch": ..., "video_file_num": ...}
        # None means not yet resolved.  Completeness = no None values remain.
        matched: Dict[str, Optional[Dict[str, str]]] = {
            vp: None for vp in video_paths
        }

        # ambiguous: video_path -> list of VideoFile candidate rows.
        # Set when the session (NWB) was found but narrowing could not pick one.
        ambiguous: Dict[str, List[Dict]] = {}

        # Pre-populate from caller-supplied overrides, resolving each to one
        # full primary key: a partial key can name several recordings and a
        # wrong one none, and neither identifies a video.
        if vid_file_matches:
            for vp, key_dict in vid_file_matches.items():
                if vp not in matched or key_dict is None:
                    continue
                candidates = (VideoFile() & key_dict).fetch("KEY", as_dict=True)
                if len(candidates) == 1:
                    matched[vp] = candidates[0]
                elif candidates:
                    ambiguous[vp] = candidates

        unresolved: set = {vp for vp, m in matched.items() if m is None}

        def _record_match(restriction, vp):
            """Narrow VideoFile lookup for path, updating parent variables."""
            key, cands = VideoFile()._get_key_for_video_path(vp, restriction)
            matched[vp] = key
            if not key:
                ambiguous[vp] = cands
            unresolved.discard(vp)

        # ── Pass 1: subject_id + YYYYMMDD in the video path ─────────────────
        if unresolved:  # TODO: After #1647, have upstream own parsing
            all_sessions = Session().with_date_str.fetch(as_dict=True)
            for vp in list(unresolved):
                # Every matching session, not the first: one animal can have
                # several sessions on one day, and accepting either would
                # link the model to an arbitrary recording.
                hits = [
                    session
                    for session in all_sessions
                    if session["subject_id"]
                    and session["session_date_str"] in vp
                    and _subject_in_path(session["subject_id"], vp)
                ]
                if len(hits) == 1:
                    _record_match(
                        {"nwb_file_name": hits[0]["nwb_file_name"]}, vp
                    )

        # ── Pass 2: NWB stem as substring ────────────────────────────────────
        if unresolved:
            for nwb_name in Nwbfile().fetch("nwb_file_name"):
                if not unresolved:
                    break
                nwb_stem = nwb_name.removesuffix("_.nwb").removesuffix(".nwb")
                for vp in list(unresolved):
                    if nwb_stem in vp:
                        _record_match({"nwb_file_name": nwb_name}, vp)

        # ── Pass 3: video basename (copy_videos=True fallback) ───────────────
        if unresolved:
            rows = VideoFile().fetch("nwb_file_name", "path", as_dict=True)
            for vp in list(unresolved):
                # A basename repeats across sessions, so accept it only when
                # exactly one video carries it.
                basename = Path(vp).name
                hits = [
                    row
                    for row in rows
                    if row["path"] and Path(row["path"]).name == basename
                ]
                if len(hits) == 1:
                    _record_match(
                        {"nwb_file_name": hits[0]["nwb_file_name"]}, vp
                    )

        # ── Resolve ambiguity ────────────────────────────────────────────────
        # In test mode, accept the first candidate with a warning.
        # Otherwise treat ambiguous paths the same as unresolved ones.
        if ambiguous:
            if cls()._test_mode:
                for vp, cands in ambiguous.items():
                    matched[vp] = {
                        k: cands[0][k]
                        for k in ("nwb_file_name", "epoch", "video_file_num")
                        if k in cands[0]
                    }
                ambiguous.clear()
            else:
                unresolved.update(ambiguous.keys())

        # ── Pass 4: exact basename -> unique full VideoFile PK ──────────────
        # This catches cases where earlier narrowing cannot disambiguate, but
        # the basename uniquely identifies a single VideoFile row.
        if unresolved:
            rows = VideoFile().fetch(
                "nwb_file_name",
                "epoch",
                "video_file_num",
                "path",
                as_dict=True,
            )
            by_basename = {}
            for row in rows:
                path = row.get("path")
                if not path:
                    continue
                basename = Path(path).name
                by_basename.setdefault(basename, []).append(row)

            for vp in list(unresolved):
                basename = Path(vp).name
                candidates = by_basename.get(basename, [])
                if len(candidates) != 1:
                    continue
                chosen = candidates[0]
                matched[vp] = {
                    "nwb_file_name": chosen["nwb_file_name"],
                    "epoch": chosen["epoch"],
                    "video_file_num": chosen["video_file_num"],
                }
                unresolved.discard(vp)

        # ── Unresolved paths: record as external, or hard error ─────────────
        if unresolved and external_videos:
            cls()._warn_msg(
                f"{len(unresolved)}/{len(video_paths)} training video(s) are "
                "not registered in VideoFile; recording them as "
                "VidFileGroup.ExternalVideo provenance instead. This group has "
                "no session link, so it cannot be used for inference. That "
                "is expected for a pretrained-model import."
            )

        if unresolved and not external_videos:
            unresolved_sorted = sorted(unresolved)
            hint_lines = "".join(
                f"            {vp!r}: {{\n"
                f"                # 'nwb_file_name': '...', "
                f"'epoch': ..., 'video_file_num': ...\n"
                f"            }},\n"
                for vp in unresolved_sorted
            )
            raise ValueError(
                f"{len(unresolved)}/{len(video_paths)} video path(s) could not "
                "be unambiguously matched to a Spyglass VideoFile entry.\n\n"
                "Re-run with explicit matches for the unresolved paths:\n\n"
                f"    VidFileGroup.create_from_dlc_config(\n"
                f"        config_path={str(config_path)!r},\n"
                f"        vid_file_matches={{\n"
                f"{hint_lines}"
                f"        }},\n"
                f"    )\n\n"
                "To list VideoFile entries for a session, query:\n"
                "    VideoFile().fetch(\n"
                "        'nwb_file_name', 'epoch', 'video_file_num', 'path',\n"
                "        as_dict=True,\n"
                "    )"
            )

        external_rows = sorted(unresolved) if external_videos else []
        # `matched` is pre-populated with None per path and filled in as passes
        # resolve them; entries still falsy are unresolved (or ambiguous). Only
        # the strict branch used to reach here, so this now needs filtering.
        vid_file_keys = [key for key in matched.values() if key]
        return cls().insert1(
            {
                "description": description,
                "vid_group_id": vid_group_id,
                "external_videos": external_rows,
                "files": vid_file_keys,
            }
        )

    def get_nwb_file(self, vid_group_id: str) -> dict:
        """Get the NWB file common to every video in the group.

        This is the single-session assertion the inference path depends on: a
        ``PoseEstim`` / ``PoseV2`` entry must derive from exactly one
        ``Nwbfile`` so its results have a well-defined session.

        A group **may** legitimately span sessions, since
        ``ModelSelection`` trains one model across several, so this method is
        an assertion made by callers that need one session, not an invariant
        of the table itself.
        Multi-camera (3-D) groups hold one ``File`` row per camera all sharing
        a single parent NWB; those collapse to that common file rather than
        counting once per camera.

        Parameters
        ----------
        vid_group_id : str
            Video group ID to retrieve session info for

        Returns
        -------
        dict
            Dictionary with ``nwb_file_name`` key.

        Raises
        ------
        ValueError
            If the group does not exist, holds no video files, or spans more
            than one NWB file. The three cases carry distinct messages.

        Examples
        --------
        >>> # Get session info for a video group
        >>> session_info = VidFileGroup().get_nwb_file(vid_group_id=123456789)
        >>> print(session_info)
        { "nwb_file_name": "subject1_session1.nwb" }
        """
        if not self & {"vid_group_id": vid_group_id}:
            raise ValueError(f"Video group not found: {vid_group_id}")

        files = self.File() & {"vid_group_id": vid_group_id}
        if not files:
            # insert1 permits creating a group with zero files (it warns and
            # continues), so this is a distinct, reachable user error.
            raise ValueError(
                f"Video group '{vid_group_id}' has no video files. "
                "Add VidFileGroup.File entries, or recreate the group with "
                "files that resolve in the VideoFile table."
            )

        # VideoFile's foreign key already guarantees a TaskEpoch and Session
        # row for every entry, so joining them would narrow nothing.
        distinct_nwbs = set(files.fetch("nwb_file_name"))
        if not len(distinct_nwbs) == 1:
            raise ValueError(
                f"Expected exactly 1 common NWB file across videos in group "
                f"{vid_group_id}, but found {len(distinct_nwbs)}: "
                f"{sorted(distinct_nwbs)}"
            )

        return {"nwb_file_name": distinct_nwbs.pop()}
