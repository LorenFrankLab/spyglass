"""DeepLabCut implementation of the pose-tool strategy.

DeepLabCut imports are deferred into the method that needs them, or guarded
at module level, so this module loads without DeepLabCut installed.
"""

import warnings
from pathlib import Path
from typing import Any, Dict, Set, Union

import yaml

from .dlc_io import read_dlc_model_eval
from .path_helpers import to_stored_path
from .protocols import ModelMetadata, default_pk_name
from .yaml_io import load_yaml
from .tool_strategy_base import PoseToolStrategy

from spyglass.utils import logger

from spyglass.position.utils import suppress_print_from_package

# Guarded rather than deferred so `evaluate_network is None` stays testable.
with suppress_print_from_package():
    try:
        from deeplabcut import evaluate_network
    except (ImportError, RecursionError):
        # RecursionError can occur when TF 2.16+ (Keras 3) is installed
        # without tf-keras; the TF compat loader recurses infinitely. Set
        # TF_USE_LEGACY_KERAS=1 and install tf-keras to restore the TF
        # backend.
        evaluate_network = None


class DLCStrategy(PoseToolStrategy):
    """DeepLabCut tool strategy implementation."""

    # Above this, a PyTorch ``epochs`` value is almost certainly a TensorFlow
    # ``maxiters`` value carried across engines (see ``validate_params``).
    _EPOCHS_SANITY_LIMIT = 10_000

    @property
    def tool_name(self) -> str:
        """``"DLC"``. See ``source_software`` for the spelling NWB stores."""
        return "DLC"

    @property
    def source_software(self) -> str:
        """Canonical software name used in ndx-pose NWB objects."""
        return "DeepLabCut"

    @property
    def confidence_definition(self) -> str:
        """DLC likelihoods lie in [0, 1]."""
        return "DLC likelihood score"

    @property
    def supports_training(self) -> bool:
        """True. DLC trains, evaluates and verifies through this strategy."""
        return True

    def get_required_params(self) -> Set[str]:
        """Parameters DLC training cannot default.

        Returns
        -------
        Set[str]
            ``project_path`` alone. DLC reads the rest of its configuration
            from the project it names.
        """
        return {"project_path"}  # project_path required for DLC training

    def get_skipped_params(self) -> Set[str]:
        """Parameters Spyglass resolves instead of passing to DLC.

        Returns
        -------
        Set[str]
            The video set, model path and analysis file id, which come from
            the tables; and ``device``/``gputouse``, which are runtime
            choices routed through ``populate(make_kwargs=...)``.
        """
        return {
            "video_sets",
            "model_path",
            "analysis_file_id",
            # Device is a runtime choice, not part of a param set's
            # identity. Pass it as
            # ``populate(make_kwargs={"device": ...})``.
            "device",
            "gputouse",
        }

    def get_accepted_params(self) -> Set[str]:
        """Every parameter DLC training reads, across both engines.

        Covers the TensorFlow length knobs (``maxiters``, ``saveiters``) and
        the PyTorch ones (``epochs``, ``save_epochs``); ``validate_params``
        checks which pair suits the configured engine.

        Returns
        -------
        Set[str]
            Core training parameters followed by project metadata.
        """
        return {
            # Core DLC parameters
            "project_path",
            "shuffle",
            "trainingsetindex",
            "maxiters",
            "epochs",  # DLC 3.x PyTorch length knob
            "save_epochs",  # DLC 3.x PyTorch snapshot cadence
            "displayiters",
            "saveiters",
            "net_type",
            "augmenter_type",
            "warmup_epochs",
            "snapshots_epoch",
            "adam_lr",
            "decay_steps",
            "decay_factor",
            "global_scale",
            "location_refinement",
            "locref_stdev",
            "locref_loss_weight",
            "locref_huber_loss",
            "intermediate_supervision",
            "intermediate_supervision_layer",
            "regularize",
            "weight_decay",
            "mirror",
            "crop_pad",
            "scoremap_dir",
            "dataset_type",
            "deterministic",
            "allow_growth",
            "init_weights",
            "multi_step",
            # Project metadata
            "model_prefix",
            "Task",
            "scorer",
            "date",
            "iteration",
            "snapshotindex",
            "batch_size",
            "cropping",
            "x1",
            "x2",
            "y1",
            "y2",
            "corner2move2",
            "move2corner",
            "bodyparts",
            "skeleton",
            "numframes2pick",
            "TrainingFraction",
        }

    def get_default_params(self) -> Dict[str, Any]:
        """Values applied when a parameter set omits them.

        Returns
        -------
        Dict[str, Any]
            A ResNet-50 trained for 200 epochs, snapshotting every 25, on
            shuffle 1 of training set 0. The TensorFlow knobs are present and
            ``None``, which leaves DLC's own defaults in place.
        """
        # DLC 3.x defaults to the PyTorch engine, so the PyTorch-native length
        # knobs (``epochs``/``save_epochs``) are the primary defaults here.
        # ``epochs=200``/``save_epochs=25`` mirror DeepLabCut's own PyTorch
        # defaults, which suit the small (~100-frame) Frank Lab training
        # sets. Do NOT carry a TensorFlow ``maxiters`` value (the old TF default
        # was 1,030,000 *iterations*) into ``epochs``: one epoch is a full pass
        # over the training set (many gradient steps), so ~1e6 epochs is a
        # runaway. The TensorFlow knobs below are retained only for models
        # explicitly trained with ``engine: tensorflow`` (see ``apply_epochs``).
        #
        # This is the fuller informational template; the hashed seed row is
        # the ``dlc_default`` subset in ``ModelParams.default_entries_data``.
        # Both share ``shuffle``/``trainingsetindex``/``model_prefix``/
        # ``epochs``/``save_epochs``; only this template adds the TF knobs and
        # ``net_type``.
        return {
            "shuffle": 1,
            "trainingsetindex": 0,
            "epochs": 200,  # PyTorch engine (DLC 3.x default) length knob
            "save_epochs": 25,  # PyTorch snapshot cadence
            "maxiters": None,  # TensorFlow engine only; None => DLC default
            "displayiters": None,  # TensorFlow engine only
            "saveiters": None,  # TensorFlow engine only
            "model_prefix": "",
            "net_type": "resnet_50",
        }

    def get_parameter_aliases(self) -> Dict[str, list]:
        """Alternative spellings accepted for five DLC parameters.

        Returns
        -------
        Dict[str, list]
            Canonical name to the names that also resolve to it. ``net_type``
            resolves to ``backbone``, so a SLEAP-style parameter set names the
            architecture the same way. ``snapshot_index`` is DLC's API name
            and ``snapshotindex`` its ``config.yaml`` key; V2 stores the
            former and keeps writing the latter into the project file.
        """
        return {
            "model_type": ["approach"],
            "backbone": ["backbone_type", "net_type"],
            "shuffle": ["shuffle_idx"],
            "maxiters": ["max_iters", "training_iterations"],
            "snapshot_index": ["snapshotindex"],
        }

    def validate_params(self, params: dict) -> None:
        """Validate DLC-specific parameters."""
        required = self.get_required_params()
        missing = [k for k in required if k not in params]
        if missing:
            raise ValueError(
                f"DLC training missing required parameters: {missing}"
            )

        # Validate numeric parameters
        for param, param_type in [("shuffle", int), ("trainingsetindex", int)]:
            if param in params and not isinstance(params[param], param_type):
                raise ValueError(
                    f"DLC parameter '{param}' must be {param_type.__name__}"
                )

        # Guardrail for the TF->PyTorch migration trap: ``epochs`` is a full
        # pass over the training set (many gradient steps), so a value in the
        # TF-``maxiters`` range (the old TF default was 1,030,000 *iterations*)
        # is almost certainly a knob carried across engines. Warn rather
        # than fail: a long run is a legitimate request.
        epochs = params.get("epochs")
        if isinstance(epochs, (int, float)) and not isinstance(epochs, bool):
            if epochs > self._EPOCHS_SANITY_LIMIT:
                warnings.warn(
                    f"DLC 'epochs' is {int(epochs)}, which is implausibly "
                    "large for the PyTorch engine (one epoch is a full pass "
                    "over the training set, not a single iteration). This "
                    "looks like a TensorFlow 'maxiters' value carried into "
                    "'epochs'; ~200 epochs is typical. Set 'maxiters' instead "
                    "for a TensorFlow-engine model.",
                    stacklevel=2,
                )

    @staticmethod
    def _is_tf_engine(config: dict) -> bool:
        """Whether the project config selects the TensorFlow engine.

        DLC 3.x defaults to the PyTorch engine
        (``deeplabcut.compat.DEFAULT_ENGINE = Engine.PYTORCH``); an explicit
        ``engine: tensorflow`` (or legacy ``tf``) opts back into TensorFlow.

        Parameters
        ----------
        config : dict
            DLC project configuration.

        Returns
        -------
        bool
            True for the TensorFlow engine, False for PyTorch (the default).
        """
        engine = str((config or {}).get("engine", "pytorch")).lower()
        return "tensorflow" in engine or engine == "tf"

    def apply_epochs(self, params: dict, epochs, config: dict = None) -> dict:
        """Map ``epochs`` onto DLC's engine-specific length knob.

        Resolves the engine from ``config['engine']``: the PyTorch engine
        (DLC 3.x default) consumes ``epochs``; the TensorFlow engine consumes
        ``maxiters``.

        Parameters
        ----------
        params : dict
            Training parameters.
        epochs : int or None
            Requested training length; ``None`` returns *params* unchanged.
        config : dict, optional
            DLC project configuration (for engine resolution).

        Returns
        -------
        dict
            Copy of *params* with the resolved native knob set.
        """
        if epochs is None:
            return params
        params = dict(params)
        if self._is_tf_engine(config):
            params["maxiters"] = int(epochs)
        else:  # PyTorch is the DLC 3.x default
            params["epochs"] = int(epochs)
        return params

    @staticmethod
    def _build_resume_kwargs(*, snapshot_path, epochs=None) -> dict:
        """Build the PyTorch trainer kwargs that resume from a parent snapshot.

        DLC 3.x PyTorch resumes from a checkpoint via ``snapshot_path`` (and
        optionally ``epochs``). TensorFlow-engine weight-resume is not
        supported and is rejected earlier in :meth:`continue_training`
        (``init_weights`` is not a ``train_network`` kwarg), so this helper
        is PyTorch-only.

        Parameters
        ----------
        snapshot_path : str or Path
            Path to the parent model's latest snapshot.
        epochs : int or None, optional
            Additional training length. When ``None``, only the weight path is
            set (length comes from the params already baked by ``apply_epochs``).

        Returns
        -------
        dict
            Keyword arguments to merge into the training parameters.
        """
        kwargs = {"snapshot_path": str(snapshot_path)}
        if epochs is not None:
            kwargs["epochs"] = int(epochs)
        return kwargs

    @staticmethod
    def _shuffle_of(snapshot: Path) -> Union[int, None]:
        """Read the shuffle number out of a snapshot's model-folder name.

        DLC names model folders ``<task>-<date>-trainset<pct>shuffle<n>``, so
        the shuffle a checkpoint belongs to is recoverable from its path.

        Parameters
        ----------
        snapshot : Path
            Path to a snapshot file, nested under ``.../train/``.

        Returns
        -------
        int or None
            The shuffle number, or ``None`` if no ancestor encodes one.
        """
        import re as _re

        for parent in snapshot.parents:
            if match := _re.search(r"shuffle(\d+)", parent.name):
                return int(match.group(1))
        return None

    def _resolve_parent_snapshot(
        self, config: dict, *, shuffle=None, parent_snapshot=None
    ):
        """Locate the snapshot to resume the parent model from.

        Uses *parent_snapshot*, the checkpoint recorded on the parent ``Model``
        row, when it is still on disk. Otherwise falls back to
        :meth:`get_latest_model_info`, which returns the most recently
        modified train directory anywhere in the project; that path serves
        rows predating ``snapshot_path``.

        Returns ``None`` when no resumable snapshot is available, e.g. the
        requested ``shuffle`` differs from the trained one, so weight-resume
        is invalid and the caller should degrade to a fresh (parent-linked)
        train.

        Parameters
        ----------
        config : dict
            DLC project configuration (must include ``project_path``).
        shuffle : int, optional
            Requested shuffle; if it differs from the parent model's shuffle,
            no snapshot is returned.
        parent_snapshot : str or Path, optional
            Snapshot stored on the parent ``Model`` row, as a stored-relative
            or absolute path.

        Returns
        -------
        Path or None
            Snapshot path, or ``None`` if none is resumable.
        """
        from .path_helpers import resolve_model_path

        if parent_snapshot:
            snapshot = resolve_model_path(parent_snapshot)
            if self._fs.exists(snapshot):
                if shuffle is not None and (
                    self._shuffle_of(snapshot) not in (None, shuffle)
                ):
                    return None  # shuffle changed → weights can't be reused
                return snapshot

        info = self.get_latest_model_info(config)
        if not info:
            return None
        if shuffle is not None and info.get("shuffle") != shuffle:
            return None  # shuffle changed → weights can't be reused
        train_dir = Path(info["path"])
        # PyTorch-only: ``continue_training`` rejects TF-engine continuation
        # before this is reached, so only ``snapshot-*.pt`` is searched
        snaps = sorted(train_dir.glob("snapshot-*.pt"))
        if not snaps:
            return None
        return max(snaps, key=lambda p: self._fs.getmtime(p))

    def continue_training(
        self,
        key: dict,
        params: dict,
        skeleton_id: str,
        vid_group: dict,
        sel_entry: dict,
        model_instance,
        *,
        epochs=None,
    ) -> dict:
        """Resume DLC training from the parent model's own snapshot.

        Takes the checkpoint recorded on the parent ``Model`` row (passed
        through ``sel_entry['parent_snapshot_path']``) and wires it into the
        PyTorch trainer via ``snapshot_path`` so training continues from those
        weights. When no resumable snapshot is available (missing snapshot, or
        a ``shuffle`` override that invalidates weight-resume) this degrades to
        a fresh train that still carries ``parent_id``, keeping the lineage
        while starting weights from scratch.

        The TensorFlow engine is not supported for continuation: its resume
        mechanism (``init_weights`` in ``pose_cfg``) is not a ``train_network``
        kwarg, so it cannot be wired here without risk of a silent no-op. A
        clear ``NotImplementedError`` is raised instead.

        See :meth:`PoseToolStrategy.continue_training` for parameters.

        Raises
        ------
        NotImplementedError
            If the project uses the DLC TensorFlow engine.
        """
        config = self._fs.read_yaml(
            Path(params["project_path"]) / "config.yaml"
        )
        if self._is_tf_engine(config):
            raise NotImplementedError(
                "DLC TensorFlow-engine continuation (weight-resume) is not "
                "implemented: `init_weights` is not a `train_network` kwarg. "
                "Use the PyTorch engine (the "
                "DLC 3.x default) to continue training, or retrain fresh."
            )
        shuffle = int(params.get("shuffle", config.get("shuffle", 1)))
        snapshot = self._resolve_parent_snapshot(
            config,
            shuffle=shuffle,
            parent_snapshot=sel_entry.get("parent_snapshot_path"),
        )

        if snapshot is None:
            model_instance._warn_msg(
                "No resumable parent snapshot found (or shuffle changed); "
                "training fresh but keeping the parent lineage."
            )
            return self.train_model(
                key, params, skeleton_id, vid_group, sel_entry, model_instance
            )

        # epochs: explicit kwarg wins; else the length knob already baked into
        # params by apply_epochs (Model.train's epochs= arrives here as
        # params['epochs'], since make() does not thread the kwarg through).
        # Mirrors SLEAPStrategy.continue_training's params.get("max_epochs").
        eff_epochs = epochs if epochs is not None else params.get("epochs")
        resume = self._build_resume_kwargs(
            snapshot_path=snapshot, epochs=eff_epochs
        )
        model_instance._info_msg(
            f"Resuming DLC training from parent snapshot: {snapshot}"
        )
        aug_params = dict(params, **resume)
        return self.train_model(
            key, aug_params, skeleton_id, vid_group, sel_entry, model_instance
        )

    def train_model(
        self,
        key: dict,
        params: dict,
        skeleton_id: str,
        vid_group: dict,
        sel_entry: dict,
        model_instance,
    ) -> dict:
        """Train DLC model with tool-specific logic.

        Parameters
        ----------
        key : dict
            ModelSelection key
        params : dict
            Training parameters from ModelParams
        skeleton_id : str
            Skeleton ID for this model
        vid_group : dict
            VidFileGroup entry
        sel_entry : dict
            Full ModelSelection entry
        model_instance
            Model table instance for logging/utilities

        Returns
        -------
        dict
            Model table entry with model_id, model_path, analysis_file_name
        """
        from pathlib import Path

        import yaml

        # Import DLC functions (defer to avoid startup dependency)
        try:
            from deeplabcut import create_training_dataset, train_network
        except ImportError:
            raise ImportError(
                "DeepLabCut is required for training. "
                "Install with: pip install deeplabcut>=3.0"
            )

        from spyglass.position.utils import suppress_print_from_package

        # Validate project configuration
        if "project_path" not in params:
            raise ValueError(
                "DLC training requires 'project_path' in ModelParams. "
                "Please specify the DLC project directory."
            )

        project_path = Path(params["project_path"])
        if not self._fs.exists(project_path):
            raise FileNotFoundError(f"DLC project not found: {project_path}")

        config_path = project_path / "config.yaml"
        if not self._fs.exists(config_path):
            raise FileNotFoundError(
                f"DLC config.yaml not found in: {project_path}"
            )

        model_instance._info_msg(f"Using DLC project: {project_path}")

        # Load config
        from spyglass.position.utils.yaml_io import load_yaml

        config = self._fs.read_yaml(config_path)

        # Check for continued training
        parent_id = sel_entry.get("parent_id")
        if parent_id:
            model_instance._info_msg(
                f"Continuing training from parent model: {parent_id}"
            )

        # Execute training pipeline
        self._prepare_training_dataset(
            config_path, params, config, model_instance, parent_id=parent_id
        )
        self._execute_training(
            config_path, params, model_instance, config=config
        )

        # Localize and register trained model. Pass the selection *key* so the
        # generated model_id is unique per selection: default_pk_name("mdl")
        # with no params is deterministic per day, which collides when two
        # models are trained the same day (e.g. a parent and its continuation).
        model_path, model_id, snapshot_path = self._localize_trained_model(
            config, model_instance, key=key, params=params
        )
        latest_model = self.get_latest_model_info(config)

        # Serialised here, written in make_insert: this runs during
        # make_compute, which the tri-part contract keeps free of the
        # database, and creating an analysis file registers a row.
        metadata_payload = model_instance._model_metadata_payload(
            ModelMetadata(
                model_id=model_id,
                model_path=model_path,
                project_path=project_path,
                config_path=config_path,
                params=params,
                config=config,
                latest_model=latest_model,
                skeleton_id=skeleton_id,
                tool=self.tool_name,
                parent_id=parent_id,
                session_files=vid_group.get("nwb_file_names", []),
            )
        )

        # Return Model entry
        return dict(
            key,
            model_id=model_id,
            _metadata_payload=metadata_payload,
            model_path=to_stored_path(model_path),
            snapshot_path=(
                to_stored_path(snapshot_path) if snapshot_path else None
            ),
        )

    SIDECAR_NAME = "dj_dlc_spyglass.yaml"

    def write_sidecar(self, project_dir, **keys) -> Path:
        """Write Spyglass keys beside a DLC project's ``config.yaml``.

        Separate file because DLC validates ``config.yaml`` and rejects any
        key it does not define. The ``dj_`` prefix follows V1's convention,
        and the name differs from ``dj_dlc_config.yaml`` because
        ``dlc_io.read_yaml`` prefers that one and hands it to DLC's parser.

        Parameters
        ----------
        project_dir : str or Path
            The project directory holding ``config.yaml``.
        **keys : Any
            Written as a flat mapping.

        Returns
        -------
        Path
            The file written.
        """
        path = Path(project_dir) / self.SIDECAR_NAME
        path.write_text(yaml.safe_dump(dict(keys)))
        return path

    def read_sidecar(self, project_dir) -> dict:
        """Spyglass keys beside a project's ``config.yaml``, or ``{}``.

        A project Spyglass did not create has no sidecar, so an absent or
        unreadable file is empty rather than an error.

        Parameters
        ----------
        project_dir : str or Path
            The project directory, or the path to its ``config.yaml``.

        Returns
        -------
        dict
            The stored mapping, empty when there is nothing to read.
        """
        root = Path(project_dir)
        root = root if root.is_dir() else root.parent
        path = root / self.SIDECAR_NAME
        if not path.is_file():
            return {}
        try:
            return yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError:
            logger.warning(f"Ignoring unreadable {path}")
            return {}

    def ensure_project(
        self,
        *,
        project_name: str,
        project_directory: str,
        videos: list,
        bodyparts: list,
        numframes2pick: int,
        sanitize,
        experimenter: str,
        create_kwargs: dict = None,
        model_instance=None,
        vid_group_id: str = None,
    ) -> Path:
        """Create or update a DLC training project; return its config path.

        Proactive **create-or-update**: finds an existing project by name,
        creates one if absent, copies in any converted video DLC does not yet
        reference, and rewrites ``video_sets`` / ``bodyparts`` /
        ``numframes2pick`` to the requested values. ``create_new_project``
        returns the existing config unchanged for a folder that already
        exists, so the rewrite here is what repoints a project built from
        raw h264 at the converted files.

        Parameters
        ----------
        project_name : str
            DLC project name (folder prefix).
        project_directory : str
            Directory under which the ``{project_name}-*-*`` folder lives.
        videos : list
            The (converted) video paths the project should reference.
        bodyparts : list
            Body-part names to write into the config.
        numframes2pick : int
            Frames-per-video budget for extraction.
        sanitize : callable
            Filesystem-safety sanitizer applied to *experimenter* (matches
            the folder naming used at creation time).
        experimenter : str
            Name recorded as the project's experimenter, and the middle
            component of the ``{project_name}-{experimenter}-{date}`` folder
            DLC creates. Must be a real identifier (e.g. the calling user).
            Deriving it from *project_name* duplicates the name into the
            folder (see issue #1676).
        create_kwargs : dict, optional
            Extra keyword args forwarded to ``create_new_project``.
        model_instance : optional
            Model table instance, used only for ``_info_msg`` logging.

        Returns
        -------
        pathlib.Path
            Path to the reconciled ``config.yaml``.
        """
        from deeplabcut import add_new_videos, create_new_project

        from spyglass.position.utils.dlc_config import DlcConfig

        create_kwargs = create_kwargs or {}
        want = {Path(v).name for v in videos}

        def _log(msg):
            """Report ``msg`` through the table, when one was passed."""
            if model_instance is not None:
                model_instance._info_msg(msg)

        # Reuse an existing project whose video_sets are a subset of the
        # requested (converted) videos. DLC may drop invalid files, so a
        # subset rather than equality avoids false negatives.
        config_path = None
        for candidate in sorted(
            Path(project_directory).glob(f"{project_name}-*-*/config.yaml")
        ):
            try:
                existing = DlcConfig.read(candidate.parent).video_names()
            except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
                # Unreadable / malformed candidate config → skip it (visibly),
                # then try the next one. Unexpected errors still propagate.
                _log(f"Skipping unreadable DLC project candidate: {candidate}")
                continue
            if existing and existing.issubset(want):
                config_path = candidate.resolve()
                _log(f"Reusing existing DLC project: {config_path}")
                break

        if config_path is None:
            config_path = Path(
                create_new_project(
                    project=project_name,
                    experimenter=sanitize(experimenter),
                    videos=list(videos),
                    working_directory=project_directory,
                    copy_videos=True,
                    multianimal=False,
                    **create_kwargs,
                )
            ).resolve()
            _log(f"DLC project created: {config_path}")

        project_dir = config_path.parent
        videos_dir = project_dir / "videos"
        cfg = DlcConfig.read(project_dir)

        # Copy in converted videos DLC does not already reference on disk.
        have = cfg.video_names()
        to_add = [
            v
            for v in videos
            if Path(v).name not in have
            or not (videos_dir / Path(v).name).exists()
        ]
        if to_add:
            add_new_videos(
                config=str(config_path), videos=to_add, copy_videos=True
            )
            cfg = DlcConfig.read(project_dir)

        # Re-point video_sets at exactly the converted videos and set params.
        # Pruning the skeleton drops DLC's placeholder edges, which name parts
        # this project does not declare, while leaving edges a user added.
        cfg.keep_videos(want).set_bodyparts(bodyparts).prune_skeleton().set(
            "numframes2pick", numframes2pick
        )
        config_path = Path(cfg.write())
        if vid_group_id:
            self.write_sidecar(
                config_path.parent, vid_group_id=str(vid_group_id)
            )
        return config_path

    def evaluate_model(
        self,
        model_entry: dict,
        params_entry: dict,
        model_instance,
        plotting: bool = True,
        show_errors: bool = True,
        **kwargs,
    ) -> dict:
        """Evaluate a DLC model.

        Parameters
        ----------
        model_entry : dict
            Model table entry. Its ``snapshot_path`` is the snapshot
            evaluated, so the stored score describes the stored snapshot.
        params_entry : dict
            ModelParams entry
        model_instance
            `Model` table instance, used for logging
        plotting : bool
            Create labeled images
        show_errors : bool
            Display errors
        **kwargs
            Additional DLC evaluation parameters

        Returns
        -------
        dict
            Evaluation results

        Raises
        ------
        ImportError
            If DeepLabCut is unavailable. Checked here rather than in
            :meth:`evaluate` so a SLEAP model still evaluates through
            ``SLEAPStrategy``.
        ValueError
            If ``project_path`` is absent from the parameters.
        FileNotFoundError
            If the project's ``config.yaml`` is missing.
        """
        if evaluate_network is None:
            raise ImportError(
                "DeepLabCut evaluate_network is required for evaluation. "
                "Install with: pip install deeplabcut>=3.0"
            )

        params = params_entry["params"]

        # Get project path
        if "project_path" not in params:
            raise ValueError(
                "DLC evaluation requires 'project_path' in ModelParams"
            )

        project_path = Path(params["project_path"])
        config_path = project_path / "config.yaml"

        if not config_path.exists():
            raise FileNotFoundError(f"DLC config not found: {config_path}")

        # Get evaluation parameters
        shuffle = kwargs.get("Shuffles", [params.get("shuffle", 1)])
        if not isinstance(shuffle, list):
            shuffle = [shuffle]

        trainingsetindex = kwargs.get(
            "trainingsetindex", params.get("trainingsetindex", 0)
        )

        model_instance._info_msg(
            f"Running DLC evaluation on shuffles: {shuffle}"
        )

        # Evaluate the snapshot the row stores. Left to DLC, the selection
        # comes from `config.yaml` and can name a different file.
        stored = (model_entry or {}).get("snapshot_path")
        pinned = self.resolve_stored_path(stored).stem if stored else None
        eval_kwargs = {"snapshots_to_evaluate": [pinned]} if pinned else {}

        # Run DLC evaluation
        try:
            with suppress_print_from_package():
                evaluate_network(
                    str(config_path),
                    shuffles=shuffle,
                    trainingsetindex=trainingsetindex,
                    plotting=plotting,
                    show_errors=show_errors,
                    **eval_kwargs,
                )
        except Exception as e:
            model_instance._err_msg(f"DLC evaluation failed: {e}")
            raise

        model_instance._info_msg("Evaluation completed successfully")

        # Parse evaluation results
        results = self._parse_dlc_evaluation_results(
            project_path, shuffle[0], trainingsetindex
        )

        want = self._snapshot_iteration(pinned)
        got = results.get("training_iterations")
        if want is not None and got is not None and want != int(got):
            model_instance._warn_msg(
                f"Evaluation reports {int(got)} training iterations while "
                f"snapshot {pinned} names {want}. The score may describe "
                "another snapshot."
            )

        if show_errors and results:
            model_instance._info_msg(
                f"Train error: {results['train_error']:.2f} px, "
                f"Test error: {results['test_error']:.2f} px"
            )

        return results

    def _parse_dlc_evaluation_results(
        self, project_path: Path, shuffle: int, trainingsetindex: int
    ) -> dict:
        """Parse DLC evaluation results from CSV file.

        Parameters
        ----------
        project_path : Path
            DLC project path
        shuffle : int
            Shuffle number
        trainingsetindex : int
            Training set index

        Returns
        -------
        dict
            Parsed evaluation results
        """
        try:
            raw = read_dlc_model_eval(
                project_path,
                load_yaml(project_path / "config.yaml"),
                shuffle,
                trainingsetindex,
            )
        except (RuntimeError, KeyError, IndexError) as e:
            logger.warning(f"No evaluation results for shuffle {shuffle}: {e}")
            return {}

        def _num(field, cast=float):
            """Cast a normalized field, tolerating one the CSV omits."""
            value = raw.get(field)
            return None if value in (None, "") else cast(value)

        return {
            "train_error": _num(" Train error(px)"),
            "test_error": _num(" Test error(px)"),
            "train_error_p": _num("Train error with p-cutoff"),
            "test_error_p": _num("Test error with p-cutoff"),
            "p_cutoff": _num("p-cutoff used"),
            "training_iterations": _num("Training iterations:", int),
            "shuffle": int(shuffle),
            "train_fraction": _num("%Training dataset", int),
            "results_path": raw.get("results_path"),
        }

    @staticmethod
    def _non_pose_suffixes() -> tuple:
        """Stem endings DLC gives files that hold no pose table.

        Returns
        -------
        tuple
            ``_skeleton`` (bone lengths and angles) and DLC's multi-animal
            tracker suffixes.

        Notes
        -----
        ``_filtered`` is absent: it holds the same table as the raw output.
        ``find_analyzed_data`` applies its own ``filtered=False`` rule, so a
        filtered file is a candidate only where no raw one resolves.
        """
        trackers = ("_bx", "_ctd", "_sk", "_el", "_tr")
        try:
            from deeplabcut.utils.auxiliaryfunctions import TRACK_METHODS

            trackers = tuple(TRACK_METHODS.values())
        except ImportError:
            pass
        return ("_skeleton",) + trackers

    def _pose_files(self, folder: Path, pattern: str) -> list:
        """Files matching *pattern* in *folder*, minus DLC's other products.

        Parameters
        ----------
        folder : Path
            Directory to search.
        pattern : str
            Glob, relative to *folder*.

        Returns
        -------
        list
            Sorted paths holding raw pose output.
        """
        skip = self._non_pose_suffixes()
        return sorted(
            f
            for f in (Path(g) for g in self._fs.glob(str(folder / pattern)))
            if not f.stem.endswith(skip)
        )

    def resolve_analyzed_file(
        self,
        folder: Union[str, Path],
        video_stem: str,
        scorer: Union[str, None] = None,
    ) -> list:
        """Find the analysis files one video carries in *folder*.

        Parameters
        ----------
        folder : str or Path
            Directory DLC wrote to.
        video_stem : str
            Video file name without its suffix.
        scorer : str or None, optional
            Scorer naming the wanted output, from ``analyze_videos``' return
            value or from :meth:`scorer_for_model`.

        Returns
        -------
        list
            Matching paths, narrowed to *scorer* where one resolves.

        Notes
        -----
        ``deeplabcut.utils.auxiliaryfunctions.find_analyzed_data`` holds DLC's
        own naming rules: the pre-2.1 ``DeepCut`` prefix, and the
        ``_filtered``, ``_skeleton`` and tracker-suffixed files that share a
        scorer with the raw pose output. The glob below keeps a filtered file,
        which carries the same table.

        With DeepLabCut absent that import fails. A *scorer* is then matched
        against the file name, which DLC writes as
        ``{video_stem}{scorer}.h5``. The pre-2.1 prefix is the one rule the
        glob cannot reproduce, since it looks for ``DLC_``.
        """
        folder = Path(folder)

        if scorer:
            try:
                from deeplabcut.utils.auxiliaryfunctions import (
                    find_analyzed_data,
                )

                with suppress_print_from_package():
                    found, _, _ = find_analyzed_data(
                        str(folder), video_stem, scorer
                    )
                return [Path(found)]
            except (ImportError, FileNotFoundError):
                pass

        pattern = self.get_output_file_patterns()["primary"].format(
            video_stem=video_stem
        )
        candidates = self._pose_files(folder, pattern)

        if scorer:
            # DLC writes ``{video_stem}{scorer}.h5``, so the scorer is in
            # the file name and narrowing it needs no DLC install.
            named = [p for p in candidates if scorer in p.name]
            if named:
                return named
            if candidates:
                logger.warning(
                    f"No DLC output named for scorer {scorer!r} in {folder}; "
                    f"using the newest of {[p.name for p in candidates]}, "
                    "which may belong to another model."
                )

        return candidates

    @staticmethod
    def _pose_snapshots(train_dir: Path, index: Union[int, str] = "all"):
        """DLC's own pose snapshots in *train_dir*.

        Parameters
        ----------
        train_dir : Path
            A shuffle's ``train`` directory.
        index : int or str, optional
            ``snapshotindex`` as DLC reads it: a position, ``"best"`` or
            ``"all"`` (default).

        Returns
        -------
        list
            ``Snapshot`` objects, ordered by training epochs with a ``best``
            snapshot last.

        Notes
        -----
        ``get_model_snapshots`` separates a detector's series from the pose
        series by filename prefix, which ``Task.BOTTOM_UP`` and
        ``Task.TOP_DOWN`` share.
        """
        from deeplabcut.pose_estimation_pytorch.apis.utils import (
            get_model_snapshots,
        )
        from deeplabcut.pose_estimation_pytorch.task import Task

        return get_model_snapshots(index, Path(train_dir), Task.BOTTOM_UP)

    @staticmethod
    def _snapshot_iteration(
        snapshot: Union[str, Path, None],
    ) -> Union[int, None]:
        """The iteration or epoch count a snapshot's name carries.

        Parameters
        ----------
        snapshot : str or Path or None
            A snapshot file, or its stem.

        Returns
        -------
        int or None
            The first run of digits in the stem, or ``None`` where the name
            holds none and for a *snapshot* of ``None``.
        """
        import re

        if snapshot is None:
            return None
        match = re.search(r"(\d+)", Path(snapshot).stem)
        return int(match.group(1)) if match else None

    def _newest_snapshot_on_disk(
        self, train_dir: Union[str, Path]
    ) -> Union[Path, None]:
        """The most recently written snapshot file in *train_dir*.

        Parameters
        ----------
        train_dir : str or Path
            A shuffle's ``train`` directory.

        Returns
        -------
        Path or None
            The newest snapshot by modification time, or ``None`` where the
            directory holds none.

        Notes
        -----
        For a project ``select_snapshot`` cannot read. PyTorch writes
        ``snapshot-*.pt``; TensorFlow writes a ``*index*`` triple.
        """
        train_dir = Path(train_dir)
        snapshots = list(train_dir.glob("snapshot-*.pt")) or list(
            train_dir.glob("*index*")
        )
        if not snapshots:
            return None

        return max(snapshots, key=self._fs.getmtime)

    def select_snapshot(
        self, train_dir: Union[str, Path], index: Union[int, str] = -1
    ) -> tuple:
        """The pose snapshot DLC selects in *train_dir*, and its position.

        Parameters
        ----------
        train_dir : str or Path
            A shuffle's ``train`` directory.
        index : int or str, optional
            ``snapshotindex`` as DLC reads it. Defaults to -1, DLC's own
            default.

        Returns
        -------
        tuple of (Path or None, int)
            The snapshot file and its position among the pose snapshots;
            ``(None, 0)`` where none resolves.

        Notes
        -----
        ``snapshotindex: -1`` means the ``best`` snapshot where training saved
        one, which need not be the one with the most epochs or the newest
        mtime. ``"all"`` is read as -1, since a ``Model`` row names one
        snapshot.
        """
        if isinstance(index, str) and index.lower() == "all":
            index = -1

        try:
            every = [s.path for s in self._pose_snapshots(train_dir)]
            chosen = self._pose_snapshots(train_dir, index)[0].path
            return chosen, every.index(chosen)
        except Exception as e:  # engine, prefix or index mismatch
            logger.debug(f"No DLC snapshot selection in {train_dir}: {e}")
            return None, 0

    def snapshot_position(
        self, snapshot_path: Union[str, Path]
    ) -> Union[int, None]:
        """Where *snapshot_path* sits in DLC's ordering of its siblings.

        Parameters
        ----------
        snapshot_path : str or Path
            A snapshot file inside a shuffle's ``train`` directory.

        Returns
        -------
        int or None
            The position ``snapshot_index`` takes to name this file, or None
            where DLC does not list it.
        """
        snapshot_path = Path(snapshot_path)
        try:
            every = [s.path for s in self._pose_snapshots(snapshot_path.parent)]
            return every.index(snapshot_path)
        except Exception as e:  # absent, or outside the pose series
            logger.debug(f"No DLC position for {snapshot_path}: {e}")
            return None

    def scorer_for_model(self, model_info: dict) -> Union[str, None]:
        """The scorer DLC names this model's output with.

        Parameters
        ----------
        model_info : dict
            ``Model`` row folded with its ``ModelParams`` fields by
            ``PoseEstim._model_info_with_params``.

        Returns
        -------
        str or None
            The scorer, or None where the project names none: a zoo
            checkpoint, an unreadable config, or a snapshot DLC cannot find.

        Notes
        -----
        The scorer carries the snapshot's iteration count, so this names the
        snapshot the project currently selects.
        """
        if not model_info or model_info.get("superanimal_name"):
            return None

        try:
            from deeplabcut.utils.auxiliaryfunctions import (
                get_scorer_name,
                read_config,
            )

            config_path = self.resolve_stored_path(model_info["model_path"])
            cfg = read_config(str(config_path))
            index = int(model_info.get("trainingsetindex", 0))
            with suppress_print_from_package():
                scorer, _ = get_scorer_name(
                    cfg,
                    shuffle=int(model_info.get("shuffle", 1)),
                    trainFraction=cfg["TrainingFraction"][index],
                    modelprefix=model_info.get("model_prefix") or "",
                )
            return scorer
        except Exception as e:  # config parsing, metadata, snapshot search
            logger.debug(f"No DLC scorer for model_info: {e}")
            return None

    def find_output_files(
        self,
        video_paths: list,
        output_dir: str = "",
        output_file_info: Any = None,
        model_info: dict = None,
    ) -> list:
        """Find DLC output files using DLC naming conventions.

        DLC saves files as: {video_stem}DLC_{network}_{shuffle}_{snapshot}.h5
        If no destfolder specified, saves to video directory.

        Returns one entry per video, ``None`` where a video has no output.
        """
        # Prefer file info handed back by inference
        if output_file_info:
            if isinstance(output_file_info, str):
                return [output_file_info]
            return output_file_info

        scorer = self.scorer_for_model(model_info)
        fallback = self.get_output_file_patterns()["fallback"]
        output_files = []
        search_dirs = []

        for video_path in video_paths:
            video_path = Path(video_path)

            # Determine search directory using tool's default logic
            search_dir = Path(
                self.get_default_output_location(str(video_path), output_dir)
            )
            search_dirs.append(search_dir)

            if not self._fs.exists(search_dir):
                output_files.append(None)
                continue

            matching = self.resolve_analyzed_file(
                search_dir, video_path.stem, scorer
            )

            if not matching:
                pattern = fallback.format(video_stem=video_path.stem)
                matching = self._pose_files(search_dir, pattern)

            if matching:
                latest = max(matching, key=lambda p: p.stat().st_mtime)
                output_files.append(str(latest))
            else:
                output_files.append(None)

        if not any(output_files) and len(video_paths) == 1:
            lone = self._lone_output(Path(video_paths[0]), search_dirs[0])
            if lone:
                return [lone]

        return output_files

    def _lone_output(
        self, video_path: Path, search_dir: Path
    ) -> Union[str, None]:
        """The single analysis file in *search_dir*, whatever its name.

        Parameters
        ----------
        video_path : Path
            The video no file was named after.
        search_dir : Path
            Directory searched for *video_path*'s output.

        Returns
        -------
        str or None
            The file, where the directory holds exactly one; None otherwise.

        Notes
        -----
        A load-mode directory can hold a hand-renamed export, which no DLC
        naming rule reaches.
        """
        if not self._fs.exists(search_dir):
            return None

        found = self._pose_files(search_dir, "*.h5")
        if len(found) != 1:
            return None

        logger.warning(
            f"No DLC output named for {video_path.stem} in {search_dir}; "
            f"using {found[0].name}, the only analysis file there."
        )
        return str(found[0])

    def get_output_file_patterns(self) -> Dict[str, str]:
        """Get DLC-specific output file naming patterns."""
        return {
            "primary": "{video_stem}DLC_*.h5",  # Standard DLC output pattern
            "fallback": "{video_stem}*.h5",  # This video's other H5 files
        }

    def load(self, model_path: Path, model_instance, **kwargs) -> dict:
        """Import DLC model using existing _import_dlc_model method."""
        return model_instance._import_dlc_model(model_path, **kwargs)

    project_suffixes: Set[str] = {"yaml", "yml"}

    def split_project_kwargs(self, kwargs: dict) -> tuple:
        """Divide kwargs between `create_new_project` and `extract_frames`.

        Split by signature, so a caller reaches both steps by name. Two
        extraction defaults are set here and differ from DeepLabCut's own:
        `algo` becomes `uniform` (DLC uses `kmeans`) and `userfeedback`
        becomes False (DLC prompts interactively). A caller's own value for
        either is kept.

        See :meth:`PoseToolStrategy.split_project_kwargs` for parameters.

        Raises
        ------
        ImportError
            If DeepLabCut is unavailable.
        """
        from spyglass.position.utils import get_param_names

        create_new_project, extract_frames = self._dlc_project_entry_points()

        create_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in get_param_names(create_new_project)
        }
        extract_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in get_param_names(extract_frames)
        }
        extract_kwargs.setdefault("algo", "uniform")
        extract_kwargs.setdefault("userfeedback", False)
        return create_kwargs, extract_kwargs

    @staticmethod
    def _dlc_project_entry_points():
        """The two DLC functions project creation drives.

        Returns
        -------
        tuple of (callable, callable)
            ``create_new_project`` and ``extract_frames``.

        Raises
        ------
        ImportError
            If DeepLabCut is unavailable.
        """
        try:
            from deeplabcut import create_new_project, extract_frames
        except ImportError as e:
            raise ImportError(
                "DeepLabCut is required for Model.create_project(). "
                "Install with: pip install deeplabcut"
            ) from e
        return create_new_project, extract_frames

    def extract_frames(
        self, config_path, videos: list, extract_kwargs: dict, model_instance
    ) -> list:
        """Extract frames for each video lacking them.

        Per video, not per project: `ensure_project` reuses a project whose
        videos are a subset of those requested, so one populated
        `labeled-data` subdirectory is no evidence for a newly added video.
        DLC names each subdirectory after the video's stem.

        See :meth:`PoseToolStrategy.extract_frames` for parameters.

        Raises
        ------
        ValueError
            If DLC cannot sample the requested number of frames.
        """
        from spyglass.position.utils import get_param_names

        _, extract_frames = self._dlc_project_entry_points()

        config_path = Path(config_path)
        labeled_data_dir = config_path.parent / "labeled-data"
        project_videos = config_path.parent / "videos"
        pending = [
            video
            for video in videos
            if not list((labeled_data_dir / Path(video).stem).glob("img*.png"))
        ]
        if not pending:
            model_instance._info_msg("Frames already extracted; skipping.")
            return []

        extract_kwargs = dict(extract_kwargs)
        # Name the videos where DLC supports it, so a reused project's
        # already-extracted videos are left alone. `video_sets` holds the
        # copies under the project, which is what DLC matches on.
        if "videos_list" in get_param_names(extract_frames):
            extract_kwargs["videos_list"] = [
                str(project_videos / Path(video).name) for video in pending
            ]
        elif len(pending) < len(videos):
            model_instance._warn_msg(
                f"Installed DeepLabCut's extract_frames takes no "
                f"`videos_list`, so all {len(videos)} videos are "
                f"extracted rather than the {len(pending)} missing."
            )

        model_instance._info_msg(
            f"Extracting frames for {len(pending)} video(s) "
            f"(algo='{extract_kwargs['algo']}')…"
        )
        try:
            extract_frames(str(config_path), **extract_kwargs)
        except ValueError as exc:
            if "larger sample than population" in str(exc):
                raise ValueError(
                    "DLC could not sample the requested number of frames "
                    "from at least one training video. Try reducing "
                    "frames_per_video (or use longer videos)."
                ) from exc
            raise
        model_instance._info_msg("Frame extraction complete.")
        return pending

    @staticmethod
    def resolve_stored_path(stored_path) -> Path:
        """Resolve a DLC path stored relative to ``pose_project_dir``.

        `to_stored_path` makes paths under that root relative, so they need
        resolving back. See :meth:`PoseToolStrategy.resolve_stored_path`.
        """
        from .path_helpers import resolve_model_path

        return resolve_model_path(str(stored_path))

    @staticmethod
    def verify_model_path(model_path) -> tuple:
        """Check that the path is a readable DLC ``config.yaml``.

        See :meth:`PoseToolStrategy.verify_model_path` for parameters.
        """
        model_path = Path(model_path)
        if model_path.suffix not in [".yaml", ".yml"]:
            return True, [
                "DLC model path should be config.yaml, got: "
                + f"{model_path.name}"
            ]
        try:
            config = load_yaml(model_path)
        except Exception as e:
            return True, [f"Could not parse DLC config: {e}"]
        if "project_path" not in config:
            return True, ["DLC config missing 'project_path' field"]
        return True, []

    @staticmethod
    def verify_params(params: dict) -> tuple:
        """Check the parameters a DLC model needs.

        An ndx-pose import carries ``nwb_file`` and none of DLC's training
        configuration, so it is accepted as-is. See
        :meth:`PoseToolStrategy.verify_params` for parameters.
        """
        if "nwb_file" in params:
            return True, []
        missing = [p for p in ["net_type"] if p not in params]
        if missing:
            return False, [f"Missing required DLC params: {missing}"]
        return True, []

    def read_v1_model(self, v1_key: dict) -> dict:
        """Locate a V1 ``DLCModel``'s project config and its identity.

        A DLC project's ``config.yaml`` is shared by every model trained from
        it, and V1's unique index is
        ``(task, date, iteration, shuffle, snapshotindex, trainingsetindex)``.
        Those fields are what separate one V1 model from another, so they are
        returned as ``extra_params`` and reach V2's parameter hash rather than
        being lost to the shared config.

        See :meth:`PoseToolStrategy.read_v1_model` for parameters.

        Raises
        ------
        ImportError
            If the V1 position schema is unavailable.
        FileNotFoundError
            If the V1 ``project_path`` holds no config file.
        """
        try:
            from spyglass.position.v1.position_dlc_model import DLCModel
        except Exception as exc:
            raise ImportError(
                "Could not import the V1 DLCModel table.  Make sure the "
                "spyglass.position.v1 schema is available and that the V1 "
                "tables have been created in your database."
            ) from exc

        row = (DLCModel & v1_key).fetch1()
        project_path = Path(row["project_path"])
        available = sorted(project_path.glob("*config.y*ml"))
        if not available:
            raise FileNotFoundError(
                f"No config.yaml found in V1 project_path: {project_path}"
            )
        # Prefer a DJ-managed config (prefixed with 'dj_dlc') when present
        dj_configs = [p for p in available if "dj_dlc" in p.name]

        extra_params = {
            field: row[field]
            for field in ("shuffle", "trainingsetindex", "snapshotindex")
            if field in row
        }
        if config_template := row.get("config_template"):
            extra_params["config_template"] = config_template
        if model_prefix := row.get("model_prefix"):
            extra_params["model_prefix"] = model_prefix

        return {
            "config_path": dj_configs[0] if dj_configs else available[0],
            "extra_params": extra_params,
            "name": row["dlc_model_name"],
        }

    def read_project(self, model_path, extra_params: dict = None) -> dict:
        """Read a DLC `config.yaml` and the skeleton it declares.

        See :meth:`PoseToolStrategy.read_project` for parameters.

        Raises
        ------
        ValueError
            If *model_path* is not a YAML file.
        """
        model_path = Path(model_path)
        if model_path.suffix not in [".yml", ".yaml"]:
            raise ValueError("DLC model path must be a .yml or .yaml file")

        config = {**load_yaml(model_path), **(extra_params or {})}
        return {
            "config": config,
            "skeleton": {
                "bodyparts": config.get("bodyparts", []),
                "skeleton": config.get("skeleton", []),
            },
        }

    def canonicalize_project(
        self, config_path, config: dict, mapping: dict, model_instance
    ) -> dict:
        """Rewrite a DLC project's `config.yaml` to canonical spelling.

        The original is copied to a timestamped
        ``config.yaml.<timestamp>.bak`` beside it before any write, so
        repeated rewrites never overwrite an earlier backup.

        A project holding ``CollectedData_*`` labels raises instead: those
        files carry body-part names as column headers and are not rewritten
        here, so continued training would read columns the config no longer
        names. Checked after the no-op test, since an already canonical
        project performs no rewrite and so cannot fall out of step.

        See :meth:`PoseToolStrategy.canonicalize_project` for parameters.

        Raises
        ------
        datajoint.DataJointError
            If the project holds label files. Nothing is written.
        """
        import shutil
        from datetime import datetime

        import datajoint as dj

        from spyglass.position.v2.utils.config_io import _rename_leaves
        from spyglass.position.utils.yaml_io import dump_yaml

        config_path = Path(config_path)
        changes = {k: v for k, v in mapping.items() if k != v}
        if not changes:
            return {}  # already canonical: no-op, no backup churn

        labels = sorted(
            (config_path.parent / "labeled-data").rglob("CollectedData_*")
        )
        if labels:
            shown = "\n".join(
                f"    {p.name} in {p.parent.name}/" for p in labels[:5]
            )
            if len(labels) > 5:
                shown += f"\n    ... and {len(labels) - 5} more"
            raise dj.DataJointError(
                f"Cannot canonicalize DLC project: {len(labels)} label "
                "file(s) hold body-part columns that the rewritten config "
                f"would no longer match:\n{shown}\n\nNothing was written. "
                "Either...\n"
                "1. Import without `normalize_names`. Variant spellings "
                f"({', '.join(sorted(changes))}) resolve to canonical names "
                "in the database regardless, so the project files need no "
                "change.\n"
                "2. To reconcile the project on disk, rename the body-part "
                "columns in the CollectedData CSVs, re-run "
                "`deeplabcut.convertcsv2h5(config_path)`, then import."
            )

        # Microseconds guarantee a unique backup name within the same second.
        ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        backup = config_path.with_name(f"{config_path.name}.{ts}.bak")
        shutil.copy2(config_path, backup)

        config["bodyparts"] = [
            mapping.get(bp, bp) for bp in config.get("bodyparts", [])
        ]
        config["skeleton"] = _rename_leaves(config.get("skeleton", []), mapping)
        dump_yaml(config_path, config)
        model_instance._info_msg(
            f"Canonicalized {len(changes)} name(s) in {config_path.name}; "
            f"original backed up to {backup.name}"
        )
        return changes

    def resolve_zoo_model(self, dataset: str, model_name, dest_dir):
        """Resolve a SuperAnimal backbone and copy its weights out of cache.

        DLC caches zoo weights inside its own package, which is per conda
        environment, so the weights are copied to *dest_dir* and the stored
        path points there.

        See :meth:`PoseToolStrategy.resolve_zoo_model` for parameters.
        """
        import shutil

        from spyglass.position.v2.utils import fetch_dlc_zoo

        backbone = fetch_dlc_zoo.resolve_backbone(dataset, model_name)
        cached = fetch_dlc_zoo.fetch(dataset, backbone)
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / cached.name
        if not dest.exists():
            shutil.copy2(cached, dest)

        return {
            "backbone": backbone,
            "config": fetch_dlc_zoo.project_config(dataset),
            "weights": dest,
            "training_mode": self.zoo_training_mode(backbone),
        }

    @staticmethod
    def project_has_weights(config: dict, config_path) -> bool:
        """Does this DLC project hold trained weights?

        Covers both engines: PyTorch writes ``snapshot-*.pt``, TensorFlow
        writes a ``*.index`` triple. Distinct from
        :meth:`project_training_mode`, which reports ``inference_only`` both
        for a TensorFlow project that *can* infer and for a project with no
        weights at all, which can do neither.

        Parameters
        ----------
        config : dict
            Parsed DLC ``config.yaml``.
        config_path : str or pathlib.Path
            Its location, used when the config carries no ``project_path``.

        Returns
        -------
        bool
            True when any snapshot is present.
        """
        project = Path(config.get("project_path") or Path(config_path).parent)
        return bool(
            next(project.rglob("snapshot-*.pt"), None)
            or next(project.rglob("*.index"), None)
        )

    @staticmethod
    def project_training_mode(config: dict, config_path) -> str:
        """Can this imported DLC project be trained further?

        Declared once at import, so ``Model`` rows can be filtered without
        touching the filesystem. It is a *claim*, not enforcement --
        ``Model.train`` still verifies the snapshot exists, because paths go
        stale.

        Parameters
        ----------
        config : dict
            Parsed DLC ``config.yaml``.
        config_path : str or pathlib.Path
            Its location, used to find the project's ``dlc-models`` tree.

        Returns
        -------
        str
            - ``resumable``: a PyTorch ``snapshot-*.pt`` is present.
            - ``inference_only``: TensorFlow engine (DLC-TF continuation is a
              documented won't-do), or no snapshot to resume from.
        """
        if str(config.get("engine", "pytorch")).lower() != "pytorch":
            return "inference_only"  # DLC-TF continuation: NotImplementedError

        project = Path(config.get("project_path") or Path(config_path).parent)
        if next(project.rglob("snapshot-*.pt"), None):
            return "resumable"
        return "inference_only"

    @staticmethod
    def zoo_training_mode(model_name: str) -> str:
        """Continuation capability for a zoo backbone.

        Zoo models are never *resumed*: DLC's fine-tune entry point is
        ``build_weight_init(super_animal=...)``, which seeds a **new** project
        from SuperAnimal weights rather than continuing the imported model.

        Returns
        -------
        str
            ``inference_only`` for TensorFlow backbones (``dlcrnet``, whose
            continuation is a won't-do here), ``weights_only`` otherwise.
        """
        from spyglass.position.v2.utils.fetch_dlc_zoo import backbone_framework

        if backbone_framework(model_name) == "tensorflow":
            return "inference_only"
        return "weights_only"

    @staticmethod
    def project_config(params: dict) -> Union[dict, None]:
        """Load the DLC project's config, for engine resolution.

        Parameters
        ----------
        params : dict
            Training parameters (may contain ``project_path``).

        Returns
        -------
        dict or None
            The project configuration, or ``None`` when unavailable.
        """
        if not params.get("project_path"):
            return None
        cfg_path = Path(params["project_path"]) / "config.yaml"
        try:
            return load_yaml(cfg_path)
        except OSError:
            # Config genuinely unavailable (missing / unreadable) → best-effort
            # None so the PyTorch default applies. A malformed-but-present
            # config (YAMLError) is a real defect and is left to propagate.
            return None

    def verify_model(
        self, model_path: Path, check_inference: bool = True
    ) -> tuple[dict, list]:
        """Verify DLC model integrity and readiness."""
        checks, warnings = super().verify_model(model_path, check_inference)

        if not checks["model_exists"]:
            return checks, warnings

        # DLC-specific checks
        if check_inference:
            try:
                # Import DLC dynamically to avoid circular dependencies
                from deeplabcut import create_training_dataset, train_network

                # Verify model directory structure for trained models
                if model_path.suffix in [".yaml", ".yml"]:
                    model_dir = model_path.parent
                    # Look for trained model directories
                    train_dirs = list(model_dir.rglob("**/train")) + list(
                        model_dir.rglob("**/dlc-models")
                    )
                    if train_dirs:
                        checks["inference_ready"] = True
                    else:
                        warnings.append(
                            "No trained model directories found - "
                            "model may not be trained yet"
                        )
                else:
                    warnings.append(
                        "DLC model path should be a .yaml/.yml file"
                    )
            except ImportError:
                warnings.append(
                    "DeepLabCut not installed - cannot verify inference readiness"
                )

        return checks, warnings

    def apply_import_defaults(self, params: dict, model_path: Path) -> dict:
        """Apply DLC-specific defaults during import."""
        result_params = params.copy()

        # Add default project_path if importing from DLC and not provided
        if "project_path" not in result_params:
            result_params["project_path"] = str(model_path.parent)

        return result_params

    def get_latest_model_info(self, config: dict) -> dict:
        """Get latest trained DLC model information from project directory.

        Discovers trained models in the DLC project's dlc-models directory
        structure. Returns information about the most recently modified model,
        or empty dict if no trained models are found.

        Parameters
        ----------
        config : dict
            DLC configuration dictionary containing 'project_path' key

        Returns
        -------
        dict
            Dictionary with keys:
            - path : str - Path to the model's train directory
            - iteration : int - Model iteration number
            - trainFraction : float - Training fraction (0.0-1.0)
            - shuffle : int - Shuffle number
            - date_trained : datetime - Date model was last modified

            Returns empty dict {} if no trained models exist.

        Raises
        ------
        FileNotFoundError
            If the project_path does not exist
        """
        import re
        from datetime import datetime
        from pathlib import Path

        from spyglass.position.utils.yaml_io import load_yaml

        # Validate project exists
        project_path = Path(config["project_path"])
        if not self._fs.exists(project_path):
            raise FileNotFoundError(f"DLC project not found: {project_path}")

        # DLC 3.x PyTorch saves to dlc-models-pytorch/; TF saves to dlc-models/.
        # Search both; prefer PyTorch if found.
        iteration_dirs = []
        for models_subdir in ("dlc-models-pytorch", "dlc-models"):
            dlc_models_dir = project_path / models_subdir
            if self._fs.exists(dlc_models_dir):
                iteration_dirs = sorted(dlc_models_dir.glob("iteration-*"))
                if iteration_dirs:
                    break
        if not iteration_dirs:
            return {}

        # Collect all model directories with their metadata
        models_found = []

        for iter_dir in iteration_dirs:
            # Extract iteration number from directory name
            iter_match = re.search(r"iteration-(\d+)", iter_dir.name)
            if not iter_match:
                continue
            iteration = int(iter_match.group(1))

            # Find model folders (e.g., TESTv2-Nov12-trainset80shuffle1)
            # Pattern: TASK-trainsetXshuffleY
            model_dirs = list(iter_dir.glob("*trainset*shuffle*"))

            for model_dir in model_dirs:
                # Extract trainFraction and shuffle from directory name
                # e.g., "TESTv2-Nov12-trainset80shuffle1" -> trainset=80%, shuffle=1
                shuffle_match = re.search(r"shuffle(\d+)", model_dir.name)
                trainset_match = re.search(r"trainset(\d+)", model_dir.name)

                if not (shuffle_match and trainset_match):
                    continue

                shuffle = int(shuffle_match.group(1))
                trainset_pct = int(trainset_match.group(1))
                train_fraction = trainset_pct / 100.0

                # Check for train directory containing a trainer config.
                # DLC 3.x PyTorch writes ``pytorch_config.yaml`` here; the
                # TensorFlow engine writes ``pose_cfg.yaml``. Accept either so
                # a real PyTorch-trained model is discoverable (otherwise
                # weight-resume degrades to a fresh train).
                train_dir = model_dir / "train"
                if not train_dir.exists():
                    continue

                marker = next(
                    (
                        train_dir / name
                        for name in ("pytorch_config.yaml", "pose_cfg.yaml")
                        if (train_dir / name).exists()
                    ),
                    None,
                )
                if marker is None:
                    continue

                # Modification time of the trainer config as the training date
                mtime = marker.stat().st_mtime
                date_trained = datetime.fromtimestamp(mtime)

                models_found.append(
                    {
                        "path": str(train_dir),
                        "iteration": iteration,
                        "trainFraction": train_fraction,
                        "shuffle": shuffle,
                        "date_trained": date_trained,
                        "mtime": mtime,  # For sorting
                    }
                )

        if not models_found:
            return {}

        # Return the most recently modified model
        latest = max(models_found, key=lambda x: x["mtime"])

        # Remove the temporary sorting key
        result = {
            "path": latest["path"],
            "iteration": latest["iteration"],
            "trainFraction": latest["trainFraction"],
            "shuffle": latest["shuffle"],
            "date_trained": latest["date_trained"],
        }

        return result

    @classmethod
    def _occupied_shuffles(cls, config_path, config, params, upto=20):
        """Shuffle indices whose train folder already holds snapshots.

        Parameters
        ----------
        config_path : Path
            Path to the project ``config.yaml``.
        config : dict
            Parsed project configuration.
        params : dict
            Training parameters, read for ``trainingsetindex`` and
            ``model_prefix``.
        upto : int, optional
            Highest shuffle index to probe, by default 20.

        Returns
        -------
        set[int]
            Indices holding at least one ``snapshot*`` file.
        """
        occupied = set()
        for index in range(1, upto + 1):
            folder = cls.model_train_folder(config_path, config, index, params)
            if folder and any(folder.glob("snapshot*")):
                occupied.add(index)
        return occupied

    @staticmethod
    def model_train_folder(config_path, config, shuffle, params):
        """The ``train`` directory of one shuffle, or None.

        Uses DeepLabCut's own ``get_model_folder`` and ``Engine`` enum, as
        :meth:`_shuffle_net_type` does, so one identity resolves to one
        folder. ``shuffle``, ``trainingsetindex`` and ``model_prefix``
        together name a model within a project.

        Parameters
        ----------
        config_path : Path
            Path to the project ``config.yaml``.
        config : dict
            The parsed project configuration.
        shuffle : int
            Shuffle index.
        params : dict
            Training parameters, read for ``trainingsetindex`` and
            ``model_prefix``.

        Returns
        -------
        Path or None
            The first engine's ``train`` directory that exists. None when no
            directory exists, the training-set index is out of range, or
            DeepLabCut is not importable.
        """
        try:
            from deeplabcut.core.engine import Engine
            from deeplabcut.utils.auxiliaryfunctions import get_model_folder
        except Exception:  # no DeepLabCut, so no folder to resolve
            return None

        project = Path(config.get("project_path") or Path(config_path).parent)
        fractions = config.get("TrainingFraction") or []
        index = int(params.get("trainingsetindex", 0) or 0)
        if index >= len(fractions):
            return None
        fraction = fractions[index]
        prefix = params.get("model_prefix") or ""

        for engine in Engine:
            folder = (
                project
                / get_model_folder(
                    fraction, shuffle, config, prefix, engine=engine
                )
                / "train"
            )
            if folder.is_dir():
                return folder
        return None

    @staticmethod
    def _shuffle_net_type(config_path, config, shuffle, params):
        """Network recorded for an existing shuffle, or None.

        Every path comes from DeepLabCut's own helpers, so a change to its
        project layout is picked up rather than reimplemented here:
        ``get_training_set_folder`` and ``get_data_and_metadata_filenames``
        for the dataset, ``get_model_folder`` and the ``Engine`` enum for the
        per-engine model directory and config name.

        Parameters
        ----------
        config_path : Path
            Path to the project ``config.yaml``.
        config : dict
            The parsed project configuration.
        shuffle : int
            Shuffle index to look for.
        params : dict
            Training parameters, read for ``trainingsetindex`` and
            ``model_prefix``.

        Returns
        -------
        str or None
            The network name when a dataset exists and names one, ``""``
            when a dataset exists but the network cannot be read, and None
            when no dataset exists for this shuffle.
        """
        from deeplabcut.core.engine import Engine
        from deeplabcut.utils.auxiliaryfunctions import (
            get_data_and_metadata_filenames,
            get_model_folder,
            get_training_set_folder,
        )

        project = Path(config.get("project_path") or config_path.parent)
        fractions = config.get("TrainingFraction") or []
        index = int(params.get("trainingsetindex", 0) or 0)
        if index >= len(fractions):
            return None
        fraction = fractions[index]

        _, metadata = get_data_and_metadata_filenames(
            get_training_set_folder(config), fraction, shuffle, config
        )
        if not (project / metadata).exists():
            return None

        prefix = params.get("model_prefix") or ""
        for engine in Engine:
            cfg_file = (
                project
                / get_model_folder(
                    fraction, shuffle, config, prefix, engine=engine
                )
                / "train"
                / engine.pose_cfg_name
            )
            if not cfg_file.exists():
                continue
            shuffle_cfg = load_yaml(cfg_file) or {}
            net = shuffle_cfg.get("net_type")
            if net:
                return net
            backbone = (shuffle_cfg.get("model") or {}).get("backbone") or {}
            if backbone.get("type"):
                return backbone["type"]
        return ""

    def _prepare_training_dataset(
        self,
        config_path: Path,
        params: dict,
        config: dict,
        model_instance,
        parent_id: str = None,
    ) -> None:
        """Prepare the DLC training dataset for the requested shuffle.

        The shuffle is named explicitly. DLC 3 reads ``Shuffles=None`` as
        "allocate the next free index", so leaving it unset creates a dataset
        that nothing trains while ``train_network`` runs against the Spyglass
        value.

        An existing dataset is left alone. With ``userfeedback=False`` DLC
        accepts an index that already exists and makes a fresh train/test
        split for it, which would move a continuation onto frames that were
        held out.

        A shuffle holding snapshots is refused unless *parent_id* names the
        model being continued.

        Parameters
        ----------
        config_path : Path
            Path to the DLC project ``config.yaml``.
        params : dict
            Training parameters from ModelParams.
        config : dict
            The parsed project configuration.
        model_instance
            Model table instance, for logging.

        Raises
        ------
        ValueError
            If the shuffle already holds trained weights and no parent was
            given, or if its dataset exists under a different ``net_type``
            than the one requested.
        """
        from spyglass.position.utils import get_param_names, test_mode_suppress

        # Check DLC version for Engine enum support
        try:
            from deeplabcut.core.engine import Engine as _Engine

            _dlc3 = True
        except ImportError:
            _dlc3 = False

        def _to_engine(val):
            """Convert string engine name to Engine enum for DLC 3.x."""
            if _dlc3 and isinstance(val, str):
                return _Engine(val)
            return val

        # Import create_training_dataset with deferred import
        from deeplabcut import create_training_dataset

        # Filter parameters to only those accepted by create_training_dataset
        training_dataset_kwargs = {
            k: v
            for k, v in params.items()
            if k in get_param_names(create_training_dataset)
        }

        # Convert engine parameter for DLC 3.x
        if "engine" in training_dataset_kwargs:
            training_dataset_kwargs["engine"] = _to_engine(
                training_dataset_kwargs["engine"]
            )

        # Always suppress interactive prompts; DLC's default userfeedback=True
        # blocks on input() when the model folder already exists.
        training_dataset_kwargs.setdefault("userfeedback", False)

        # The filter above keeps only names create_training_dataset accepts,
        # which excludes the Spyglass spellings of these two.
        shuffle = int(params.get("shuffle", 1))
        training_dataset_kwargs["Shuffles"] = [shuffle]
        if params.get("model_prefix") is not None:
            training_dataset_kwargs["modelprefix"] = params["model_prefix"]

        folder = self.model_train_folder(config_path, config, shuffle, params)
        if folder and any(folder.glob("snapshot*")) and not parent_id:
            occupied = self._occupied_shuffles(config_path, config, params)
            free = next(
                (i for i in range(1, 21) if i not in occupied),
                max(occupied) + 1,
            )
            raise ValueError(
                f"Shuffle {shuffle} already holds trained weights in "
                f"{folder}. Use shuffle={free}, pass a parent to continue "
                "training this one, or remove that folder to train it from "
                "scratch."
            )

        existing = self._shuffle_net_type(config_path, config, shuffle, params)
        if existing is not None:
            requested = params.get("net_type") or config.get("default_net_type")
            # "" means a dataset exists whose network could not be read.
            if requested and existing and existing != requested:
                raise ValueError(
                    f"Shuffle {shuffle} was built with net_type "
                    f"{existing!r}, and these parameters ask for "
                    f"{requested!r}. DLC cannot change the network of an "
                    "existing shuffle. Select a different shuffle."
                )
            model_instance._info_msg(
                f"DLC training dataset for shuffle {shuffle} exists; "
                "keeping its train/test split."
            )
            return

        model_instance._info_msg(
            f"Creating DLC training dataset for shuffle {shuffle}..."
        )

        with test_mode_suppress():
            create_training_dataset(str(config_path), **training_dataset_kwargs)

    def _execute_training(
        self, config_path: Path, params: dict, model_instance, config=None
    ) -> None:
        """Execute DLC model training using train_network.

        Parameters
        ----------
        config_path : Path
            Path to the DLC project ``config.yaml``.
        params : dict
            Training parameters from ModelParams.
        model_instance
            Model table instance for logging.
        config : dict, optional
            The already-loaded DLC project configuration. Used only to resolve
            the engine (PyTorch vs TensorFlow) for GPU-selection routing. When
            ``None`` (e.g. direct unit-test callers) the engine defaults to
            PyTorch, so ``gputouse`` routing stays active.
        """
        from spyglass.position.utils import (
            get_param_names,
            suppress_print_from_package,
            test_mode_suppress,
        )

        # Check DLC version for Engine enum support
        try:
            from deeplabcut.core.engine import Engine as _Engine

            _dlc3 = True
        except ImportError:
            _dlc3 = False

        def _to_engine(val):
            """Convert string engine name to Engine enum for DLC 3.x."""
            if _dlc3 and isinstance(val, str):
                return _Engine(val)
            return val

        # Import train_network with deferred import
        from deeplabcut import train_network

        # Filter parameters to only those accepted by train_network
        train_network_kwargs = {
            k: v
            for k, v in params.items()
            if k in get_param_names(train_network)
        }

        # Convert engine parameter for DLC 3.x
        if "engine" in train_network_kwargs:
            train_network_kwargs["engine"] = _to_engine(
                train_network_kwargs["engine"]
            )

        # Convert string parameters to integers
        for k in ["shuffle", "trainingsetindex", "maxiters"]:
            if value := train_network_kwargs.get(k):
                train_network_kwargs[k] = int(value)

        # Test mode adjustments
        test_mode = params.get("test_mode", False)
        if test_mode:
            train_network_kwargs["maxiters"] = 2
            if _dlc3:  # DLC 3.x PyTorch uses epochs instead of maxiters
                train_network_kwargs.setdefault("epochs", 1)
                train_network_kwargs.setdefault("save_epochs", 1)

        # GPU selection: route a legacy `gputouse` to the v2 `device` selector,
        # but ONLY for the PyTorch engine. `train_network` accepts `gputouse`
        # in its signature; the PyTorch engine ignores it (it selects the GPU
        # via `device`), so routing corrects a silent no-op there. The
        # TensorFlow honors `gputouse` and ignores `device`, so TF-engine
        # kwargs are left untouched.
        from spyglass.position.utils.dlc_io import route_gputouse_to_device

        if not self._is_tf_engine(config):
            route_gputouse_to_device(
                params,
                train_network_kwargs,
                model_instance._warn_msg,
                context="training",
            )

        model_instance._info_msg("Starting DLC model training...")

        try:
            with suppress_print_from_package():
                train_network(str(config_path), **train_network_kwargs)
        except KeyboardInterrupt:  # pragma: no cover
            model_instance._info_msg(
                "DLC training stopped via Keyboard Interrupt"
            )
        except RuntimeError as e:
            msg = str(e)
            # TF1 signals end-of-training by raising CancelledError mid-queue
            hit_end_of_train = ("CancelledError" in msg) and (
                "fifo_queue_enqueue" in msg
            )
            if not hit_end_of_train:
                raise

    def _localize_trained_model(
        self,
        config: dict,
        model_instance,
        key: dict = None,
        params: dict = None,
    ) -> tuple[Path, str, Union[Path, None]]:
        """Localize the trained model and generate model ID.

        The train directory is resolved from *params* where they specify the
        model, falling back to the project config. ``shuffle`` and
        ``trainingsetindex`` are training parameters, so a model trained with
        an override is located in the folder that override produced.

        Parameters
        ----------
        config : dict
            DLC configuration (must include ``project_path``).
        model_instance
            Model table instance for logging.
        key : dict, optional
            ModelSelection key. Seeds the generated ``model_id`` hash so it is
            unique per selection (a parent and its same-day continuation get
            distinct ids). When ``None``, the id is deterministic per day
            (legacy behavior, retained for direct unit-test callers).
        params : dict, optional
            Training parameters. ``shuffle``, ``trainingsetindex`` and
            ``modelprefix`` are read from here first.

        Returns
        -------
        tuple of (Path, str, Path or None)
            The model config path, the generated ``model_id``, and this
            model's newest snapshot file (``None`` when training produced no
            snapshot).

        Raises
        ------
        FileNotFoundError
            If no train directory exists under the project.
        IndexError
            If ``trainingsetindex`` exceeds the project's
            ``TrainingFraction`` list.
        """
        from deeplabcut.utils import get_model_folder
        from deeplabcut.utils.auxiliaryfunctions import read_config

        project_path = Path(config["project_path"])
        config_path = project_path / "config.yaml"

        # Read the DLC config to get the correct structure
        dlc_config = read_config(str(config_path))

        # Try PyTorch engine first (DLC 3.x), fall back to TF.
        try:
            from deeplabcut.core.engine import Engine as _Engine

            _engines = [_Engine.PYTORCH, _Engine.TF]
        except ImportError:
            _engines = [None]  # older DLC: get_model_folder has no engine

        params = params or {}
        fractions = dlc_config.get("TrainingFraction", [0.95])
        set_index = int(params.get("trainingsetindex", 0))
        if set_index >= len(fractions):
            raise IndexError(
                f"trainingsetindex {set_index} exceeds the project's "
                f"{len(fractions)} TrainingFraction entries: {fractions}"
            )
        train_fraction = fractions[set_index]
        shuffle = int(params.get("shuffle", dlc_config.get("shuffle", 1)))
        # Spyglass stores `model_prefix`; DLC spells it `modelprefix`.
        model_prefix = (
            params.get("modelprefix")
            or params.get("model_prefix")
            or dlc_config.get("modelprefix", "")
        )

        train_dir = None
        for _engine in _engines:
            _kwargs = dict(
                trainFraction=train_fraction,
                shuffle=shuffle,
                cfg=dlc_config,
                modelprefix=model_prefix,
            )
            if _engine is not None:
                _kwargs["engine"] = _engine
            _model_dir = project_path / get_model_folder(**_kwargs)
            _train_dir = _model_dir / "train"
            if _train_dir.exists():
                train_dir = _train_dir
                break

        if train_dir is None:
            raise FileNotFoundError(
                f"Training directory not found under: {project_path}"
            )

        # DLC's own selection, which excludes a detector's snapshots and
        # reads `snapshotindex` the way evaluation and inference read it.
        snapshot_path, _ = self.select_snapshot(
            train_dir, config.get("snapshotindex", -1)
        )

        if snapshot_path is None:  # a TF project, or one DLC cannot read
            snapshot_path = self._newest_snapshot_on_disk(train_dir)

        if snapshot_path is None:
            # In test mode or if training failed, there may be none
            model_instance._warn_msg("No snapshot files found after training")

        latest_snapshot = self._snapshot_iteration(snapshot_path) or 0

        # Generate model ID. ``default_pk_name`` supplies the date segment,
        # so the prefix must stay date-free to avoid a doubled date. Hashing
        # the selection *key* keeps ids unique across models trained the same
        # day (e.g. a parent and its continuation share the date segment but
        # differ by model_selection_id).
        model_id = default_pk_name("mdl", key)

        model_instance._info_msg(
            f"Located trained model - snapshot: {latest_snapshot}, "
            f"model_id: {model_id}"
        )

        # Return the config path as the model path (standard DLC pattern)
        config_path = project_path / "config.yaml"
        return config_path, model_id, snapshot_path
