import os
from pathlib import Path

import datajoint as dj

from spyglass.position.utils import (
    get_param_names,
    suppress_print_from_package,
    test_mode_suppress,
)
from spyglass.position.utils.general import file_log
from spyglass.position.v1.position_dlc_project import DLCProject
from spyglass.settings import test_mode
from spyglass.utils import SpyglassMixin, logger

schema = dj.schema("position_v1_dlc_training")


@schema
class DLCModelTrainingParams(SpyglassMixin, dj.Lookup):
    """Parameters for training a DLC model.

    Attributes
    ----------
    dlc_training_params_name : str
        Descriptive name of parameter set
    params : dict
        Parameters to pass to DLC training functions. Must include shuffle,
        trainingsetindex, net_type, and gputouse. Project_path and video_sets
        will be ignored in favor of spyglass-managed config.yaml.
    """

    definition = """
    # Parameters to specify a DLC model training instance
    # For DLC ≤ v2.0, include scorer_lecacy = True in params
    dlc_training_params_name      : varchar(50) # descriptive name of parameter set
    ---
    params                        : longblob    # dictionary of all applicable parameters
    """

    required_params = (
        "shuffle",
        "trainingsetindex",
        "net_type",
        "gputouse",
    )
    skipped_params = ("project_path", "video_sets")

    @classmethod
    def insert_new_params(cls, paramset_name: str, params: dict, **kwargs):
        """
        Insert a new set of training parameters into dlc.TrainingParamSet.

        Parameters
        ----------
        paramset_name : str
            Description of parameter set to be inserted
        params : dict
            Dictionary including all settings to specify model training.
            Must include shuffle & trainingsetindex b/c not in config.yaml.
            project_path and video_sets will be overwritten by config.yaml.
            Note that trainingsetindex is 0-indexed
        """
        if not set(cls.required_params).issubset(params):
            raise ValueError(f"Missing required params: {cls.required_params}")
        params = {
            k: v for k, v in params.items() if k not in cls.skipped_params
        }

        param_pk = {"dlc_training_params_name": paramset_name}
        param_query = cls & param_pk

        if param_query:
            cls()._info_msg(
                f"New param set not added\n"
                f"A param set with name: {paramset_name} already exists"
            )
            return
        cls.insert1({**param_pk, "params": params}, **kwargs)

    @classmethod
    def get_accepted_params(cls):
        """Return all accepted parameters for DLC model training."""
        from deeplabcut import create_training_dataset, train_network

        return set(
            [
                *get_param_names(train_network),
                *get_param_names(create_training_dataset),
            ]
        )


@schema
class DLCModelTrainingSelection(SpyglassMixin, dj.Manual):
    definition = """ # Specification for a DLC model training instance
    -> DLCProject
    -> DLCModelTrainingParams
    training_id     : int # unique integer
    # allows for multiple training runs for a specific parameter set and project
    ---
    model_prefix='' : varchar(32)
    """

    def insert1(self, key, **kwargs):  # Auto-increment training_id
        """Override insert1 to auto-increment training_id if not provided."""
        if not (training_id := key.get("training_id")):
            training_id = (
                dj.U().aggr(self & key, n="max(training_id)").fetch1("n") or 0
            ) + 1
        super().insert1({**key, "training_id": training_id}, **kwargs)


def latest_snapshot_index(train_dir: Path) -> int:
    """Index of the most recently written TensorFlow snapshot.

    Parameters
    ----------
    train_dir : Path
        A DLC model's ``train`` directory.

    Returns
    -------
    int
        The snapshot index. Zero only under ``test_mode``, where training is
        deliberately incomplete.

    Raises
    ------
    FileNotFoundError
        If no snapshot is found outside ``test_mode``.

    Notes
    -----
    DLC judges "latest" by snapshot magnitude; this means most recently
    written. Only the TensorFlow engine writes the ``*index*`` files searched
    here. The PyTorch engine, the DLC 3 default, writes ``snapshot-*.pt``,
    so a PyTorch project finds nothing and raises rather than reporting 0,
    which would be indistinguishable from a real snapshot index.
    """
    latest, max_modified_time = None, 0
    for snapshot in train_dir.glob("*index*"):
        modified_time = os.path.getmtime(snapshot)
        if modified_time > max_modified_time:
            latest = int(snapshot.stem[9:])
            max_modified_time = modified_time

    if latest is not None:
        return latest

    if not test_mode:
        raise FileNotFoundError(
            f"No training snapshot found under {train_dir}. The PyTorch "
            "engine writes snapshot-*.pt, which this search does not match."
        )
    return 0


@schema
class DLCModelTraining(SpyglassMixin, dj.Computed):
    definition = """
    -> DLCModelTrainingSelection
    ---
    project_path         : varchar(255) # Path to project directory
    latest_snapshot: int unsigned # latest exact snapshot index (i.e., never -1)
    config_template: longblob     # stored full config file
    """

    log_path = None

    # To continue from previous training snapshot,
    # devs suggest editing pose_cfg.yml
    # https://github.com/DeepLabCut/DeepLabCut/issues/70

    def make_fetch(self, key):
        """Launch training for each entry in DLCModelTrainingSelection."""
        config_path = (DLCProject & key).fetch1("config_path")
        self.log_path = Path(config_path).parent / "log.log"
        return self._logged_make_fetch(key)

    @file_log(logger, console=True)
    def _logged_make_fetch(self, key):

        model_prefix = (DLCModelTrainingSelection & key).fetch1("model_prefix")
        config_path, project_name = (DLCProject() & key).fetch1(
            "config_path", "project_name"
        )
        params = (DLCModelTrainingParams & key).fetch1("params")
        training_filelist = [  # don't overwrite origin video_sets
            Path(fp).as_posix()
            for fp in (DLCProject.File & key).fetch("file_path")
        ]

        return [
            model_prefix,
            config_path,
            project_name,
            params,
            training_filelist,
        ]

    @file_log(logger, console=True)
    def make_compute(
        self,
        key,
        model_prefix,
        config_path,
        project_name,
        params,
        training_filelist,
    ):
        from deeplabcut import create_training_dataset, train_network
        from deeplabcut.utils.auxiliaryfunctions import read_config

        from spyglass.position.utils import read_yaml, save_yaml

        try:
            from deeplabcut.utils.auxiliaryfunctions import get_model_folder
        except (ImportError, ModuleNotFoundError):  # pragma: no cover
            from deeplabcut.utils.auxiliaryfunctions import (
                GetModelFolder as get_model_folder,
            )

        dlc_config = read_config(config_path)
        project_path = dlc_config["project_path"]

        # ---- Build and save DLC configuration (yaml) file ----
        dlc_config = read_yaml(project_path)[1] or read_config(config_path)
        dlc_config.update(
            {
                **params,
                "project_path": Path(project_path).as_posix(),
                "modelprefix": model_prefix,
                "train_fraction": dlc_config["TrainingFraction"][
                    int(dlc_config.get("trainingsetindex", 0))
                ],
                "training_filelist_datajoint": training_filelist,
            }
        )

        # Write dlc config file to base project folder
        dlc_cfg_filepath = save_yaml(project_path, dlc_config)

        # DLC 3.x requires Engine enum, not a raw string. Convert if needed.
        try:
            from deeplabcut.core.engine import Engine as _Engine

            _dlc3 = True
        except ImportError:
            _dlc3 = False

        def _to_engine(val):
            """Convert a string engine name to Engine enum for DLC 3.x."""
            if _dlc3 and isinstance(val, str):
                return _Engine(val)
            return val

        # ---- create training dataset ----
        training_dataset_kwargs = {
            k: v
            for k, v in dlc_config.items()
            if k in get_param_names(create_training_dataset)
        }
        if "engine" in training_dataset_kwargs:
            training_dataset_kwargs["engine"] = _to_engine(
                training_dataset_kwargs["engine"]
            )
        self._info_msg("creating training dataset")

        # `train_network` below trains this shuffle, so the dataset is made
        # for the same one. `shuffle` is in `required_params`.
        training_dataset_kwargs["Shuffles"] = [int(params["shuffle"])]

        with test_mode_suppress():
            create_training_dataset(dlc_cfg_filepath, **training_dataset_kwargs)

        # ---- Trigger DLC model training job ----
        train_network_kwargs = {
            k: v
            for k, v in dlc_config.items()
            if k in get_param_names(train_network)
        }
        if "engine" in train_network_kwargs:
            train_network_kwargs["engine"] = _to_engine(
                train_network_kwargs["engine"]
            )
        for k in ["shuffle", "trainingsetindex", "maxiters"]:
            if value := train_network_kwargs.get(k):
                train_network_kwargs[k] = int(value)
        if test_mode:
            train_network_kwargs["maxiters"] = 2
            if _dlc3:  # DLC 3.x PyTorch uses epochs instead of maxiters
                train_network_kwargs.setdefault("epochs", 1)
                train_network_kwargs.setdefault("save_epochs", 1)

        try:
            with suppress_print_from_package():
                train_network(dlc_cfg_filepath, **train_network_kwargs)
        except KeyboardInterrupt:  # pragma: no cover
            self._info_msg("DLC training stopped via Keyboard Interrupt")
        except Exception as e:
            msg = str(e)
            hit_end_of_train = ("CancelledError" in msg) and (
                "fifo_queue_enqueue" in msg
            )
            if not hit_end_of_train:
                raise

        train_dir = (
            project_path
            / get_model_folder(
                trainFraction=dlc_config["train_fraction"],
                shuffle=dlc_config["shuffle"],
                cfg=dlc_config,
                modelprefix=dlc_config["modelprefix"],
            )
            / "train"
        )
        latest_snapshot = latest_snapshot_index(train_dir)

        self_insert = dict(
            key,
            project_path=project_path,
            latest_snapshot=latest_snapshot,
            config_template=dlc_config,
        )
        dlc_model_name = (
            f"{key['project_name']}_"
            + f"{key['dlc_training_params_name']}_{key['training_id']:02d}"
        )
        model_source_kwargs = dict(
            dlc_model_name=dlc_model_name,
            project_name=key["project_name"],
            source="FromUpstream",
            key=key,
            skip_duplicates=True,
        )

        return [self_insert, model_source_kwargs]

    @file_log(logger, console=True)
    def make_insert(self, key, self_insert, model_source_kwargs):
        from .position_dlc_model import DLCModelSource

        self.insert1(self_insert)
        DLCModelSource.insert_entry(**model_source_kwargs)
