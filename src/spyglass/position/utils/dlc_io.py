"""Shared DLC I/O utilities for Position V1/V2 pipelines.

Consolidates duplicate DLC file reading logic with consistent API.
"""

import contextlib
import csv
import pickle
import re
import sys
from importlib import import_module
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import numpy as np
import pandas as pd
import ruamel.yaml as yaml

from spyglass.position.utils.general import get_most_recent_file  # noqa: F401
from spyglass.utils import logger

try:
    from deeplabcut import evaluate_network
    from deeplabcut.utils.auxiliaryfunctions import get_evaluation_folder

    # Check DLC version compatibility
    try:
        import deeplabcut
        from packaging import version

        if version.parse(deeplabcut.__version__) >= version.parse("3.0.0"):
            logger.warning(
                f"DLC {deeplabcut.__version__} detected. Position V1 workflows "
                "were designed for DLC 2.x and may encounter compatibility issues "
                "with DLC 3.0+. Consider using Position V2 for DLC 3.0+ support."
            )
    except (AttributeError, ValueError):
        pass
except ImportError:  # pragma: no cover
    evaluate_network, get_evaluation_folder = None, None  # pragma: no cover


def squeeze_individuals(
    df: pd.DataFrame, allow_multi_animal: bool = False
) -> pd.DataFrame:
    """Reduce DLC multi-animal output to the single-animal column layout.

    Spyglass position is single-animal: ``compute_pose_outputs`` derives one
    centroid and one orientation per frame. DLC's multi-animal output — which
    every SuperAnimal / Model Zoo model produces, since
    ``create_df_from_prediction(multi_animal=True)`` inserts an ``individuals``
    level — is therefore rejected by default.

    Parameters
    ----------
    df : pd.DataFrame
        Parsed DLC output.
    allow_multi_animal : bool, optional
        Opt out of the guard on output naming *several* individuals. Default
        False. It has no bearing on a single-individual level, which is
        always dropped.

    Returns
    -------
    pd.DataFrame
        3-level ``[scorer, bodypart, coords]`` when the extra level held a
        single individual; otherwise *df* unchanged.

    Raises
    ------
    ValueError
        If the frame is neither 3-level nor single-individual 4-level, and
        *allow_multi_animal* is False.

    Notes
    -----
    A length-1 ``individuals`` level names one animal and carries no further
    information, so it is dropped unconditionally. Gating that behind
    *allow_multi_animal* made every Model Zoo model raise on its own ordinary
    output, since DLC builds them all with ``multi_animal=True``.

    With several individuals the frame is returned **untouched**: the data
    names no single animal to choose. The failure belongs at the step that
    actually cannot cope.
    """
    nlevels = getattr(df.columns, "nlevels", None)
    if isinstance(df.columns, pd.MultiIndex) and nlevels == 3:
        return df

    names = df.columns.names or []
    individuals = (
        df.columns.get_level_values("individuals").unique().tolist()
        if nlevels == 4 and "individuals" in names
        else []
    )

    # A length-1 `individuals` level names one animal and carries nothing
    # else, so it is dropped before the guard rather than behind it. Gating it
    # made every Model Zoo model -- all of which are multi-animal by
    # construction -- raise on its own ordinary single-animal output.
    if len(individuals) == 1:
        logger.warning(
            "Multi-animal DLC output with a single individual "
            f"({individuals[0]!r}); dropping the 'individuals' level to match "
            "the single-animal layout."
        )
        return df.droplevel("individuals", axis=1)

    if not allow_multi_animal:
        raise ValueError(
            f"Invalid DLC file structure. Expected 3-level MultiIndex columns "
            f"[scorer, bodypart, coords], got {nlevels} levels."
            + (
                f" This is multi-animal output naming {len(individuals)} "
                "individuals (e.g. a SuperAnimal / Model Zoo model run with "
                "max_individuals > 1). Spyglass position tracks one animal "
                "per entry; pass allow_multi_animal=True to proceed anyway."
                if individuals
                else ""
            )
        )

    # Past the guard only with allow_multi_animal=True. A single individual
    # never reaches here: it was dropped above.
    if not individuals:
        logger.warning(
            "Spyglass position is built for single-animal DLC output; got "
            f"{nlevels} column levels ({list(names)}). Proceeding as "
            "requested. Downstream steps are likely to fail."
        )
        return df

    logger.warning(
        f"Multi-animal DLC output with {len(individuals)} individuals "
        f"({individuals}). Spyglass position tracks one animal per entry and "
        "will not choose for you -- the frame is passed through unchanged, so "
        "a downstream step will fail. Re-run inference with max_individuals=1 "
        "for a usable result."
    )
    return df


def parse_dlc_h5_output(
    h5_path: Union[Path, str],
    bodyparts: Optional[list[str]] = None,
    likelihood_thresh: Optional[float] = None,
    return_metadata: bool = True,
    allow_multi_animal: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, str, list]]:
    """Standardized DLC H5/CSV parsing for V1/V2 pipelines.

    Handles both .h5 and .csv DLC output files with consistent formatting.
    Supports filtering by bodyparts and likelihood threshold.

    Parameters
    ----------
    h5_path : Union[Path, str]
        Path to DLC output file (.h5 or .csv)
    bodyparts : Optional[list[str]], optional
        If provided, filter to only these bodyparts
    likelihood_thresh : Optional[float], optional
        If provided, set low-confidence points to NaN
    return_metadata : bool, optional
        If True, return (df, scorer, bodyparts) tuple.
        If False, return just DataFrame. Default True.
    allow_multi_animal : bool, optional
        Accept DLC multi-animal output, which carries an extra ``individuals``
        column level. Default False -- Spyglass position is built for
        single-animal tracking, so the guard is on unless a caller opts out.
        With one individual the level is squeezed and everything downstream is
        unchanged; with several the frame is passed through **as-is** and later
        stages will fail. See :func:`squeeze_individuals`.

    Returns
    -------
    Union[pd.DataFrame, Tuple[pd.DataFrame, str, list]]
        If return_metadata=True: (dataframe, scorer, bodyparts_list)
        If return_metadata=False: dataframe only

    Raises
    ------
    FileNotFoundError
        If h5_path doesn't exist
    ValueError
        If file format is unsupported
    ValueError
        If bodyparts filter contains invalid bodyparts

    Examples
    --------
    >>> # Basic usage with metadata
    >>> df, scorer, bodyparts = parse_dlc_h5_output("video1DLC_resnet50.h5")
    >>> print(f"Found {len(bodyparts)} bodyparts from {scorer}")

    >>> # Just get DataFrame
    >>> df = parse_dlc_h5_output("video1DLC_resnet50.h5", return_metadata=False)

    >>> # Filter specific bodyparts with likelihood threshold
    >>> df, _, _ = parse_dlc_h5_output(
    ...     "output.h5",
    ...     bodyparts=["nose", "tail"],
    ...     likelihood_thresh=0.9
    ... )
    """
    h5_path = Path(h5_path)

    if not h5_path.exists():
        raise FileNotFoundError(f"DLC output file not found: {h5_path}")

    # Load DLC data based on file extension
    if h5_path.suffix == ".h5":
        df = pd.read_hdf(h5_path)
    elif h5_path.suffix == ".csv":
        df = pd.read_csv(h5_path, header=[0, 1, 2], index_col=0)
    else:
        raise ValueError(
            f"Unsupported file format: {h5_path.suffix}. "
            "Expected .h5 or .csv DLC output file."
        )

    # Validate MultiIndex structure (DLC standard: [scorer, bodypart, coords])
    df = squeeze_individuals(df, allow_multi_animal=allow_multi_animal)

    # Extract metadata
    scorer = df.columns.get_level_values(0)[0]
    available_bodyparts = df.columns.get_level_values(1).unique().tolist()

    # Filter bodyparts if requested
    if bodyparts is not None:
        # Validate bodyparts exist
        invalid_parts = [
            bp for bp in bodyparts if bp not in available_bodyparts
        ]
        if invalid_parts:
            raise ValueError(
                f"Bodyparts not found in DLC output: {invalid_parts}. "
                f"Available: {available_bodyparts}"
            )

        # Filter DataFrame columns
        filtered_cols = [
            col
            for col in df.columns
            if col[1] in bodyparts  # col[1] is bodypart level
        ]
        df = df[filtered_cols]
        available_bodyparts = bodyparts

    # Apply likelihood threshold if provided
    if likelihood_thresh is not None:
        for bodypart in available_bodyparts:
            # Get likelihood column for this bodypart
            likelihood_col = (scorer, bodypart, "likelihood")
            if likelihood_col in df.columns:
                # Set x,y to NaN where likelihood < threshold
                low_conf_mask = df[likelihood_col] < likelihood_thresh
                for coord in ["x", "y"]:
                    coord_col = (scorer, bodypart, coord)
                    if coord_col in df.columns:
                        df.loc[low_conf_mask, coord_col] = np.nan

    if return_metadata:
        return df, scorer, available_bodyparts
    else:
        return df


def get_dlc_bodyparts(h5_path: Union[Path, str]) -> list[str]:
    """Extract bodypart names from DLC output file without loading full data.

    Parameters
    ----------
    h5_path : Union[Path, str]
        Path to DLC output file

    Returns
    -------
    list[str]
        List of bodypart names
    """
    h5_path = Path(h5_path)

    if h5_path.suffix == ".h5":
        # For h5, we can get columns without loading full data
        with pd.HDFStore(h5_path, mode="r") as store:
            # Get first key (typically 'df_with_missing')
            key = list(store.keys())[0]
            try:
                columns = store.get_storer(key).attrs.non_index_axes[0][1]
                return pd.Index(columns).get_level_values(1).unique().tolist()
            except AttributeError:
                # Fallback: read the data directly if metadata is not available
                df = pd.read_hdf(h5_path, key=key)
                return df.columns.get_level_values(1).unique().tolist()
    else:
        # For CSV, need to read header only
        df_header = pd.read_csv(h5_path, header=[0, 1, 2], index_col=0, nrows=0)
        return df_header.columns.get_level_values(1).unique().tolist()


def get_dlc_scorer(h5_path: Union[Path, str]) -> str:
    """Extract scorer name from DLC output file without loading full data.

    Parameters
    ----------
    h5_path : Union[Path, str]
        Path to DLC output file

    Returns
    -------
    str
        Scorer/model name
    """
    h5_path = Path(h5_path)

    if h5_path.suffix == ".h5":
        with pd.HDFStore(h5_path, mode="r") as store:
            key = list(store.keys())[0]
            try:
                columns = store.get_storer(key).attrs.non_index_axes[0][1]
                return pd.Index(columns).get_level_values(0)[0]
            except AttributeError:
                # Fallback: read the data directly if metadata is not available
                df = pd.read_hdf(h5_path, key=key)
                return df.columns.get_level_values(0)[0]
    else:
        df_header = pd.read_csv(h5_path, header=[0, 1, 2], index_col=0, nrows=0)
        return df_header.columns.get_level_values(0)[0]


def reformat_dlc_data(df: pd.DataFrame, bodyparts: list[str] = None) -> dict:
    """Reformat DLC DataFrame to bodypart-keyed dictionary (V1 compatibility).

    Converts DLC MultiIndex DataFrame to nested dict format used in V1.

    Parameters
    ----------
    df : pd.DataFrame
        DLC DataFrame with MultiIndex [scorer, bodypart, coords]
    bodyparts : list[str], optional
        If provided, filter to these bodyparts only

    Returns
    -------
    dict
        Nested dict: {bodypart: {coord: np.array}}
    """
    scorer = df.columns.get_level_values(0)[0]
    # `is None`, not truthiness: callers pass a pandas Index, whose truth
    # value is ambiguous and raises.
    available_bodyparts = (
        df.columns.get_level_values(1).unique().tolist()
        if bodyparts is None
        else list(bodyparts)
    )

    bodypart_data = {}
    for bodypart in available_bodyparts:
        bodypart_data[bodypart] = {}
        for coord in ["x", "y", "likelihood"]:
            col = (scorer, bodypart, coord)
            if col in df.columns:
                bodypart_data[bodypart][coord] = df[col].values

    return bodypart_data


def validate_dlc_file(h5_path: Union[Path, str]) -> bool:
    """Validate that file is a proper DLC output file.

    Parameters
    ----------
    h5_path : Union[Path, str]
        Path to potential DLC file

    Returns
    -------
    bool
        True if valid DLC file structure, False otherwise
    """
    try:
        h5_path = Path(h5_path)
        if not h5_path.exists() or h5_path.suffix not in [".h5", ".csv"]:
            return False

        # Try to parse without loading full data
        get_dlc_scorer(h5_path)
        get_dlc_bodyparts(h5_path)
        return True

    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        # Unparsable as a DLC file → not valid. An unexpected error (e.g. a
        # bug in the parse helpers) is left to propagate rather than masked
        # as "invalid file".
        return False


def validate_dlc_output_structure(
    df: pd.DataFrame, allow_multi_animal: bool = False
) -> None:
    """Validate that DataFrame has proper DLC MultiIndex column structure.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate

    Raises
    ------
    ValueError
        If DataFrame doesn't have expected MultiIndex structure
    """
    df = squeeze_individuals(df, allow_multi_animal=allow_multi_animal)
    if df.columns.nlevels != 3:  # multi-animal, opted in -- names differ
        return

    # Validate column level names
    expected_names = ["scorer", "bodypart", "coords"]
    actual_names = list(df.columns.names)
    if actual_names != expected_names:
        raise ValueError(
            f"Invalid column levels. Expected {expected_names}, "
            f"got {actual_names}"
        )


def convert_dlc_to_position_df(
    df: pd.DataFrame, likelihood_thresh: Optional[float] = None
) -> pd.DataFrame:
    """Convert DLC MultiIndex DataFrame to flat position DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DLC DataFrame with MultiIndex [scorer, bodypart, coords]
    likelihood_thresh : float, optional
        If provided, set x/y to NaN where likelihood < threshold

    Returns
    -------
    pd.DataFrame
        Flattened DataFrame with columns like 'bodypart_x', 'bodypart_y', 'bodypart_likelihood'
    """
    # Validate input structure
    validate_dlc_output_structure(df)

    # Get metadata
    scorer = df.columns.get_level_values(0)[0]
    bodyparts = df.columns.get_level_values(1).unique().tolist()

    # Build flat DataFrame
    result_data = {}
    for bodypart in bodyparts:
        for coord in ["x", "y", "likelihood"]:
            col = (scorer, bodypart, coord)
            if col in df.columns:
                column_name = f"{bodypart}_{coord}"
                result_data[column_name] = df[col].copy()

    result_df = pd.DataFrame(result_data, index=df.index)

    # Apply likelihood threshold if provided
    if likelihood_thresh is not None:
        for bodypart in bodyparts:
            likelihood_col = f"{bodypart}_likelihood"
            if likelihood_col in result_df.columns:
                # Set x,y to NaN where likelihood < threshold
                low_conf_mask = result_df[likelihood_col] < likelihood_thresh
                for coord in ["x", "y"]:
                    coord_col = f"{bodypart}_{coord}"
                    if coord_col in result_df.columns:
                        result_df.loc[low_conf_mask, coord_col] = np.nan

    return result_df


# === DLC Utilities (Moved from utils_dlc.py) ===


@contextlib.contextmanager
def suppress_print_from_package(package: str = "deeplabcut"):
    """Suppress stdout/stderr writes that originate from *package*.

    Replaces sys.stdout and sys.stderr with a proxy that walks the call stack
    on every write; output whose innermost package-level frame matches
    ``package`` is dropped, everything else passes through unchanged.

    More reliable than patching builtins.print because it also catches tqdm
    progress bars and any code that calls sys.stdout.write() directly.
    """
    import inspect
    import sys

    class _PackageFilter:
        """Proxy stream: suppress writes from *package*, pass others through."""

        def __init__(self, stream: object) -> None:
            self._stream = stream

        def write(self, text: str) -> int:
            for frame_info in inspect.stack():
                # Real FrameInfo objects store the frame in .frame;
                # test mocks may expose f_globals directly on the object.
                fg = getattr(frame_info, "f_globals", None)
                if fg is None:
                    raw = getattr(frame_info, "frame", None)
                    fg = getattr(raw, "f_globals", {}) if raw else {}
                if fg.get("__name__", "").startswith(package):
                    return len(text)  # drop — came from target package
            return self._stream.write(text)

        def flush(self) -> None:
            return self._stream.flush()

        def __getattr__(self, name: str):
            return getattr(self._stream, name)

    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = _PackageFilter(old_stdout)
    sys.stderr = _PackageFilter(old_stderr)
    try:
        yield
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


@contextlib.contextmanager
def dedupe_warnings(pattern: str = r"\"[^\"]*\"|'[^']*'"):
    """Emit each distinct warning raised in the block only once.

    Python's own duplicate filtering keys on the exact message text, so a
    library that interpolates a changing value into an otherwise identical
    warning defeats it. Reading one NWB file through hdmf emits, e.g.::

        Device.model was detected as a string ... Remapping "unknown" ...
        Device.model was detected as a string ... Remapping "unknown2" ...

    -- two warnings about one schema-migration fact, neither actionable by
    the caller. This collapses them to one by ignoring quoted literals
    when deciding whether two warnings are "the same".

    Warnings are re-emitted after the block with their original filename
    and line number, so ``-W`` settings and pytest's warning capture still
    behave normally; only the repeats are dropped.

    Parameters
    ----------
    pattern : str, optional
        Regex for the varying parts to mask before comparing messages. By
        default, single- and double-quoted literals.

    Yields
    ------
    list
        The captured ``warnings.WarningMessage`` records, populated on
        exit. Useful for asserting in tests.
    """
    import re
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught

    seen = set()
    for w in caught:
        key = (w.category, re.sub(pattern, "", str(w.message)))
        if key in seen:
            continue
        seen.add(key)
        # warn_explicit rather than warn: keeps the blame on the code that
        # actually raised it instead of reattributing every warning here.
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)


# Test mode conditional for compatibility
from spyglass.settings import test_mode

test_mode_suppress = (
    suppress_print_from_package if test_mode else contextlib.nullcontext
)


class DLCProjectReader:  # Note: simplifying to require only project path
    def __init__(self, dlc_dir, filename_prefix=""):
        self.dlc_dir = Path(dlc_dir)
        if not self.dlc_dir.exists():
            raise FileNotFoundError(  # pragma: no cover
                f"Unable to find dlc_dir {dlc_dir}."
            )

        # meta file: info about this  DLC run (input video, configuration, etc.)
        pkl_paths = list(self.dlc_dir.rglob(f"{filename_prefix}*meta.pickle"))
        # data file: h5 - body part outputs from the DLC post estimation step
        h5_paths = list(self.dlc_dir.rglob(f"{filename_prefix}*.h5"))
        # config file: configuration for invoking the DLC post estimation step
        yml_paths = list(self.dlc_dir.glob(f"{filename_prefix}*.y*ml"))

        if len(yml_paths) > 1:  # If multiple, defer to the one we save.
            yml_paths = [  # pragma: no cover
                p for p in yml_paths if p.stem == "dj_dlc_config"
            ]

        if (
            not test_mode
            and not len(pkl_paths) == len(h5_paths) == len(yml_paths) == 1
        ):
            raise ValueError(  # pragma: no cover
                "Unable to find one unique .pickle, .h5, and .yaml file in: "
                + f"{dlc_dir}\n"
                + f"Found: {len(pkl_paths)}, {len(h5_paths)}, {len(yml_paths)}"
            )

        self.pkl_path = pkl_paths[0]
        self.h5_path = h5_paths[0]
        self.yml_path = yml_paths[0]

        self._pkl = None
        self._rawdata = None
        self._yml = None
        self._data = None

        yml_frac = (np.array(self.yml["TrainingFraction"]) * 100).astype(int)
        pkl_frac = int(self.pkl["training set fraction"] * 100)
        shuffle = re.search(r"shuffle(\d+)", self.pkl["Scorer"]).groups()[0]

        self.model = {
            "Scorer": self.pkl["Scorer"],
            "Task": self.yml["Task"],
            "date": self.yml["date"],
            "iteration": self.pkl["iteration (active-learning)"],
            "shuffle": int(shuffle),
            "snapshotindex": self.yml["snapshotindex"],
            "trainingsetindex": np.where(yml_frac == pkl_frac)[0][0],
            "training_iteration": int(self.pkl["Scorer"].split("_")[-1]),
        }

        self.fps = self.pkl["fps"]
        self.nframes = self.pkl["nframes"]
        self.creation_time = self.h5_path.stat().st_mtime

    @property
    def pkl(self):
        """Pickle object with metadata about the DLC run."""
        if self._pkl is None:
            with open(self.pkl_path, "rb") as f:
                self._pkl = pickle.load(f)
        return self._pkl["data"]

    @property  # DLC aux_func.read_config exists, but it rewrites proj path
    def yml(self) -> dict:
        """Dictionary of the yaml file DLC metadata."""
        if self._yml is None:
            with open(self.yml_path, "rb") as f:
                safe_yaml = yaml.YAML(typ="safe", pure=True)
                self._yml = safe_yaml.load(f)
        return self._yml

    @property
    def rawdata(self):
        """Pandas dataframe of the DLC output from the h5 file."""
        if self._rawdata is None:
            self._rawdata = pd.read_hdf(self.h5_path)
        return self._rawdata

    @property
    def data(self) -> dict:
        """Dictionary of the bodyparts and corresponding dataframe data."""
        if self._data is None:
            self._data = self.reformat_rawdata()
        return self._data

    @property
    def df(self) -> pd.DataFrame:
        """Pandas dataframe of the DLC output from the h5 file."""
        top_level = self.rawdata.columns.levels[0][0]
        return self.rawdata.get(top_level)

    @property
    def body_parts(self) -> list[str]:
        """List of body parts in the DLC output."""
        return self.df.columns.levels[0].tolist()

    def reformat_rawdata(self) -> dict:
        """Reformat the rawdata from the h5 file to a more useful dictionary."""
        if not len(self.rawdata) == self.pkl["nframes"]:  # pragma: no cover
            raise ValueError(
                f"Total frames from .h5 file ({len(self.rawdata)}) differs "
                + f'from .pickle ({self.pkl["nframes"]})'
            )

        body_parts_position = {}
        for body_part in self.body_parts:
            body_parts_position[body_part] = {
                c: self.df.get(body_part).get(c).values
                for c in self.df.get(body_part).columns
            }

        return body_parts_position


def read_yaml(fullpath, filename="*"):
    """Return contents of yml in fullpath. If available, defer to our version

    Parameters
    ----------
    fullpath: Union[str, pathlib.Path]
        Directory with yaml files
    filename: str
        Filename, no extension. Permits wildcards.

    Returns
    -------
    tuple
        filepath and contents as dict
    """
    from deeplabcut.utils.auxiliaryfunctions import read_config

    # Take the DJ-saved if there. If not, return list of available
    yml_paths = list(Path(fullpath).glob("dj_dlc_config.yaml")) or sorted(
        list(Path(fullpath).glob(f"{filename}.y*ml"))
    )

    if len(yml_paths) != 1:
        raise FileNotFoundError(  # pragma: no cover
            f"Expected one yaml file, found {len(yml_paths)}:\n{fullpath}"
        )

    return yml_paths[0], read_config(yml_paths[0])


def save_yaml(output_dir, config_dict, filename="dj_dlc_config", mkdir=True):
    """Save config_dict to output_path as filename.yaml.

    By default, preserves original.

    Parameters
    ----------
    output_dir: where to save yaml file
    config_dict: dict of config params or element-deeplabcut model.Model dict
    filename: Optional, default 'dj_dlc_config' or preserve original 'config'
              Set to 'config' to overwrite original file.
              If extension is included, removed and replaced with "yaml".
    mkdir (bool): Optional, True. Make new directory if output_dir not exist

    Returns
    -------
    str
        path of saved file as string - due to DLC func preference for strings
    """
    from deeplabcut.utils.auxiliaryfunctions import write_config

    if "config_template" in config_dict:  # if passed full model.Model dict
        config_dict = config_dict["config_template"]  # pragma: no cover
    if mkdir:
        Path(output_dir).mkdir(exist_ok=True)
    if "." in filename:  # if user provided extension, remove
        filename = filename.split(".")[0]  # pragma: no cover

    output_filepath = Path(output_dir) / f"{filename}.yaml"
    write_config(output_filepath, config_dict)

    return str(output_filepath)


def route_gputouse_to_device(
    source: dict, target: dict, warn, context: str
) -> None:
    """Route a legacy ``gputouse`` request to the modern ``device`` selector.

    Position V2 targets DeepLabCut >= 3 (PyTorch engine), which selects the GPU
    via ``device`` (e.g. ``"cuda:0"``). ``gputouse`` is a V1/TensorFlow
    parameter that the PyTorch ``analyze_videos``/``train_network`` paths
    ignore, so a stray ``gputouse`` would otherwise silently have no effect.
    When *source* carries ``gputouse``, warn, drop it from *target* so the
    ignored parameter is never forwarded, and set ``target["device"]`` to the
    best available option -- unless *target* already specifies ``device``, in
    which case the explicit choice wins.

    The ``gputouse`` -> ``device`` mapping mirrors DeepLabCut's own
    ``_gpu_to_use_to_device`` (integer ``N`` -> ``"cuda:N"``).

    Parameters
    ----------
    source : dict
        Parameter dict that may contain ``gputouse`` (call kwargs or stored
        params).
    target : dict
        The kwargs dict actually passed to the DLC function; mutated in place.
    warn : callable
        One-argument logging callable used to emit the warning.
    context : str
        Short label for the message, e.g. ``"inference"`` or ``"training"``.
    """
    if source.get("gputouse") is None:
        return  # nothing requested (absent or explicit None)
    gpu = source["gputouse"]
    target.pop("gputouse", None)  # never forward the ignored legacy parameter
    if target.get("device"):
        warn(
            "Ignoring `gputouse` (a v1/TensorFlow parameter) on the v2 "
            f"{context} path; using the provided device={target['device']!r} "
            "instead."
        )
        return
    try:
        device = f"cuda:{int(gpu)}"
    except (TypeError, ValueError):
        warn(
            f"`gputouse={gpu!r}` could not be mapped to a device and is "
            f"ignored on the v2 {context} path; DLC will select a GPU "
            "automatically. Set `device` directly to control selection."
        )
        return
    warn(
        "`gputouse` is a v1/TensorFlow parameter and is not used by the v2 "
        f"PyTorch {context} path; routing gputouse={gpu!r} to "
        f"device={device!r}. Set `device` directly (e.g. 'cuda:0') to control "
        "GPU selection in v2."
    )
    target["device"] = device


def import_analyze_videos(engine: Optional[str]) -> Callable:
    """Import ``analyze_videos`` for the engine a DLC project selects.

    Parameters
    ----------
    engine : str or None
        A project config's ``engine`` key. ``"pytorch"`` selects DLC 3.x's
        PyTorch backend; anything else — including None, as in every DLC 2.x
        project — selects the TensorFlow backend.

    Returns
    -------
    Callable
        The selected backend's ``analyze_videos``.

    Raises
    ------
    ImportError
        If the selected backend is not installed.

    Notes
    -----
    Only the selected backend is imported. The two are not both present in a
    typical install -- DLC 2.x ships no PyTorch backend, and a torch-only DLC
    3.x install ships no TensorFlow one -- so importing both aborts inference
    before it reaches the one that would have worked.
    """
    module = (
        "deeplabcut.pose_estimation_pytorch"
        if engine == "pytorch"
        else "deeplabcut.pose_estimation_tensorflow"
    )
    try:
        return import_module(module).analyze_videos
    except ImportError as e:
        installed = getattr(
            sys.modules.get("deeplabcut"), "__version__", "unknown"
        )
        raise ImportError(
            f"DLC project engine {engine!r} requires {module}, which this "
            f"DeepLabCut install (version {installed}) does not provide."
        ) from e


def do_pose_estimation(
    video_filepaths,
    dlc_model,
    project_path,
    output_dir,
    videotype="",
    gputouse=None,
    save_as_csv=False,
    batchsize=None,
    cropping=None,
    TFGPUinference=True,
    dynamic=(False, 0.5, 10),
    robust_nframes=False,
    allow_growth=False,
    use_shelve=False,
):
    """Launch DLC's analyze_videos within element-deeplabcut

    Other optional parameters may be set other than those described below. See
    deeplabcut.analyze_videos parameters for descriptions/defaults.

    Parameters
    ----------
    video_filepaths: list of videos to analyze
    dlc_model: element-deeplabcut dlc.Model dict
    project_path: path to project config.yml
    output_dir: where to save output
    """
    import yaml

    # Read the engine before importing, so only the selected backend loads.
    config_filepath = Path(project_path) / "config.yaml"
    with open(config_filepath, "r") as config_file:
        config = yaml.safe_load(config_file)
    analyze_videos = import_analyze_videos(config.get("engine"))

    # ---- Build and save DLC configuration (yaml) file ----
    dlc_config = dlc_model["config_template"]
    dlc_project_path = Path(project_path)
    dlc_config["project_path"] = dlc_project_path.as_posix()

    # ---- Write config files ----
    # To output dir: Important for loading/parsing output in datajoint
    _ = save_yaml(output_dir, dlc_config)
    # To project dir: Required by DLC to run the analyze_videos
    if dlc_project_path != output_dir:
        config_filepath = save_yaml(dlc_project_path, dlc_config)

    # ---- Trigger DLC prediction job ----
    # Build parameter dict with only core parameters that are widely supported
    core_params = {
        "config": config_filepath,
        "videos": video_filepaths,
        "shuffle": dlc_model["shuffle"],
        "trainingsetindex": dlc_model["trainingsetindex"],
        "destfolder": output_dir,
    }

    # Add optional parameters only if they have non-default values
    if dlc_model.get("model_prefix"):
        core_params["modelprefix"] = dlc_model["model_prefix"]
    if videotype:
        core_params["videotype"] = videotype
    if save_as_csv:
        core_params["save_as_csv"] = save_as_csv
    if batchsize is not None:
        core_params["batchsize"] = batchsize
    if cropping is not None:
        core_params["cropping"] = cropping

    # Engine-specific parameters
    is_pytorch = config.get("engine") == "pytorch"
    if not is_pytorch:
        # TensorFlow engine specific parameters
        if gputouse is not None:
            core_params["gputouse"] = gputouse
        if TFGPUinference is not None:
            core_params["TFGPUinference"] = TFGPUinference
        if dynamic != (False, 0.5, 10):  # Only if not default
            core_params["dynamic"] = dynamic
        if robust_nframes:
            core_params["robust_nframes"] = robust_nframes
        if allow_growth:
            core_params["allow_growth"] = allow_growth
        if use_shelve:
            core_params["use_shelve"] = use_shelve

    analyze_videos(**core_params)


# DLC 2.x evaluation-CSV headers, odd spacing and colon included. These double
# as the field names DLCModelEvaluation.make indexes.
_LEGACY_EVAL_FIELDS = (
    "Training iterations:",
    " Train error(px)",
    " Test error(px)",
    "p-cutoff used",
    "Train error with p-cutoff",
    "Test error with p-cutoff",
)

# DLC 3.x writes the same measurements under its own column names.
_MODERN_TO_LEGACY_EVAL = {
    "Training iterations:": "Training epochs",
    " Train error(px)": "train rmse",
    " Test error(px)": "test rmse",
    "p-cutoff used": "pcutoff",
    "Train error with p-cutoff": "train rmse_pcutoff",
    "Test error with p-cutoff": "test rmse_pcutoff",
}


def to_legacy_eval_fields(csv_results: dict) -> dict:
    """Normalize a DLC evaluation-CSV row to the DLC 2.x field spellings.

    Parameters
    ----------
    csv_results : dict
        One parsed row of a DLC evaluation CSV.

    Returns
    -------
    dict
        *csv_results* unchanged when it already uses the 2.x spellings;
        otherwise the 3.x columns renamed to them, with any column the file
        does not carry mapped to None.

    Notes
    -----
    A 2.x row passes through untouched: its headers are already the field
    names, so renaming it unconditionally replaced real measurements with
    whatever the 3.x lookups missed. An absent column maps to None rather than
    a stand-in value: ``DLCModelEvaluation`` persists this verbatim, so a
    guessed number would be stored as if it had been measured.
    """
    if any(field in csv_results for field in _LEGACY_EVAL_FIELDS):
        return csv_results

    return {
        legacy: csv_results.get(modern)
        for legacy, modern in _MODERN_TO_LEGACY_EVAL.items()
    }


def get_dlc_model_eval(
    yml_path: str,
    model_prefix: str,
    shuffle: int,
    trainingsetindex: int,
    dlc_config: str,
):
    project_path = Path(yml_path).parent

    # DLC 3's PyTorch evaluate_network rejects a numpy integer as "Invalid
    # trainingsetindex", and fetch1 returns np.int64. Convert the index; do
    # not fall back to another one, which evaluates a different training
    # fraction under the requested key.
    trainingsetindex = int(trainingsetindex)
    # Looked up before evaluating: an out-of-range index must fail without
    # spending a DLC evaluation first.
    train_fraction = dlc_config["TrainingFraction"][trainingsetindex]

    with suppress_print_from_package():
        evaluate_network(
            yml_path,
            Shuffles=[shuffle],  # this needs to be a list
            trainingsetindex=trainingsetindex,
            comparisonbodyparts="all",
        )

    return read_dlc_model_eval(
        project_path,
        dlc_config,
        shuffle,
        trainingsetindex,
        model_prefix,
        train_fraction=train_fraction,
    )


def read_dlc_model_eval(
    project_path: Union[str, Path],
    dlc_config: dict,
    shuffle: int,
    trainingsetindex: int,
    model_prefix: str = "",
    train_fraction: Optional[float] = None,
) -> dict:
    """Read one model's evaluation results, normalized to 2.x field names.

    Resolves the evaluation folder for exactly this shuffle and training
    fraction, so a project holding several of either cannot return another
    model's metrics.

    Parameters
    ----------
    project_path : str or Path
        DLC project directory.
    dlc_config : dict
        Parsed project config, read for ``TrainingFraction``.
    shuffle : int
        Shuffle to read.
    trainingsetindex : int
        Index into ``TrainingFraction``.
    model_prefix : str, optional
        DLC model prefix, by default "".
    train_fraction : float, optional
        The fraction for *trainingsetindex*. Looked up from *dlc_config* when
        not given.

    Returns
    -------
    dict
        Evaluation fields in the DLC 2.x spellings, with any column the file
        does not carry set to None.

    Raises
    ------
    RuntimeError
        If the folder is absent or its CSV cannot be parsed.
    """
    if get_evaluation_folder is None:  # pragma: no cover
        raise RuntimeError("DeepLabCut is required to read evaluation results")

    project_path = Path(project_path)
    if train_fraction is None:
        train_fraction = dlc_config["TrainingFraction"][int(trainingsetindex)]

    eval_folder = get_evaluation_folder(
        trainFraction=train_fraction,
        shuffle=shuffle,
        cfg=dlc_config,
        modelprefix=model_prefix,
    )
    eval_path = project_path / eval_folder

    if not eval_path.exists():
        raise RuntimeError(
            f"Evaluation folder not found: {eval_path}. "
            "Run DLC evaluation before fetching results."
        )

    try:
        csv_file = get_most_recent_file(eval_path, ext=".csv")
        with open(csv_file, newline="") as f:
            csv_results = list(csv.DictReader(f, delimiter=","))[0]

        results = to_legacy_eval_fields(csv_results)
        results["results_path"] = str(csv_file)
        return results

    except (OSError, KeyError, ValueError, TypeError, AttributeError) as e:
        raise RuntimeError(
            f"Failed to parse evaluation results from {eval_path}: {e}"
        ) from e
