import atexit
import json
from functools import cached_property
from hashlib import md5, sha256
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import h5py
import numpy as np
import pynwb
from hdmf.build import TypeMap
from hdmf.spec import NamespaceCatalog
from pynwb.spec import NWBDatasetSpec, NWBGroupSpec, NWBNamespace
from tqdm import tqdm

DEFAULT_BATCH_SIZE = 32768
SHA256_CHUNK_SIZE = 1024 * 1024
IGNORED_KEYS = ["version", "source_script"]
PRECISION_LOOKUP = dict(ProcessedElectricalSeries=4)


def get_file_namespaces(file_path: Union[str, Path]) -> dict:
    """Get all namespace versions from an NWB file.

    WARNING: This function falsely reports core <= 2.6.0 as 2.6.0-alpha

    Parameters
    ----------
    file_path : Union[str, Path]
        Path to the NWB file.
    """
    catalog = NamespaceCatalog(NWBGroupSpec, NWBDatasetSpec, NWBNamespace)
    pynwb.NWBHDF5IO.load_namespaces(catalog, file_path)
    name_cat = TypeMap(catalog).namespace_catalog

    return {
        ns_name: name_cat.get_namespace(ns_name).get("version", None)
        for ns_name in name_cat.namespaces
    }


DIGESTS = {"sha256": sha256, "md5": md5}
#: What to compute when the broker cannot say which it enforces.
UPLOAD_DIGESTS = ("sha256", "md5")


def digest_file(
    file_path: Union[str, Path],
    algorithms: Iterable[str] = ("sha256",),
    chunk_size: int = SHA256_CHUNK_SIZE,
    show_progress: bool = False,
) -> Dict[str, str]:
    """Return the requested digests of a file's raw bytes, in one read.

    Digests the raw bytes, unlike `NwbfileHasher`, which digests HDF5 datasets
    and ignores parts carrying no scientific content.

    Computes only what is asked for, since each digest over a multi-gigabyte
    file is expensive; `StoreClient.upload_digests` says which the broker's
    store enforces. Several digests share one read.

    Parameters
    ----------
    file_path : Union[str, Path]
        Path to any file. Not NWB-specific.
    algorithms : iterable of str, optional
        Names from `DIGESTS`. Defaults to SHA-256, the object store's address
        for the file.
    chunk_size : int, optional
        Bytes read per iteration. Much larger than `DEFAULT_BATCH_SIZE`, which
        sizes reads of individual datasets rather than whole files.
    show_progress : bool, optional
        Display a progress bar. Off by default.

    Returns
    -------
    dict
        Algorithm name to hex digest, for each requested.

    Raises
    ------
    ValueError
        If an algorithm is not one this supports.
    """
    path = Path(file_path)
    algorithms = list(algorithms)  # may be a one-shot iterator
    unknown = set(algorithms) - set(DIGESTS)

    if unknown:
        raise ValueError(
            f"Unknown digest(s): {', '.join(sorted(unknown))}. "
            + f"Pick from {', '.join(DIGESTS)}."
        )

    hashers = {name: DIGESTS[name]() for name in algorithms}

    def _consume(chunk, bar=None):
        for hasher in hashers.values():
            hasher.update(chunk)
        if bar is not None:
            bar.update(len(chunk))

    with path.open("rb") as f:
        if show_progress:
            with tqdm(
                total=path.stat().st_size,
                unit="B",
                unit_scale=True,
                desc=f"hashing {path.name}",
            ) as bar:
                for chunk in iter(lambda: f.read(chunk_size), b""):
                    _consume(chunk, bar)
        else:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                _consume(chunk)

    return {name: hasher.hexdigest() for name, hasher in hashers.items()}


def sha256_file(
    file_path: Union[str, Path],
    chunk_size: int = SHA256_CHUNK_SIZE,
    show_progress: bool = False,
) -> str:
    """Return the SHA-256 hex digest of a file's raw bytes.

    A wrapper over `digest_file`. Callers wanting both digests should use that
    directly rather than reading the file twice.

    Parameters
    ----------
    file_path : Union[str, Path]
        Path to any file. Not NWB-specific.
    chunk_size : int, optional
        Bytes read per iteration.
    show_progress : bool, optional
        Display a progress bar.

    Returns
    -------
    str
        64-character lowercase hex digest.
    """
    return digest_file(file_path, ("sha256",), chunk_size, show_progress)[
        "sha256"
    ]


class DirectoryHasher:
    def __init__(
        self,
        directory_path: Union[str, Path],
        batch_size: int = DEFAULT_BATCH_SIZE,
        keep_obj_hash: bool = False,
        verbose: bool = False,
    ):
        """Generate a hash of the contents of a directory, recursively.

        Searches though all files in the directory and subdirectories, hashing
        the contents of files. nwb files are hashed with the NwbfileHasher
        class. JSON files are hashed by encoding the contents, ignoring
        specific keys, like 'version'. All other files are hashed by reading
        the file in chunks.

        If the contents of a json file is otherwise the same, but the 'version'
        value is different, we assume that the dependency change had no effect
        on the data and ignore the difference.

        Parameters
        ----------
        directory_path : str
            Path to the directory to hash.
        batch_size : int, optional
            Limit of data to hash for large files, by default 4095.
        keep_obj_hash : bool, optional
            Default false. If true, keep cache the hash of each file.
        verbose : bool, optional
            Display progress bar, by default False.
        """
        self.dir_path = Path(directory_path)
        if not self.dir_path.exists():
            raise FileNotFoundError(f"Dir does not exist: {self.dir_path}")
        if not self.dir_path.is_dir():
            raise NotADirectoryError(f"Path is not a dir: {self.dir_path}")

        self.batch_size = int(batch_size)
        self.keep_obj_hash = bool(keep_obj_hash)
        self.cache = {}
        self.verbose = bool(verbose)
        self.hashed = md5("".encode())
        self.hash = self.compute_hash()

    def compute_hash(self) -> str:
        """Hashes the contents of the directory, recursively."""
        all_files = [f for f in sorted(self.dir_path.rglob("*")) if f.is_file()]

        for file_path in all_files:
            if file_path.suffix == ".nwb":
                this_hash = NwbfileHasher(
                    file_path, batch_size=self.batch_size
                ).hash.encode()
            elif file_path.suffix in [".json", ".jsonl"]:
                this_hash = self.json_encode(file_path)
            elif file_path.suffix in [".npy", ".npz"]:
                this_hash = self.npy_encode(file_path)
            else:
                this_hash = self.chunk_encode(file_path)

            self.hashed.update(this_hash)

            # update with the rel path to for same file in diff dirs
            rel_path = str(file_path.relative_to(self.dir_path))
            self.hashed.update(rel_path.encode())

            if self.keep_obj_hash:
                self.cache[rel_path] = this_hash

        return self.hashed.hexdigest()  # Return the hex digest of the hash

    def npy_encode(self, file_path: Path) -> str:
        """Encode the contents of a numpy file for hashing."""
        data = np.load(file_path, allow_pickle=True).tobytes()
        return md5(data).hexdigest().encode()

    def chunk_encode(self, file_path: Path) -> str:
        """Encode the contents of a file in chunks for hashing."""
        this_hash = md5("".encode())
        with file_path.open("rb") as f:
            while chunk := f.read(self.batch_size):
                this_hash.update(chunk)
        return this_hash.hexdigest().encode()

    def json_encode(self, file_path: Path) -> str:
        """Encode the contents of a json file for hashing.

        Ignores the predetermined keys in the IGNORED_KEYS list.
        """
        with file_path.open("r") as f:
            file_data = json.load(f, object_hook=self.pop_version)

        return json.dumps(file_data, sort_keys=True).encode()

    def pop_version(self, data: Union[dict, list]) -> Union[dict, list]:
        """Recursively remove banned keys from any nested dicts/lists."""
        if isinstance(data, dict):
            return {
                k: self.pop_version(v)
                for k, v in data.items()
                if k not in IGNORED_KEYS
            }
        elif isinstance(data, list):
            return [self.pop_version(item) for item in data]
        else:
            return data


def _require_h5py_v3():
    """Raise EnvironmentError if h5py < 3.

    Non-legacy hashing relies on _normalize_h5str to produce version-stable
    hashes. That normalization is only necessary (and meaningful) with h5py 3+,
    which changed variable-length string attributes from str to bytes. Running
    non-legacy hashing under h5py 2.x would produce a different hash for the
    same file.
    """
    major = int(h5py.__version__.split(".")[0])
    if major < 3:
        raise EnvironmentError(
            f"Non-legacy hashing requires h5py >= 3.0 (found {h5py.__version__}). "
            "Update h5py to use the new hashing mode."
        )


class NwbfileHasher:
    def __init__(
        self,
        path: Union[str, Path],
        batch_size: int = DEFAULT_BATCH_SIZE,
        precision_lookup: Union[int, Dict[str, int]] = PRECISION_LOOKUP,
        keep_obj_hash: bool = False,
        keep_file_open: bool = False,
        object_ids: bool = False,
        max_dataset_bytes: Optional[int] = None,
        verbose: bool = False,
        legacy_mode: bool = False,
    ):
        """Hashes the contents of an NWB file.

        Iterates through all objects in the NWB file, hashing the names, attrs,
        and data of each object. Ignores NWB specifications, and only considers
        NWB version.

        Uses a batch size to limit the amount of data hashed at once for large
        datasets. Rounds data to n decimal places for specific dataset names,
        as provided in the data_rounding dict.

        Version numbers stored in '/general/source_script' are ignored.

        Keeps each object hash as a dictionary, if keep_obj_hash is True. This
        is useful for debugging, but not recommended for large files.

        Parameters
        ----------
        path : Union[str, Path]
            Path to the NWB file.
        batch_size  : int, optional
            Limit of data to hash for large datasets, by default 4095.
        precision_lookup : Union[int, Dict[str, int]], optional
            For dict, round data to n decimal places for specific datasets
            ({dataset_name: n}). If int, round all datasets to this precision.
            Default is to round ProcessedElectricalSeries to 4 significant
            digits via np.round(chunk, n).
        keep_obj_hash : bool, optional
            Keep the hash of each object in the NWB file, by default False.
        verbose : bool, optional
            Display progress bar, by default False.
        legacy_mode : bool, optional
            If True, reproduce the pre-fix behavior where Dataset content is
            not incorporated into the hash (only object names and attribute
            keys/values are hashed; Dataset shape/dtype and data are excluded).
            Use only for comparing regenerated files against hashes computed
            before the bug fix. Default False.
        object_ids : bool, optional
            Also build `obj_ids`, mapping each NWB `object_id` to its h5 path
            and a digest covering that object *and everything under it*, so a
            container's digest changes when its datasets do. Lets a caller ask
            "did the objects this table read change?" without re-parsing.
            Implies `keep_obj_hash`. Default False, and additive: `hash` is
            byte-for-byte unchanged either way.
        max_dataset_bytes : int, optional
            Hash at most this many bytes of any one dataset: a head and a
            tail of that combined size, with shape and dtype as always.
            Default None, hashing every dataset whole. `hash` is None for a
            file that had any dataset bounded, since it is then not the file's
            hash; `obj_ids` and `id_set_digest` are unaffected.

        Notes
        -----
        `obj_ids` inherits this hasher's blind spots, and is only as good as
        the digests it aggregates: root-level attributes are not hashed, and
        datasets named `version` or `source_script` have their contents
        skipped anywhere in the file. A change confined to those is invisible
        here, as it is to `hash`.

        `max_dataset_bytes` adds one more: an edit inside a bounded dataset
        that preserves its shape and falls between the head and the tail.
        `bounded` names those datasets.
        """
        if not legacy_mode:
            _require_h5py_v3()

        self.path = Path(path)
        self.file = h5py.File(path, "r")
        atexit.register(self.cleanup)
        self.legacy_mode = legacy_mode

        if precision_lookup is None:
            precision_lookup = PRECISION_LOOKUP
        if isinstance(precision_lookup, int):  # same precision for all datasets
            precision_lookup = {k: precision_lookup for k in PRECISION_LOOKUP}

        self.precision = precision_lookup
        self.batch_size = batch_size
        self.verbose = verbose
        # The index is built from self.objs, so it needs the cache kept.
        self.keep_obj_hash = keep_obj_hash or object_ids
        self.object_ids = object_ids
        self.max_dataset_bytes = max_dataset_bytes
        self.bounded = []  # datasets `_spans` read only part of
        self.objs = {}
        self.obj_ids = {}
        self.hashed = md5("".encode())

        digest = self.compute_hash()
        # `hash` is stored provenance elsewhere, so a partial read must not
        # pass as it. None rather than a flag the caller can forget to check.
        self.hash = None if self.bounded else digest

        if object_ids:  # before cleanup: reading attrs needs the open file
            # Links first: they add objects the traversal cannot reach, and
            # the index below reads whatever `self.objs` holds.
            self._index_external_links()
            self._index_object_ids()

        if not keep_file_open:
            self.cleanup()
            atexit.unregister(self.cleanup)

    def _index_external_links(self) -> None:
        """Add externally-linked objects to the index, keyed on the target.

        Needed because `visititems` follows hard links only, and in an NWB copy
        the bulk of the data is an external link into the raw file.

        The digest is the target's *identity*, meaning file, path, size and
        mtime, rather than its contents, which would mean hashing a file ~20x
        the copy on every plan. So an edit preserving size and mtime exactly
        goes unseen.

        Writes `self.objs` only, never `self.hashed`: the file-level hash is
        stored provenance and must stay byte-identical.
        """
        found = {}

        def walk(group, prefix=""):
            for key in group.keys():
                name = f"{prefix}/{key}".lstrip("/")
                try:
                    link = group.get(key, getlink=True)
                except (KeyError, OSError):  # pragma: no cover - unreadable
                    continue

                if isinstance(link, h5py.ExternalLink):
                    found[name] = link
                    continue
                if isinstance(link, h5py.SoftLink):
                    continue  # a soft link's target is in this file already

                try:
                    item = group.get(key)
                except (KeyError, OSError):  # pragma: no cover
                    continue
                if isinstance(item, h5py.Group):
                    walk(item, name)

        walk(self.file)

        for name, link in found.items():
            digest = md5(f"{link.filename}::{link.path}".encode())

            target = Path(self.file.filename).parent / link.filename
            try:
                stat = target.stat()
                digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
            except OSError:
                # The target is gone. Say so in the digest rather than hashing
                # as though nothing were wrong: a vanished link is a change.
                digest.update(b"target-missing")

            try:  # the dereferenced object, for its object_id attribute
                obj = self.file[name]
            except (KeyError, OSError):
                continue  # target unreachable: nothing to key an id on

            link_digest = digest.hexdigest()
            self.objs[name] = (obj, link_digest)

            # And everything beneath it. A table rarely reads the linked
            # container itself: `SensorData` records the id of a series
            # *inside* `processing/analog`, so indexing only the link left it
            # unable to notice the raw file moving. The link's identity applies
            # to the whole subtree. If that file changed, all of it is
            # suspect. Deliberately coarse: any change to the target
            # invalidates every reader of it, which over-invalidates rather
            # than under-invalidates.
            if isinstance(obj, h5py.Group):
                for path, child in self._walk_linked(obj, name):
                    self.objs[path] = (
                        child,
                        md5(f"{link_digest}:{path}".encode()).hexdigest(),
                    )

    def _walk_linked(self, group, prefix: str):
        """Yield `(path, object)` for everything under a dereferenced link.

        h5py will read through an external link, so the target's own structure
        is reachable. It is only `visititems` on the *source* file that will
        not follow it.

        Parameters
        ----------
        group : h5py.Group
            The dereferenced link target.
        prefix : str
            Path of the link in the source file, so indexed paths read as
            though the objects lived there.

        Yields
        ------
        tuple of (str, h5py object)
        """
        for key in group.keys():
            path = f"{prefix}/{key}"
            try:
                child = group.get(key)
            except (KeyError, OSError):  # pragma: no cover - unreadable
                continue
            if child is None:
                continue

            yield path, child

            if isinstance(child, h5py.Group):
                yield from self._walk_linked(child, path)

    def _index_object_ids(self) -> None:
        """Map each NWB object_id to its h5 path and a subtree digest.

        A table records the `object_id` of what it read, such as a Position
        container or an ElectricalSeries. Asking whether that object changed
        means asking about the object *and its contents*, so each digest here
        folds in every path beneath it. The per-object digests themselves are
        whatever `compute_hash` already computed; this only aggregates them.
        """
        # Sorted once, so each subtree scan walks a contiguous run rather
        # than re-filtering every path per object.
        paths = sorted(self.objs)

        # One object can be reachable by several paths: NWB soft-links a
        # device into the series that uses it, and h5py hands back the
        # dereferenced object at both. Collect the candidates first, then
        # pick where each object *lives*. See _canonical_path.
        candidates: Dict[str, list] = {}
        for path in paths:
            obj, _ = self.objs[path]
            attrs = getattr(obj, "attrs", None)
            if attrs is None or "object_id" not in attrs:
                continue

            object_id = self._normalize_h5str(attrs["object_id"])
            if isinstance(object_id, bytes):  # h5py<3 returns bytes
                object_id = object_id.decode()
            candidates.setdefault(str(object_id), []).append(path)

        for object_id, found in candidates.items():
            path = self._canonical_path(found)

            subtree = md5(str(self.objs[path][1]).encode())
            prefix = f"{path}/" if path != "/" else "/"
            for other in paths:
                if other.startswith(prefix) and other != path:
                    subtree.update(other.encode())
                    subtree.update(str(self.objs[other][1]).encode())

            self.obj_ids[object_id] = (path, subtree.hexdigest())

        claimed = {path for found in candidates.values() for path in found}
        self._index_root_object(paths, claimed)

    def _index_root_object(self, paths: list, claimed: set) -> None:
        """Index the root NWBFile object over the metadata it alone owns.

        The traversal visits the root's members, never the root, so without
        this every table reading file metadata looks reusable however that
        metadata is edited. Scoped to paths no deeper object claims, so an edit
        inside a container is not also an edit to the file's metadata.

        Parameters
        ----------
        paths : list of str
            Every hashed path, sorted, so the digest is order-independent.
        claimed : set of str
            Paths reaching an object with its own `object_id`, including soft
            links: that object's own entry already answers for them.
        """
        attrs = getattr(self.file, "attrs", None)
        if attrs is None or "object_id" not in attrs:
            return

        object_id = self._normalize_h5str(attrs["object_id"])
        if isinstance(object_id, bytes):  # h5py<3 returns bytes
            object_id = object_id.decode()

        owned = tuple(f"{path}/" for path in claimed)
        rolled = md5("".encode())
        for path in paths:
            if path in claimed or path.startswith(owned):
                continue
            rolled.update(path.encode())
            rolled.update(str(self.objs[path][1]).encode())

        self.obj_ids[str(object_id)] = ("/", rolled.hexdigest())

    def _canonical_path(self, paths: list) -> str:
        """Return where an object lives, given every path reaching it.

        A soft link's location holds none of the object's children, so a
        digest rolled up there would cover the object's own attributes and
        nothing beneath it, so a probe would hash the same however its shanks
        changed. Prefer the hard link, which is the object's real home.

        Parameters
        ----------
        paths : list of str
            Every indexed h5 path resolving to one object.

        Returns
        -------
        str
            The path to roll the subtree digest up from. Ties break on depth
            then name, so the choice does not depend on iteration order.
        """
        if len(paths) == 1:
            return paths[0]

        def rank(path):
            try:
                is_link = isinstance(
                    self.file.get(path, getlink=True), h5py.SoftLink
                )
            except Exception:  # unreadable: treat as a link, prefer the other
                is_link = True
            return (is_link, path.count("/"), path)

        return min(paths, key=rank)

    def digest_for(self, object_id: str) -> Optional[str]:
        """Return the subtree digest for one NWB object_id, or None.

        Parameters
        ----------
        object_id : str
            An NWB object id, as recorded in a plan's read-set.

        Returns
        -------
        str or None
            None if the file holds no such object. For a read-set that means
            the object is gone, and whatever read it must re-run.
        """
        found = self.obj_ids.get(str(object_id))
        return found[1] if found else None

    @property
    def id_set_digest(self) -> Optional[str]:
        """Return one digest over the *set* of object ids this file holds.

        Ids only, never contents: this answers whether an object appeared or
        vanished, which no per-object digest can.

        Returns
        -------
        str or None
            None when no object index was built, which reads as "unknown"
            and never as "unchanged".
        """
        if not self.object_ids:
            return None
        return md5("".join(sorted(self.obj_ids)).encode()).hexdigest()

    def read_set_digest(self, object_ids) -> str:
        """Return one digest over the objects a table read.

        Order-independent and absence-sensitive: an object that has vanished
        contributes its id and a `missing` marker, so it does not silently
        hash the same as one that is unchanged.

        Parameters
        ----------
        object_ids : iterable of str
            The read-set, e.g. a `TablePlan.reads`.

        Returns
        -------
        str
            A digest to compare against the one stored with a cached plan.
        """
        rolled = md5("".encode())
        for object_id in sorted(set(str(o) for o in object_ids)):
            rolled.update(object_id.encode())
            rolled.update((self.digest_for(object_id) or "missing").encode())
        return rolled.hexdigest()

    def cleanup(self):
        self.file.close()

    def collect_names(self, file):
        """Collects all object names in the file."""

        def collect_items(name, obj):
            if "specifications" in name:
                return  # Ignore specifications, because we hash namespaces
            items_to_process.append((name, obj))

        items_to_process = []
        file.visititems(collect_items)
        items_to_process.sort(key=lambda x: x[0])

        return items_to_process

    @staticmethod
    def _normalize_h5str(value: Any) -> Any:
        """Decode h5py bytes to str for cross-version hash stability.

        h5py 2.x returns str for variable-length strings; h5py 3.x returns
        bytes. Without normalization, ``str(b'x')`` = ``"b'x'"`` (with the b
        prefix), which differs from ``str('x')`` = ``"x"``, producing
        different hashes for the same logical value.

        Only called when ``legacy_mode=False``; legacy mode preserves the
        original bytes-as-repr behavior so stored hashes remain reproducible.
        """
        if isinstance(value, (bytes, np.bytes_)):
            return value.decode("utf-8", errors="replace")
        if isinstance(value, np.ndarray) and value.dtype.kind == "O":
            return np.array(
                [
                    (
                        v.decode("utf-8", errors="replace")
                        if isinstance(v, (bytes, np.bytes_))
                        else v
                    )
                    for v in value.flat
                ]
            ).reshape(value.shape)
        return value

    def serialize_attr_value(self, value: Any):
        """Serializes an attribute value into bytes for hashing.

        Setting all numpy array types to string avoids false positives.

        Parameters
        ----------
        value : Any
            Attribute value.

        Returns
        -------
        bytes
            Serialized bytes of the attribute value.
        """
        if isinstance(value, np.ndarray):
            if not self.legacy_mode and np.issubdtype(value.dtype, np.number):
                return bytes(self._numeric_array_bytes(value))
            return value.astype(str).tobytes()
        elif isinstance(value, (str, int, float)):
            return str(value).encode()
        elif isinstance(value, np.generic):
            return str(value).encode()
        return repr(value).encode()  # For other, use repr

    def is_roundable(self, data) -> bool:
        """Check if data is roundable."""
        if isinstance(data, np.ndarray):
            return np.issubdtype(data.dtype, np.number)
        return isinstance(data, (float, int, np.number))

    @staticmethod
    def _numeric_array_bytes(data: np.ndarray) -> memoryview:
        """Return raw little-endian bytes of a numeric array.

        ~1000x faster than astype(str).tobytes(). Only valid for numeric
        dtypes; object/string arrays must go through serialize_attr_value.
        """
        arr = np.ascontiguousarray(
            data.astype(data.dtype.newbyteorder("<"), copy=False)
        )
        return memoryview(arr).cast("B")

    def hash_dataset(self, dataset: h5py.Dataset):
        if dataset.name.split("/")[-1] in IGNORED_KEYS:
            return

        this_hash = md5(self.hash_shape_dtype(dataset))

        if dataset.shape == ():
            raw = self._normalize_h5str(dataset[()])
            this_hash.update(self.serialize_attr_value(str(raw)))
            return this_hash.hexdigest()

        dataset_name = dataset.parent.name.split("/")[-1]
        precision = self.precision.get(dataset_name, None)

        # Hoist dtype check: dataset.dtype is constant across chunks.
        is_numeric = np.issubdtype(dataset.dtype, np.number)

        for start, stop in self._spans(dataset):
            while start < stop:
                end = min(start + self.batch_size, stop)
                data = self._normalize_h5str(dataset[start:end])
                start = end

                if precision and is_numeric:
                    data = np.round(data, precision)
                if is_numeric:
                    this_hash.update(self._numeric_array_bytes(data))
                else:
                    this_hash.update(self.serialize_attr_value(data))

        return this_hash.hexdigest()

    def _spans(self, dataset: h5py.Dataset):
        """Return the row ranges of a dataset to hash, as `[(start, stop)]`.

        The whole dataset unless `max_dataset_bytes` is set and this one
        exceeds it, in which case a head and a tail of that combined size.
        Never fewer than one row from each end, so a dataset whose single row
        is larger than the cap still contributes its contents.

        Parameters
        ----------
        dataset : h5py.Dataset
            A dataset with at least one dimension.

        Returns
        -------
        list of tuple of int
        """
        size = dataset.shape[0]

        if self.max_dataset_bytes is None:
            return [(0, size)]

        row_bytes = dataset.dtype.itemsize * int(
            np.prod(dataset.shape[1:], dtype=np.int64)
        )
        limit = max(2, self.max_dataset_bytes // max(1, row_bytes))

        if size <= limit:
            return [(0, size)]

        self.bounded.append(dataset.name)
        half = limit // 2
        return [(0, half), (size - half, size)]

    def hash_shape_dtype(self, obj: Union[h5py.Dataset, np.ndarray]) -> str:
        if not hasattr(obj, "shape") or not hasattr(obj, "dtype"):
            return "".encode()
        return str(obj.shape).encode() + str(obj.dtype).encode()

    @cached_property
    def namespaces(self) -> dict:
        """Encoded string of all NWB namespace specs."""
        return get_file_namespaces(self.path)

    @cached_property
    def namespaces_str(self) -> str:
        """String representation of all NWB namespace specs."""
        return json.dumps(self.namespaces, sort_keys=True).encode()

    def add_to_cache(self, name: str, obj: Any, digest: str = None):
        """Add object to the cache.

        Centralizes conditional logic for adding objects to the cache.
        """
        if self.keep_obj_hash:
            self.objs[name] = (obj, digest)

    def compute_hash(self) -> str:
        """Hashes the NWB file contents."""
        self.hashed.update(self.namespaces_str)

        self.add_to_cache("namespaces", self.namespaces, None)

        for name, obj in tqdm(
            self.collect_names(self.file),
            desc=self.file.filename.split("/")[-1].split(".")[0],
            disable=not self.verbose,
        ):
            this_hash = md5(name.encode())

            for attr_key in sorted(obj.attrs):
                if attr_key in IGNORED_KEYS:
                    continue
                attr_value = obj.attrs[attr_key]
                if not self.legacy_mode:
                    attr_value = self._normalize_h5str(attr_value)
                this_hash.update(self.hash_shape_dtype(attr_value))
                this_hash.update(attr_key.encode())
                this_hash.update(self.serialize_attr_value(attr_value))

            if isinstance(obj, h5py.Dataset):
                if not self.legacy_mode:
                    dataset_hash = self.hash_dataset(obj)
                    if dataset_hash is not None:
                        this_hash.update(dataset_hash.encode())
            elif isinstance(obj, h5py.SoftLink):
                this_hash.update(obj.path.encode())
            elif isinstance(obj, h5py.Group):
                for k, v in obj.items():
                    this_hash.update(k.encode())
                    obj_value = self.serialize_attr_value(v)
                    this_hash.update(obj_value)
                    # `{k}`, not a literal "k": every child of a group
                    # otherwise collapses onto one overwritten cache key.
                    # Cache-only: `hashed` is updated from `k` and
                    # `obj_value` above, so stored hashes are unaffected.
                    self.add_to_cache(
                        f"{name}/{k}", v, md5(obj_value).hexdigest()
                    )
            else:
                raise TypeError(
                    f"Unknown object type: {type(obj)}\n"
                    + "Please report this an issue on GitHub."
                )

            this_digest = this_hash.hexdigest()
            self.hashed.update(this_digest.encode())
            self.add_to_cache(name, obj, this_digest)

        return self.hashed.hexdigest()
