import re
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from inspect import getmodule
from pprint import pprint
from time import time
from typing import List, Union

import datajoint as dj
import numpy as np
from datajoint.condition import extract_column_names, make_condition
from datajoint.errors import DataJointError
from datajoint.preview import repr_html
from datajoint.utils import (
    from_camel_case,
    get_master,
    to_camel_case,
    user_choice,
)
from IPython.core.display import HTML

from spyglass.utils.logging import logger
from spyglass.utils.mixins.base import BaseMixin
from spyglass.utils.mixins.export import ExportMixin

RESERVED_PRIMARY_KEY = "merge_id"
RESERVED_SECONDARY_KEY = "source"
RESERVED_SK_LENGTH = 32

# True while a master-only read is in progress. Re-entrancy guard for
# DataJoint's own refetch of a projection; see Merge.fetch
MASTER_FETCH_FLAG = ContextVar("MASTER_FETCH_FLAG", default=False)


@contextmanager
def _master_fetch():
    """Mark the enclosed read as master-only."""
    token = MASTER_FETCH_FLAG.set(True)
    try:
        yield
    finally:
        MASTER_FETCH_FLAG.reset(token)


MERGE_DEFINITION = (
    f"\n    {RESERVED_PRIMARY_KEY}: uuid\n    ---\n"
    + f"    {RESERVED_SECONDARY_KEY}: varchar({RESERVED_SK_LENGTH})\n    "
)


def is_merge_table(table):
    """Return True if table fields exactly match Merge table."""

    def trim_def(definition):  # ignore full-line comments
        no_comment = re.sub(r"^\s*#.*\n", "\n", definition, flags=re.MULTILINE)
        no_blanks = re.sub(r"\n\s*\n", "\n", no_comment.strip())
        return no_blanks.replace(" ", "")

    if isinstance(table, str):
        table = dj.FreeTable(dj.conn(), table)
    if not isinstance(table, dj.Table):
        return False
    if get_master(table.full_table_name):
        return False  # Part tables are not merge tables
    if not table.is_declared:
        if tbl_def := getattr(table, "definition", None):
            return trim_def(MERGE_DEFINITION) == trim_def(tbl_def)
        logger.warning(
            f"Cannot determine merge table status for {table.table_name}"
        )
        return True
    return table.primary_key == [
        RESERVED_PRIMARY_KEY
    ] and table.heading.secondary_attributes == [RESERVED_SECONDARY_KEY]


class Merge(ExportMixin, dj.Manual):
    """Mixin for Merge tables: master table with one part per upstream pipeline.

    Preferred usage (instance methods on a restricted table)::

        result = MergeTable & {"nwb_file_name": "session.nwb"}
        result.fetch("lfp_sampling_rate")   # walks parts automatically
        result.get_part_table()             # Merge Part table for restriction
        result.get_parent_table()           # upstream source table
        result.view()                       # print merged union
        result.delete()                     # delete master + part entries
        result.delete_upstream(dry_run=True)# delete upstream source rows

    The ``&`` operator resolves part-table fields automatically: both dict
    restrictions (``{"nwb_file_name": "session.nwb"}``) and string
    restrictions (``'nwb_file_name LIKE "mini%"'``) that reference part-table
    field names are resolved to matching ``merge_id`` sets before the master
    is restricted.

    Use ``super_restrict()`` / ``super_fetch()`` to bypass part-resolution and
    operate on the master table directly.

    Deprecated class methods (``merge_X``) still work but emit a warning and
    will be removed in Spyglass 0.7.0. See the migration table in the
    Merge Tables documentation.
    """

    def __init__(self):
        super().__init__()
        self._reserved_pk = RESERVED_PRIMARY_KEY
        self._reserved_sk = RESERVED_SECONDARY_KEY
        if not self.is_declared:
            if not is_merge_table(self):  # Check definition
                self._warn_msg(
                    "Merge table with non-default definition\n"
                    + f"Expected:\n{MERGE_DEFINITION.strip()}\n"
                    + f"Actual  :\n{self.definition.strip()}"
                )
            for part in self.parts(as_objects=True):
                if part.primary_key != self.primary_key:
                    self._warn_msg(  # PK is only 'merge_id' in parts, no others
                        f"Unexpected primary key in {part.table_name}"
                        + f"\n\tExpected: {self.primary_key}"
                        + f"\n\tActual  : {part.primary_key}"
                    )

        self._source_class_dict = {}

    # ----------------------- Part-field restriction helpers ------------------

    _MASTER_ONLY_ATTRS = frozenset(
        [RESERVED_PRIMARY_KEY, RESERVED_SECONDARY_KEY]
    )
    _DJ_SPECIAL_ATTRS = frozenset(["KEY"])

    # Set per class on first use by _heading_field_sets, which fills both:
    # (all heading fields, part-only fields), and a CamelCase part name to
    # its column names. Headings do not change at run time.
    _heading_fields = None
    _part_heading_names = None

    def _has_non_master_fields(self, restriction) -> bool:
        """True if restriction dict contains keys absent from master heading."""
        if not isinstance(restriction, dict):
            return False
        return any(k not in self.heading.names for k in restriction)

    # Composite restriction wrappers whose elements should be checked
    # recursively for part-only fields, mirroring how DataJoint's own
    # ``make_condition`` recurses through them (see datajoint/condition.py).
    _COMPOSITE_RESTRICTION_TYPES = (list, tuple, set)

    def _restriction_has_part_field(self, restriction) -> bool:
        """True if any leaf of a (possibly composite) restriction is part-only.

        Recurses through ``Not``, ``AndList``, and plain sequences (the
        ``list``/``tuple``/``set`` OrList convention), so a composite
        restriction resolves through the parts like a bare dict or string.
        """
        if isinstance(restriction, dj.condition.Not):
            return self._restriction_has_part_field(restriction.restriction)
        if isinstance(restriction, dict):
            return self._has_non_master_fields(restriction)
        if isinstance(restriction, str):
            return self._string_has_part_field(restriction)
        if isinstance(
            restriction,
            (dj.condition.AndList, *self._COMPOSITE_RESTRICTION_TYPES),
        ):
            return any(
                self._restriction_has_part_field(item) for item in restriction
            )
        return False

    @classmethod
    def _restriction_for_part(cls, restriction, part, lenient=False):
        """Rewrite a restriction so each leaf applies to one part table.

        A dict or string naming a column the part lacks, or a ``source``
        naming a different part, becomes ``False``. A ``Not`` over a
        part-only column therefore gives the set complement: parts lacking
        that column contribute all of their rows.

        Parameters
        ----------
        restriction : dict, str, list, AndList, Not, or QueryExpression
            Restriction to rewrite. Dict and string leaves are rewritten;
            others pass through so DataJoint applies them unchanged.
        part : dj.Table
            Part table to rewrite the restriction for.
        lenient : bool
            Default False. When True, a dict naming a column the part lacks
            keeps only the shared columns, as DataJoint does. Set from
            ``add_invalid_restrict`` for callers that restrict parts by a
            fetched row, such as ``fetch_nwb``.

        Returns
        -------
        dict, bool, str, list, AndList, Not, or QueryExpression
            The restriction as it applies to ``part``.
        """
        return cls._restriction_for_names(
            restriction,
            names=set(part.heading.names),
            source_name=cls._part_name(part),
            lenient=lenient,
        )

    @classmethod
    def _restriction_for_names(
        cls, restriction, names, source_name, lenient=False
    ):
        """Rewrite a restriction for one heading, by column name.

        Parameters
        ----------
        restriction : dict, str, list, AndList, Not, or QueryExpression
            Restriction to rewrite. Dict and string leaves are rewritten to
            ``False`` when they name a column the target lacks; others pass
            through for DataJoint to apply unchanged.
        names : set of str
            Column names the target has.
        source_name : str
            CamelCase part name a ``source`` value is matched against.
        lenient : bool
            Default False. See ``_restriction_for_part``.

        Returns
        -------
        dict, bool, str, list, AndList, Not, or QueryExpression
            The restriction as it applies to that heading.
        """
        recurse = partial(
            cls._restriction_for_names,
            names=names,
            source_name=source_name,
            lenient=lenient,
        )
        if isinstance(restriction, dj.condition.Not):
            return dj.Not(recurse(restriction.restriction))
        if isinstance(restriction, dict):
            restriction = dict(restriction)  # copy: don't mutate caller's dict
            source = restriction.pop(RESERVED_SECONDARY_KEY, None)
            if source is not None and source != source_name:
                return False
            if not set(restriction) <= names:
                if not lenient:
                    return False
                restriction = {  # as DataJoint does: keep the shared columns
                    k: v for k, v in restriction.items() if k in names
                }
            return restriction or True
        if isinstance(restriction, str) and not lenient:
            columns = {c.lower() for c in extract_column_names(restriction)}
            lowered = {n.lower() for n in names}
            return restriction if columns <= lowered else False
        if isinstance(restriction, dj.condition.AndList):  # before list check
            return dj.AndList(recurse(item) for item in restriction)
        if isinstance(restriction, cls._COMPOSITE_RESTRICTION_TYPES):
            return [recurse(item) for item in restriction]
        return restriction

    def _drop_unknown_dict_fields(self, restriction):
        """Drop dict keys unknown to every heading, as DataJoint does.

        Spyglass code routinely restricts by a full upstream ``key`` carrying
        fields no merge heading has, e.g. ``PoseGroup.fetch_pose_datasets``
        passing ``{"pose_group_name": ..., "merge_id": ...}``. DataJoint
        ignores such keys, so they are dropped here rather than rejected.

        Mirrors ``_restriction_has_part_field``'s traversal so composite
        restrictions (list/AndList/Not) are rewritten the same way.

        Parameters
        ----------
        restriction : dict, str, list, AndList, Not, or QueryExpression
            Restriction to rewrite. Only dict leaves are rewritten.

        Returns
        -------
        dict, str, list, AndList, Not, or QueryExpression
            The restriction with unknown dict keys removed.

        Raises
        ------
        DataJointError
            If a non-empty dict leaf has no known key at all, which DataJoint
            answers with the whole table.
        """
        if isinstance(restriction, dj.condition.Not):
            return dj.Not(
                self._drop_unknown_dict_fields(restriction.restriction)
            )
        if isinstance(restriction, dict):
            known = self._get_all_heading_fields()
            kept = {k: v for k, v in restriction.items() if k in known}
            if restriction and not kept:
                raise DataJointError(
                    f"No field of {restriction!r} is an attribute of the "
                    "merge master or any part table."
                )
            return kept
        if isinstance(restriction, dj.condition.AndList):  # before list check
            return dj.AndList(
                self._drop_unknown_dict_fields(item) for item in restriction
            )
        if isinstance(restriction, self._COMPOSITE_RESTRICTION_TYPES):
            return [
                self._drop_unknown_dict_fields(item) for item in restriction
            ]
        return restriction

    def _resolve_restriction_to_merge_ids(self, restriction) -> list:
        """Return merge_ids matching a part-table-field restriction.

        A list of ids, not a subquery: MySQL error 1093 forbids a DELETE
        whose WHERE subquery names the table being deleted from.
        """
        parts = self._merge_restrict_parts(
            restriction=restriction,
            as_objects=True,
            return_empties=False,
            add_invalid_restrict=False,
        )
        return [
            mid
            for part in parts
            for mid in part.fetch(RESERVED_PRIMARY_KEY, as_dict=False).tolist()
        ]

    def _heading_field_sets(self) -> tuple:
        """Heading field names for this merge table, read once per class.

        Every ``&`` consults these, and ``parts(as_objects=True)`` builds a
        fresh FreeTable per part, each costing three SHOW statements. Table
        headings do not change at run time, so the sets are cached on the
        class that owns them.

        Returns
        -------
        tuple of frozenset
            Names known to the master or any part, and names absent from the
            master heading.
        """
        cls = self.__class__
        # Read from this class's own __dict__, not by attribute lookup: a
        # merge table subclassing another must not inherit its fields.
        if (cached := cls.__dict__.get("_heading_fields")) is not None:
            return cached

        self._ensure_dependencies_loaded()
        # From a new instance: `self` can be a projection, with other columns
        master_names = frozenset(cls().heading.names)
        by_part = {
            self._part_name(part): frozenset(part.heading.names)
            for part in self.parts(as_objects=True)
        }
        part_names = (
            frozenset().union(*by_part.values()) if by_part else frozenset()
        )
        cls._part_heading_names = by_part
        cls._heading_fields = (
            master_names | part_names,
            part_names - master_names,
        )
        return cls._heading_fields

    def _part_field_names(self) -> dict:
        """CamelCase part name to its column names, read once per class.

        Returns
        -------
        dict of str to frozenset
            Column names each part table has.
        """
        self._heading_field_sets()  # fills this cache in the same pass
        return self.__class__.__dict__["_part_heading_names"]

    def _get_part_only_fields(self) -> frozenset:
        """Field names that exist in parts but not in the master heading."""
        return self._heading_field_sets()[1]

    def _get_all_heading_fields(self) -> frozenset:
        """Field names known to the master heading or any part heading."""
        return self._heading_field_sets()[0]

    def _string_has_part_field(self, restriction: str) -> bool:
        """True if a SQL string restriction references a part-table-only field.

        Column names come from DataJoint's ``extract_column_names``, the same
        parser it uses to populate ``restriction_attributes``. It drops quoted
        literals, reads backtick-quoted names, strips function names, and
        excludes SQL keywords, so ``x NOT IN (...)``, ``x BETWEEN a AND b``
        and ``lower(x) = 'y'`` all resolve to ``x``.

        Raises
        ------
        DataJointError
            If no extracted name belongs to the master or any part table.
            A name unknown alongside a known one is left to DataJoint, as
            unknown dict keys are. Also if no single part table has every
            known name, since each part receives the string whole.
        """
        fields = {f.lower() for f in extract_column_names(restriction)}
        if not fields:
            return False
        known = {f.lower() for f in self._get_all_heading_fields()}
        if not fields & known:
            raise DataJointError(
                f"No field of restriction {restriction!r} is an attribute of "
                "the merge master or any part table."
            )
        part_only = {f.lower() for f in self._get_part_only_fields()}
        if not fields & part_only:
            return False
        named = fields & known
        if not any(
            named <= {n.lower() for n in part.heading.names}
            for part in self.parts(as_objects=True)
        ):
            raise DataJointError(
                f"No part table has every column in {restriction!r}. A "
                "string restriction is applied to each part on its own. "
                "Split it, e.g. T & {'source': 'X'} & 'col = 1'."
            )
        return True

    def _resolve_top_restriction(self):
        """Express self's restriction on merge_id alone, for part resolution.

        Master-only fields such as ``source`` are resolved here, against the
        master, so part resolution receives merge_id and nothing else.
        ``limit``/``offset``/``order_by`` belong to the union
        ``_merge_fetch_impl`` builds, not here.

        Returns
        -------
        dj.expression.QueryExpression, list, or str
            A subquery on the master's primary key. Under ``dj.Top``, a list
            of merge_id keys, or "FALSE" when none match: MySQL rejects LIMIT
            inside an IN subquery.
        """
        key = self._merge_id_column()
        if key is None:
            raise DataJointError(
                f"This query has no {RESERVED_PRIMARY_KEY} column, so its "
                "rows cannot be found in the part tables."
            )
        master = self._master_only().proj(**{RESERVED_PRIMARY_KEY: key})
        if self._top is None:
            return master
        limited_ids = master.fetch(RESERVED_PRIMARY_KEY)
        return (
            [{RESERVED_PRIMARY_KEY: mid} for mid in limited_ids]
            if len(limited_ids)
            else "FALSE"
        )

    def _merge_id_column(self):
        """Name of the column that holds merge_id, or None if there is none.

        A projection can rename merge_id, or give its name to another column.
        """
        for attr in self.heading.attributes.values():
            source = attr.attribute_expression or f"`{attr.name}`"
            if source == f"`{RESERVED_PRIMARY_KEY}`":
                return attr.name
        return None

    def restrict(self, restriction, *args, **kwargs):
        """Resolve part-table fields before restricting master.

        Dict restrictions whose keys are absent from the master heading and
        string restrictions referencing part-table field names are resolved to
        matching ``merge_id`` sets before the master is restricted.
        ``dj.Top`` restrictions are delegated to DataJoint core unchanged.

        Parameters
        ----------
        restriction : dict, str, list, or dj.condition
            Restriction to apply. Part-table fields are resolved through parts;
            master-only fields (``merge_id``, ``source``) restrict directly.
        *args, **kwargs
            Forwarded to ``ExportMixin.restrict``.

        Returns
        -------
        Merge
            The merge table restricted to matching ``merge_id`` rows.

        Raises
        ------
        DataJointError
            If a string restriction references a field unknown to both the
            master and every part table, or if a dict restriction has no
            known field at all.

        Notes
        -----
        A part-field restriction resolves to merge_id values when ``&`` is
        evaluated, so a stored query is a snapshot. Re-apply the restriction
        to pick up rows inserted since.
        """
        if self._is_projection():  # its columns are not the parts' columns
            return super().restrict(restriction, *args, **kwargs)
        # Drop unknown dict keys before the part-field check, so a master-only
        # restriction carrying one still takes the master path
        restriction = self._drop_unknown_dict_fields(restriction)
        if self._restriction_has_part_field(restriction):
            merge_ids = self._resolve_restriction_to_merge_ids(restriction)
            restriction = (
                [{RESERVED_PRIMARY_KEY: mid} for mid in merge_ids]
                if merge_ids
                else "FALSE"
            )
        return super().restrict(restriction, *args, **kwargs)

    def _is_projection(self) -> bool:
        """True if ``proj`` renamed, dropped or added a master column.

        DataJoint's ``proj`` keeps this class. The merged union has the
        master's original columns, so such an instance is read and restricted
        as the plain projection of the master that it is.
        """
        master_names = (
            self._get_all_heading_fields() - self._get_part_only_fields()
        )
        return set(self.heading.names) != master_names

    def super_restrict(self, restriction):
        """Raw DataJoint restrict on master only, bypasses part resolution.

        Use when you intentionally want to restrict on master-only fields
        (``merge_id``, ``source``) without triggering part-table resolution.

        Parameters
        ----------
        restriction : dict, str, list, or dj.condition
            Restriction applied directly to the master heading. Part-table
            fields are silently ignored (raw DataJoint behavior).

        Returns
        -------
        Merge
            The merge master restricted without part resolution.
        """
        return super().restrict(restriction)

    def fetch(self, *attrs, log_export=True, **kwargs):
        """Fetch through the merged union unless the request is master-only.

        Overrides ExportMixin.fetch.  Use ``super_fetch()`` for a raw
        master-only fetch when part resolution is unwanted.

        The union carries ``source`` from the master and every part's
        columns, so master and part attributes can be requested together and
        ``limit``/``offset``/``order_by`` apply to the merged whole. A
        ``dj.Top`` restriction is materialised into a merge_id set first, so
        its row-count contract is preserved.

        Parameters
        ----------
        *attrs : str
            Attributes to fetch. A request consisting only of master-only
            attrs (``merge_id``, ``source``, ``KEY``) is served from the
            master directly.
        log_export : bool
            Default True. During export, log this fetch as an export event.
        **kwargs
            Forwarded to the underlying DataJoint ``fetch`` (e.g. ``as_dict``,
            ``format``, ``limit``, ``order_by``).

        Returns
        -------
        np.ndarray, list, or pd.DataFrame
            Merged part-table contents, with type determined by ``kwargs``.
            A request naming no attributes returns every part's columns, with
            NULL or 0 where a part lacks one. A request naming attributes
            returns only the rows of parts that have all of them.

        Raises
        ------
        DataJointError
            If no part table has every named attribute.
        """
        # Inside a master-only read, DataJoint re-enters here: given attrs,
        # its Fetch.__call__ projects the receiver and fetches that with no
        # attrs and format="array" (datajoint/fetch.py:206-217), and proj
        # keeps the receiver's class. Stay on the master for that inner call.
        if MASTER_FETCH_FLAG.get() and not attrs:
            return super().fetch(*attrs, log_export=log_export, **kwargs)

        # A projection is read as the master: the union has the columns from
        # before the projection
        if self._is_projection() or (
            attrs
            and all(
                a in self._MASTER_ONLY_ATTRS | self._DJ_SPECIAL_ATTRS
                for a in attrs
            )
        ):
            with _master_fetch():
                return super().fetch(*attrs, log_export=log_export, **kwargs)

        return self._merge_fetch_impl(
            *attrs,
            restriction=self._resolve_top_restriction(),
            log_export=log_export,
            **kwargs,
        )

    def fetch1(self, *attrs, log_export=True, **kwargs):
        """Fetch exactly one entry, walking parts like fetch().

        Follows DataJoint convention for the return shape.

        Parameters
        ----------
        *attrs : str
            Attributes to fetch. Master-only attrs bypass part-walking.
        log_export : bool
            Default True. During export, log this fetch as an export event.
        **kwargs
            Forwarded to ``fetch``. Output-shaping kwargs (``as_dict``,
            ``format``) are rejected; see Raises.

        Returns
        -------
        dict, scalar, or tuple
            A dict (no attrs), a scalar (one attr), or a tuple (multiple
            attrs).

        Raises
        ------
        DataJointError
            If the restricted table contains other than 1 row; if an
            output-shaping kwarg (``as_dict``, ``format``) is passed (use
            ``fetch()``); or if the requested attributes are absent from
            any part table.
        """
        if self._is_projection() or (
            attrs
            and all(
                a in self._MASTER_ONLY_ATTRS | self._DJ_SPECIAL_ATTRS
                for a in attrs
            )
        ):
            with _master_fetch():
                return super().fetch1(*attrs, log_export=log_export, **kwargs)

        incompatible = {"as_dict", "format"} & set(kwargs)
        if incompatible:
            raise DataJointError(
                f"Merge.fetch1 does not support {sorted(incompatible)}; it "
                "always returns a dict (no attrs), a scalar (one attr), or a "
                "tuple (multiple attrs). Use fetch() for other output formats."
            )

        n = len(self)
        if n != 1:
            raise DataJointError(
                f"fetch1 expected exactly 1 entry, but found {n}."
            )

        rows = self.fetch(*attrs, log_export=log_export, as_dict=True, **kwargs)
        if not rows:
            raise DataJointError(
                f"fetch1 matched {n} row(s) by count but could not retrieve "
                f"the requested attributes {list(attrs)} from any part table. "
                "Verify that the attributes exist in the relevant part table."
            )
        row = rows[0]
        if "KEY" in attrs:  # as_dict returns KEY as its column, merge_id
            row["KEY"] = {RESERVED_PRIMARY_KEY: row[RESERVED_PRIMARY_KEY]}
        if not attrs:
            return row
        if len(attrs) == 1:
            return row[attrs[0]]
        return tuple(row[a] for a in attrs)

    def super_fetch(self, *args, **kwargs):
        """Raw fetch on master table only (merge_id, source columns).

        Use when part-walking is unwanted, e.g. listing all merge_ids without
        resolving part tables.

        Parameters
        ----------
        *args, **kwargs
            Forwarded to ``ExportMixin.fetch`` (DataJoint ``fetch``).

        Returns
        -------
        np.ndarray or list
            Master-table contents (``merge_id``, ``source`` only).
        """
        with _master_fetch():
            return super().fetch(*args, **kwargs)

    @staticmethod
    def _part_name(part=None):
        """Return the CamelCase name of a part table"""
        if not isinstance(part, str):
            part = part.table_name
        return to_camel_case(part.split("__")[-1].strip("`"))

    def get_source_from_key(self, key: dict) -> str:
        """Return the source of a given key"""
        return self._normalize_source(key)

    def parts(self, camel_case=False, *args, **kwargs) -> list:
        """Return a list of part tables, add option for CamelCase names.

        See DataJoint `parts` for additional arguments. If camel_case is True,
        forces return of strings rather than objects.
        """
        self._ensure_dependencies_loaded()

        if camel_case and kwargs.get("as_objects"):
            self._warn_msg(
                "Overriding as_objects=True to return CamelCase part names."
            )
            kwargs["as_objects"] = False

        parts = super().parts(*args, **kwargs)

        if camel_case:
            parts = [self._part_name(part) for part in parts]

        return parts

    @classmethod
    def _restrict_one_part(cls, part, restriction, add_invalid_restrict):
        """Apply a restriction to one part table, rewritten for that part.

        Dict leaves that cannot describe the part become False, so the part is
        excluded by an empty result rather than by a type check on the
        restriction's container.

        Parameters
        ----------
        part : dj.Table
            Part table to restrict.
        restriction : dict, str, list, AndList, Not, or QueryExpression
            Restriction to rewrite for ``part`` and apply.
        add_invalid_restrict : bool
            When True, a restriction DataJoint rejects for this part yields
            the part unrestricted, and ``_restriction_for_part`` keeps only
            the columns the part shares.

        Returns
        -------
        dj.Table or None
            The restricted part, the unrestricted part when DataJoint rejects
            the restriction and ``add_invalid_restrict``, else None.
        """
        try:
            return part.restrict(
                cls._restriction_for_part(
                    restriction, part, lenient=add_invalid_restrict
                )
            )
        except DataJointError:  # If restriction not valid on given part
            return part if add_invalid_restrict else None

    @classmethod
    def _merge_restrict_parts(
        cls,
        restriction: str = True,
        as_objects: bool = True,
        return_empties: bool = True,
        add_invalid_restrict: bool = True,
    ) -> list:
        """Returns a list of parts with restrictions applied.

        Parameters
        ---------
        restriction: str, optional
            Restriction to apply to the parts. Default True, no restrictions.
        as_objects: bool, optional
            Default True. Return part tables as objects
        return_empties: bool, optional
            Default True. Return empty part tables
        add_invalid_restrict: bool, optional
            Default True. Include part for which the restriction is invalid.
            Also passed to ``_restriction_for_part`` as ``lenient``, so a
            dict naming a column the part lacks keeps DataJoint's
            match-everything behavior here, and restricts the part to no rows
            when False.

        Returns
        ------
        list
            list of datajoint tables, parts of Merge Table
        """

        cls._ensure_dependencies_loaded()

        # Normalize restriction to sql string
        restr_str = make_condition(cls(), restriction, set())

        parts_all = cls.parts(as_objects=True)
        # A restriction that assigns a source selects that part alone. Match
        # the whole `source`="X" pattern, which a mere mention of `source`
        # does not satisfy. Only for a dict, a string, or an AndList of
        # them. A list, a Not or a subquery is rewritten for each part by
        # _restriction_for_names, which reads `source` from each dict.
        source_pattern = f'`{RESERVED_SECONDARY_KEY}`="'
        conjuncts = (
            restriction
            if isinstance(restriction, dj.condition.AndList)
            else [restriction]
        )
        if (
            not return_empties
            and isinstance(restr_str, str)
            and source_pattern in restr_str
            and all(isinstance(item, (dict, str)) for item in conjuncts)
        ):
            source_name = restr_str.split(source_pattern)[1].split('"')[0]
            parts_all = [  # Only look at source part table
                part
                for part in parts_all
                if from_camel_case(source_name) in part.full_table_name
            ]
        parts = []
        for part in parts_all:
            restricted = cls._restrict_one_part(
                part, restriction, add_invalid_restrict
            )
            if restricted is not None:
                parts.append(restricted)

        if not return_empties:
            parts = [p for p in parts if len(p)]
        if not as_objects:
            parts = [p.full_table_name for p in parts]

        return parts

    @classmethod
    def _merge_restrict_parents(
        cls,
        restriction: str = True,
        parent_name: str = None,
        as_objects: bool = True,
        return_empties: bool = True,
        add_invalid_restrict: bool = True,
    ) -> list:
        """Returns a list of part parents with restrictions applied.

        Rather than part tables, we look at parents of those parts, the source
        of the data.

        Parameters
        ---------
        restriction: str, optional
            Restriction to apply to the returned parent. Default True, no
            restrictions.
        parent_name: str, optional
            CamelCase name of the parent.
        as_objects: bool, optional
            Default True. Return part tables as objects
        return_empties: bool, optional
            Default True. Return empty part tables
        add_invalid_restrict: bool, optional
            Default True. Include part for which the restriction is invalid.

        Returns
        ------
        list
            list of datajoint tables, parents of parts of Merge Table
        """
        # .restrict(restriction) does not work on returned part FreeTable
        # & part.fetch below restricts parent to entries in merge table
        part_parents = [
            parent
            & part.fetch(*part.heading.secondary_attributes, as_dict=True)
            for part in cls()._merge_restrict_parts(
                restriction=restriction,
                return_empties=return_empties,
                add_invalid_restrict=add_invalid_restrict,
            )
            for parent in part.parents(as_objects=True)  # ID respective parents
            # Exclude the master, the part's other parent. Compared in full:
            # a substring test on the table name also excludes a real parent
            # whose schema happens to contain it.
            if parent.full_table_name != cls().full_table_name
        ]
        if parent_name:
            part_parents = [
                p
                for p in part_parents
                if from_camel_case(parent_name) in p.full_table_name
            ]
        if not as_objects:
            part_parents = [p.full_table_name for p in part_parents]

        return part_parents

    @classmethod
    def _merge_repr(
        cls,
        restriction: str = True,
        include_empties=False,
        sources=None,
        empty_fallback=False,
    ) -> dj.expression.QueryExpression:
        """Merged view, including null entries for columns unique to one part.

        DataJoint does not unite operands that share a secondary column, so
        every column is made primary for the union, and a union reads its
        column types from its first operand. The union is therefore wrapped
        in a subquery whose heading is rebuilt from the tables: ``merge_id``
        alone is primary, and each column has the type its own table
        declares. DataJoint's ``fetch`` then gives its usual result for
        ``KEY``, ``format="frame"``, ``uuid`` columns, ordering and empty
        selections.

        Parameters
        ---------
        restriction: str, optional
            Restriction to apply to the merged view
        include_empties: bool, optional
            Default False. Add columns for empty parts.
        sources: list of str, optional
            CamelCase part names. Default None, every part. Build the view
            from these parts only.
        empty_fallback: bool, optional
            Default False. When no part has a matching row, build the view
            from the empty parts rather than returning None, so the caller
            gets a heading without asking for the parts a second time.

        Returns
        ------
        datajoint.expression.QueryExpression
            None when no part has a matching row, unless include_empties or
            empty_fallback.
        """

        master = cls()
        candidates = [
            p
            for p in cls._merge_restrict_parts(
                restriction=restriction,
                add_invalid_restrict=False,
                return_empties=True,
            )
            if sources is None or cls._part_name(p) in sources
        ]
        chosen = (
            candidates if include_empties else [p for p in candidates if len(p)]
        )
        if not chosen and empty_fallback:
            chosen = candidates
        parts = [  # join with master to include sec key (i.e., 'source')
            master.join(p, log_export=False) for p in chosen
        ]
        if not parts:
            master._warn_msg("No parts found. Try adjusting restriction.")
            return

        def decoding(attr):
            """How DataJoint converts a fetched value of this column."""
            return (
                attr.dtype,
                attr.uuid,
                attr.json,
                attr.is_blob,
                attr.is_attachment,
                attr.is_filepath,
                attr.is_external,
                attr.store,
                attr.adapter,
            )

        declared = {}  # each column as its own table declares it
        untyped = dict(dj.heading.default_attribute_properties)
        for part in parts:
            for name, attr in part.heading.attributes.items():
                first = declared.setdefault(name, attr)
                if decoding(first) != decoding(attr):
                    # Parts disagree: one conversion cannot be right for all
                    # rows, so return the value as the database gives it
                    declared[name] = dj.heading.Attribute(
                        **dict(untyped, name=name, numeric=first.numeric)
                    )
        attr_dict = {  # NULL for non-numeric, 0 for numeric
            name: "0" if attr.numeric else "NULL"
            for name, attr in declared.items()
        }

        def _proj_part(part):
            """Project part, adding NULL/0 for missing attributes"""
            return dj.U(*attr_dict.keys()) * part.proj(
                ...,  # include all attributes from part
                **{
                    k: v
                    for k, v in attr_dict.items()
                    if k not in part.heading.names
                },
            )

        query = _proj_part(parts[0])  # start with first part
        for part in parts[1:]:  # add remaining parts
            query += _proj_part(part)

        names = query.heading.names
        view = query.make_subquery()
        view._heading = dj.heading.Heading(
            dict(declared[name].todict(), in_key=name == RESERVED_PRIMARY_KEY)
            for name in names
        )
        return view

    @classmethod
    def _merge_insert(cls, rows: list, part_name: str = None, **kwargs) -> None:
        """Insert rows into merge, ensuring data exists in part parent(s).

        Parameters
        ---------
        rows: List[dict]
            An iterable where an element is a dictionary.
        part: str, optional
            CamelCase name of the part table

        Raises
        ------
        TypeError
            If rows is not a list of dicts
        ValueError
            If data doesn't exist in part parents, integrity error
        """
        cls._ensure_dependencies_loaded()

        type_err_msg = "Input `rows` must be a list of dictionaries"
        try:
            for r in iter(rows):
                if not isinstance(r, dict):
                    raise TypeError(type_err_msg)
        except TypeError:
            raise TypeError(type_err_msg)

        parts = cls._merge_restrict_parts(as_objects=True)
        if part_name:
            parts = [
                p
                for p in parts
                if from_camel_case(part_name) in p.full_table_name
            ]

        master_entries = []
        parts_entries = {p: [] for p in parts}
        for row in rows:
            keys = []  # empty to-be-inserted keys
            for part in parts:  # check each part
                # Local name for this part, not the part_name filter
                # `part_name` filter parameter above, or a later row with no
                # matching part would silently reuse the previous row's name.
                this_part_name = cls._part_name(part)
                part_parent = part.parents(as_objects=True)[-1]
                if part_parent & row:  # if row is in part parent
                    keys = (part_parent & row).fetch("KEY")  # get pk
                    if len(keys) > 1:
                        raise ValueError(
                            "Ambiguous entry. Data has mult rows in "
                            + f"{this_part_name}:\n\tData:{row}\n\t{keys}"
                        )
                    key = keys[0]
                    if part & key:
                        logger.info(
                            f"Key already in part {this_part_name}: {key}"
                        )
                        continue
                    master_sk = {cls()._reserved_sk: this_part_name}
                    uuid = dj.hash.key_hash(key | master_sk)
                    master_pk = {cls()._reserved_pk: uuid}

                    master_entries.append({**master_pk, **master_sk})
                    parts_entries[part].append({**master_pk, **key})

            if not keys:
                raise ValueError(
                    "Non-existing entry in any of the parent tables - Entry: "
                    + f"{row}"
                )

        with cls._safe_context():
            super().insert(cls(), master_entries, **kwargs)
            for part, part_entries in parts_entries.items():
                part.insert(part_entries, **kwargs)

    @classmethod
    def _ensure_dependencies_loaded(cls) -> None:
        """Ensure connection dependencies loaded.

        Otherwise parts returns none
        """
        if not dj.conn.connection.dependencies._loaded:
            dj.conn.connection.dependencies.load()

    def insert(self, rows: list, **kwargs):
        """Merges table specific insert, ensuring data exists in part parents.

        Parameters
        ---------
        rows: List[dict]
            An iterable where an element is a dictionary.

        Raises
        ------
        TypeError
            If rows is not a list of dicts
        ValueError
            If data doesn't exist in part parents, integrity error
        """
        self._merge_insert(rows, **kwargs)

    # -------------------- Deprecation helper --------------------------------

    @staticmethod
    def _deprecate(name: str, alt: str) -> None:
        """Log deprecation warning for a merge method (v0.7.0 removal)."""
        from spyglass.common.common_usage import ActivityLog

        ActivityLog().deprecate_log(name=name, alt=alt)

    # ------------- Private implementation methods (no deprecation) -----------

    @classmethod
    def _merge_restrict_parts_to_tables(
        cls,
        restriction: str = True,
        join_master: bool = False,
        restrict_part: bool = True,
        return_empties: bool = False,
    ) -> list:
        """Core logic shared by merge_get_part and get_part_table.

        Returns
        -------
        list
            The matching part tables, empty when none match.
        """
        sources = [
            cls._part_name(part)
            for part in cls._merge_restrict_parts(
                restriction=restriction,
                as_objects=False,
                return_empties=return_empties,
                add_invalid_restrict=False,
            )
        ]

        parts = [
            (
                getattr(cls, source)().restrict(restriction)
                if restrict_part
                else getattr(cls, source)()
            )
            for source in sources
        ]
        if join_master:
            parts = [cls * part for part in parts]

        return parts

    @classmethod
    def _merge_restrict_parents_to_tables(
        cls,
        restriction: str = True,
        join_master: bool = False,
        multi_source: bool = False,
        return_empties: bool = False,
        add_invalid_restrict: bool = True,
    ):
        """Core logic shared by merge_get_parent and get_parent_table."""
        part_parents = cls._merge_restrict_parents(
            restriction=restriction,
            as_objects=True,
            return_empties=return_empties,
            add_invalid_restrict=add_invalid_restrict,
        )

        if not multi_source and len(part_parents) != 1:
            raise ValueError(
                f"Found {len(part_parents)} potential parents: {part_parents}"
                + "\n\tTry adding a string restriction when invoking "
                + "`get_parent_table()`. Or permitting multiple sources with "
                + "`multi_source=True`."
            )

        if join_master:
            part_parents = [cls * part for part in part_parents]

        return part_parents if multi_source else part_parents[0]

    @classmethod
    def _merge_delete_parent_restricted(
        cls,
        restriction: str = True,
        dry_run: bool = True,
        **kwargs,
    ):
        """Core logic shared by merge_delete_parent and delete_upstream.

        Deletes the upstream rows and lets DataJoint's cascade take the merge
        entries with them, inside one transaction. The merge rows cannot
        outlive their source, nor the reverse: a parent delete that fails, or
        a declined confirmation, leaves everything in place.
        """
        part_parents = cls._merge_restrict_parents(
            restriction=restriction, as_objects=True, return_empties=False
        )

        if dry_run:
            return part_parents

        merge_query = cls._merge_repr(restriction=restriction)
        if merge_query is None:  # no part matched the restriction
            logger.info("No merge entries match this restriction.")
            return

        merge_ids = merge_query.fetch(RESERVED_PRIMARY_KEY, as_dict=True)

        logger.info(
            f"Deleting {len(merge_ids)} merge entr(ies) by cascade from "
            + f"{len(part_parents)} upstream table(s): "
            + ", ".join(p.full_table_name for p in part_parents)
        )

        safemode = kwargs.get("safemode")
        safemode = dj.config["safemode"] if safemode is None else safemode
        if safemode and user_choice("Delete upstream rows?") != "yes":
            logger.warning("Delete cancelled.")
            return

        # part_parent is a raw dj.FreeTable (from Table.parents()), not a
        # SpyglassMixin instance, so it has no cautious_delete and must go
        # through DataJoint's own Table.delete. force_masters pulls each
        # merge part and its master into that parent's cascade;
        # transaction=False puts every parent in the one transaction opened
        # here, so no parent can be deleted while another fails.
        with cls().connection.transaction:
            for part_parent in part_parents:
                dj.Table.delete(
                    part_parent,
                    transaction=False,
                    safemode=False,
                    force_masters=True,
                )

    # -------------------- Deprecated merge_X classmethods -------------------

    @classmethod
    def merge_view(cls, restriction: str = True):
        """Print merged view, including null entries for unique columns.

        .. deprecated:: 0.7.0
            Use ``(T & restriction).view()`` instead.

        Parameters
        ---------
        restriction: str, optional
            Restriction to apply to the merged view
        """

        cls._deprecate("merge_view", "(T & restriction).view()")
        return pprint(cls._merge_repr(restriction=restriction))

    @classmethod
    def merge_html(cls, restriction: str = True):
        """Displays HTML in notebooks."""
        cls._deprecate("merge_html", "(T & restriction).html()")
        return HTML(repr_html(cls._merge_repr(restriction=restriction)))

    @classmethod
    def merge_restrict(
        cls, restriction: str = True
    ) -> dj.expression.QueryExpression:
        """Return the merged view with restriction applied.

        .. deprecated:: 0.7.0
            Use ``MergeTable & restriction`` instead. The ``&`` operator now
            resolves part-table fields automatically.

        Parameters
        ----------
        restriction: str
            Restriction to apply to the merged view.

        Returns
        -------
        datajoint.expression.QueryExpression
            Merged view with restriction applied.
        """
        cls._deprecate("merge_restrict", "T & restriction")
        return cls._merge_repr(restriction=restriction)

    @classmethod
    def merge_delete(cls, restriction: str = True, **kwargs):
        """Delete entries matching restriction from master and part tables.

        .. deprecated:: 0.7.0
            Use ``(T & restriction).delete()`` instead.

        Parameters
        ----------
        restriction: str
            Optional restriction. If omitted, deletes all entries.
        kwargs: dict
            Additional keyword arguments forwarded to DataJoint ``delete``.

        Example
        -------
            >>> (MergeTable & "field = 1").delete()
        """
        cls._deprecate("merge_delete", "(T & restriction).delete()")
        query = cls._merge_repr(restriction=restriction)
        if query is None:
            return  # No parts, nothing to delete
        uuids = query.fetch("KEY")
        if not uuids:
            return  # Nothing to delete
        (cls() & uuids).delete(**kwargs)

    @classmethod
    def merge_delete_parent(
        cls, restriction: str = True, dry_run=True, **kwargs
    ) -> list:
        """Delete the part parents and, by cascade, their merge entries.

        .. deprecated:: 0.7.0
            Use ``(T & restriction).delete_upstream(dry_run=...)`` instead.

        Parameters
        ----------
        restriction: str
            Optional restriction to apply before deletion from parents. If not
            provided, delete all entries present in Merge Table.
        dry_run: bool
            Default True. If true, return list of tables with entries that would
            be deleted. Otherwise, table entries.
        kwargs: dict
            Additional keyword arguments for DataJoint delete.

        Notes
        -----
        Runs in one transaction with a single confirmation, so the merge
        entries cannot be deleted while an upstream row survives.
        """
        cls._deprecate(
            "merge_delete_parent",
            "(T & restriction).delete_upstream(dry_run=...)",
        )
        return cls._merge_delete_parent_restricted(
            restriction=(cls() & restriction)._resolve_top_restriction(),
            dry_run=dry_run,
            **kwargs,
        )

    def _restricted_sources(self, restriction: str = None):
        """Yield each source table restricted to this merge's entries.

        Shared by ``fetch_nwb`` and ``close_nwb`` so the two resolve to the
        same tables and rows; a release that resolved differently would leave
        the fetched files held.

        Parameters
        ----------
        restriction : str, optional
            Restriction to apply to parents. Default: the table's own.

        Yields
        ------
        tuple
            The restricted source table, and the merge keys it came from.
        """
        if isinstance(self, dict):
            raise ValueError("Try replacing Merge.method with Merge().method")
        restriction = restriction or self.restriction or True
        merge_restriction = self.extract_merge_id(restriction)

        sources = set(
            (self & merge_restriction).fetch(
                self._reserved_sk, log_export=False
            )
        )
        for source in sources:
            source_restr = (
                self
                & dj.AndList([{self._reserved_sk: source}, merge_restriction])
            ).fetch("KEY", log_export=False)
            yield (
                (self & source_restr).merge_restrict_class(
                    restriction,
                    permit_multiple_rows=True,
                    add_invalid_restrict=False,
                ),
                source_restr,
            )

    def close_nwb(self, restriction: str = None) -> None:
        """Release the NWB file holds that ``fetch_nwb`` took on the sources.

        A merge master has no NWB foreign key of its own, so release has to
        follow the source table the fetch read from.

        Parameters
        ----------
        restriction : str, optional
            Restriction to apply to parents before releasing. Default: the
            table's own restriction, matching ``fetch_nwb``.
        """
        for source_table, _ in self._restricted_sources(restriction):
            source_table.close_nwb()

    def fetch_nwb(
        self,
        restriction: str = None,
        multi_source=False,
        disable_warning=False,
        return_merge_ids=False,
        log_export=True,
        *attrs,
        **kwargs,
    ):
        """Return the (Analysis)Nwbfile file linked in the source.

        Relies on SpyglassMixin._nwb_table_tuple to determine the table to
        fetch from and the appropriate path attribute to return.

        Parameters
        ----------
        restriction: str, optional
            Restriction to apply to parents before running fetch. Default True.
        multi_source: bool
            Return from multiple parents. Default False.
        return_merge_ids: bool
            Default False. Return merge_ids with nwb files.
        log_export: bool
            Default True. During export, log this fetch an export event.

        Notes
        -----
        Nwb files not strictly returned in same order as self
        """
        nwb_list = []
        merge_ids = []
        for source_table, source_restr in self._restricted_sources(restriction):
            nwb_list.extend(source_table.fetch_nwb())
            if return_merge_ids:
                merge_ids.extend(
                    [
                        (
                            self
                            & dj.AndList(
                                [self._merge_restrict_parts(file), source_restr]
                            )
                        ).fetch1(self._reserved_pk)
                        for file in nwb_list
                    ]
                )
        if return_merge_ids:
            return nwb_list, merge_ids
        return nwb_list

    @classmethod
    def merge_get_part(
        cls,
        restriction: str = True,
        join_master: bool = False,
        restrict_part=True,
        multi_source=False,
        return_empties=False,
    ) -> dj.Table:
        """Retrieve part table from a restricted Merge table.

        Note: unlike other Merge Table methods, returns the native table, not
        a FreeTable

        Parameters
        ----------
        restriction: str
            Optional restriction to apply before determining part to return.
            Default True.
        join_master: bool
            Join part with Merge master to show source field. Default False.
        restrict_part: bool
            Apply restriction to part. Default True. If False, return the
            native part table.
        multi_source: bool
            Return multiple parts. Default False.
        return_empties: bool
            Default False. Return empty part tables.

        Returns
        ------
        Union[dj.Table, List[dj.Table], None]
            Native part table of Merge, None when none match, or a list when
            `multi_source`.

        Raises
        ------
        ValueError
            If multiple sources are found and `multi_source` is False.
        """
        cls._deprecate(
            "merge_get_part", "(T & restriction).get_part_table(...)"
        )
        parts = cls._merge_restrict_parts_to_tables(
            restriction=(cls() & restriction)._resolve_top_restriction(),
            join_master=join_master,
            restrict_part=restrict_part,
            return_empties=return_empties,
        )
        if multi_source:
            return parts
        if len(parts) > 1:
            raise ValueError(
                f"Found {len(parts)} potential parts: "
                + f"{[cls._part_name(p) for p in parts]}\n\t"
                + "Try adding a restriction before invoking `get_part`.\n\t"
                + "Or permitting multiple sources with `multi_source=True`."
            )
        return parts[0] if parts else None

    @classmethod
    def merge_get_parent(
        cls,
        restriction: str = True,
        join_master: bool = False,
        multi_source: bool = False,
        return_empties: bool = False,
        add_invalid_restrict: bool = True,
    ) -> dj.FreeTable:
        """Returns a list of part parents with restrictions applied.

        Rather than part tables, we look at parents of those parts, the source
        of the data, and only the rows that have keys inserted in the merge
        table.

        Parameters
        ----------
        restriction: str
            Optional restriction to apply before determining parent to return.
            Default True.
        join_master: bool
            Default False. Join part with Merge master to show uuid and source
        multi_source: bool
            Return multiple parents. Default False.
        return_empties: bool
            Default False. Return empty parent tables.
        add_invalid_restrict: bool
            Default True. Include parent for which the restriction is invalid.

        Returns
        ------
        dj.FreeTable
            Parent of parts of Merge Table as FreeTable.
        """
        cls._deprecate(
            "merge_get_parent", "(T & restriction).get_parent_table(...)"
        )
        return cls._merge_restrict_parents_to_tables(
            restriction=restriction,
            join_master=join_master,
            multi_source=multi_source,
            return_empties=return_empties,
            add_invalid_restrict=add_invalid_restrict,
        )

    @property
    def source_class_dict(self) -> dict:
        """Dictionary of part names and their respective classes."""
        # NOTE: fails if table is aliased in dj.Part but not merge script
        # i.e., must import aliased table as part name
        if not self._source_class_dict:
            module = getmodule(self)
            self._source_class_dict = {
                part_name: getattr(module, part_name)
                for part_name in self.parts(camel_case=True)
                if hasattr(module, part_name)
            }
        for part_name in self.parts(camel_case=True):
            if part_name not in self._source_class_dict:
                logger.warning(f"Missing code for {part_name}")
        return self._source_class_dict

    def _normalize_source(
        self, source: Union[str, dj.Table, dj.condition.AndList, dict]
    ) -> str:
        fetched_source = None
        if isinstance(source, (Merge, dj.condition.AndList)):
            try:
                fetched_source = (self & source).fetch(self._reserved_sk)
            except DataJointError:
                raise ValueError(f"Unable to find source for {source}")
            source = fetched_source[0]
            if len(fetched_source) > 1:
                logger.warning(f"Multiple sources. Selecting first: {source}.")
        if isinstance(source, dj.Table):
            source = self._part_name(source)
        if isinstance(source, dict):
            source = self._part_name(
                self.__class__._merge_restrict_parents_to_tables(source)
            )

        return source

    def merge_get_parent_class(self, source: str) -> dj.Table:
        """Return the class of the parent table for a given CamelCase source.

        Parameters
        ----------
        source: Union[str, dict, dj.Table]
            Accepts a CamelCase name of the source, or key as a dict, or a part
            table.

        Returns
        -------
        dj.Table
            Class instance of the parent table, including class methods.
        """

        ret = self.source_class_dict.get(self._normalize_source(source))
        if not ret:
            logger.error(
                f"No source class found for {source}: \n\t"
                + f"{self.parts(camel_case=True)}"
            )
        return ret

    def merge_restrict_class(
        self,
        key: dict,
        permit_multiple_rows: bool = False,
        add_invalid_restrict=True,
    ) -> dj.Table:
        """Returns native parent class, restricted with key."""
        parent = self.__class__._merge_restrict_parents_to_tables(
            key, add_invalid_restrict=add_invalid_restrict
        )
        parent_key = parent.fetch("KEY", as_dict=True)

        if not permit_multiple_rows and len(parent_key) > 1:
            raise ValueError(
                f"Ambiguous entry. Data has mult rows in parent:\n\tData:{key}"
                + f"\n\t{parent_key}"
            )

        parent_class = self.merge_get_parent_class(parent)
        return parent_class & parent_key

    def merge_fetch(
        self, *attrs, restriction: str = True, log_export=True, **kwargs
    ) -> list:
        """Perform a fetch across all parts. If >1 result, return as a list.

        Parameters
        ----------
        restriction: str
            Optional restriction to apply before determining parent to return.
            Combined (AND) with any restriction already applied to this
            instance, e.g. via ``(T & restriction).merge_fetch(...)``.
            Default True.
        log_export: bool
            Default True. During export, log this fetch an export event.
        attrs, kwargs
            arguments passed to DataJoint `fetch` call

        Returns
        -------
        Union[ List[np.array], List[dict], List[pd.DataFrame] ]
            Table contents, with type determined by kwargs
        """
        self._deprecate("merge_fetch", "(T & restriction).fetch(*attrs)")
        return self._merge_fetch_impl(
            *attrs,
            restriction=(self & restriction)._resolve_top_restriction(),
            log_export=log_export,
            **kwargs,
        )

    def _merge_fetch_impl(
        self, *attrs, restriction: str = True, log_export=True, **kwargs
    ) -> list:
        """Fetch from the merged union, shared by fetch() and merge_fetch().

        One query answers the whole request. The union ``_merge_repr`` builds
        joins each applicable part to the master, so ``source`` is available
        alongside part attributes, and projects every part to the same
        columns, filling the ones it lacks with NULL or 0. Consequences,
        against fetching each part separately and concatenating: master and
        part attributes can be requested together, ``limit``/``offset``/
        ``order_by`` apply to the merged whole and may name a part column,
        ``KEY`` keeps DataJoint's shape, and parts with differing headings
        need no dtype reconciliation.

        Named attributes narrow the union to the parts that have them, so a
        filler value never reaches the caller.

        Raises
        ------
        DataJointError
            If no part table has every named attribute.
        """
        # A part without a requested column has no value for it. Keep only
        # the rows of parts that have every requested column, rather than
        # return the NULL or 0 that _merge_repr fills in.
        wanted = set(attrs) - self._DJ_SPECIAL_ATTRS - set(self.heading.names)
        sources = None
        if wanted and wanted <= self._get_all_heading_fields():
            sources = [  # from the cache: no part table is built to decide
                name
                for name, names in self._part_field_names().items()
                if wanted <= names
            ]
            if not sources:  # an empty restriction list would compile to False
                raise DataJointError(
                    f"No part table has every column in {sorted(wanted)}. "
                    "Fetch them in separate calls, or restrict to one source."
                )

        # A named column is read from the parts that have it. If none of
        # them has a selected row, the empty parts give DataJoint's empty
        # result, with the columns of the request. A name that no part has
        # is read from every part, empty or not, so that DataJoint's own
        # error names it.
        unknown = bool(wanted) and sources is None
        query = self._merge_repr(
            restriction=restriction,
            include_empties=unknown,
            sources=sources,
            empty_fallback=True,
        )

        if log_export and self.export_id:
            merge_ids = query.fetch(RESERVED_PRIMARY_KEY, as_dict=True)
            if merge_ids:  # Transforming restriction to merge_id
                self._log_fetch(restriction=merge_ids)

        return query.fetch(*attrs, **kwargs)

    def merge_populate(self, source: str, keys=None, **kwargs):
        """Populate source table and insert successes into merge.

        .. deprecated:: 0.7.0
            Use ``T.populate({"source": source}, keys)`` instead.
        """
        self._deprecate(
            "merge_populate", 'T.populate({"source": source}, keys)'
        )
        source_restr = {RESERVED_SECONDARY_KEY: source}
        if keys is None:
            return self.populate(source_restr, **kwargs)
        return self.populate(source_restr, keys, **kwargs)

    # -------------------- Instance-method replacements ----------------------

    def get_part_table(
        self,
        join_master: bool = False,
        restrict_part: bool = True,
        return_empties: bool = False,
    ) -> list:
        """Return the part tables matching self.restriction.

        Instance-method replacement for ``merge_get_part``. Use as
        ``(T & restriction).get_part_table()``. Returns a list, as
        DataJoint's ``parts`` does.

        Parameters
        ----------
        join_master : bool
            Default False. Join each part with the master, adding ``source``.
        restrict_part : bool
            Default True. Apply this instance's restriction to each part.
        return_empties : bool
            Default False. Include parts with no matching row.

        Returns
        -------
        list
            Native part tables of Merge, empty when none match.
        """
        return self.__class__._merge_restrict_parts_to_tables(
            restriction=self._resolve_top_restriction(),
            join_master=join_master,
            restrict_part=restrict_part,
            return_empties=return_empties,
        )

    def get_parent_table(
        self,
        join_master: bool = False,
        multi_source: bool = False,
        return_empties: bool = False,
        add_invalid_restrict: bool = True,
    ):
        """Return parent table(s) for self.restriction.

        Instance-method replacement for ``merge_get_parent``. Use as
        ``(T & restriction).get_parent_table()``.
        """
        return self.__class__._merge_restrict_parents_to_tables(
            restriction=self._resolve_top_restriction(),
            join_master=join_master,
            multi_source=multi_source,
            return_empties=return_empties,
            add_invalid_restrict=add_invalid_restrict,
        )

    def delete_upstream(self, dry_run: bool = True, **kwargs):
        """Delete the upstream part-parent rows and, by cascade, merge entries.

        Instance-method replacement for ``merge_delete_parent``. Use as
        ``(T & restriction).delete_upstream(dry_run=True)``.

        Parameters
        ----------
        dry_run : bool
            Default True. Return the part-parent tables that would be deleted
            from, without deleting.
        **kwargs
            Passed to DataJoint's ``delete``. ``safemode`` governs the single
            confirmation prompt.

        Returns
        -------
        list or None
            The part-parent tables when ``dry_run``, else None.

        Notes
        -----
        The upstream rows are deleted first and the merge entries follow by
        cascade, all in one transaction, so a failed or declined delete leaves
        both in place. The prompt lists what will be deleted; answering
        anything but "yes" cancels.
        """
        return self.__class__._merge_delete_parent_restricted(
            restriction=self._resolve_top_restriction(),
            dry_run=dry_run,
            **kwargs,
        )

    def view(self, include_empties: bool = False):
        """Return merged preview string for self.restriction.

        Respects ``dj.Top`` limits set via ``T & dj.Top(limit=n)``.

        Parameters
        ----------
        include_empties : bool
            Default False. Include part tables with no matching rows.

        Returns
        -------
        str or None
            The merged preview string. A restriction matching no row still
            gives the columns, as a plain table does. None only when the
            table declares no parts.
        """
        if self._merge_id_column() is None:  # no rows to find in the parts
            return None
        query = self._merge_repr(
            restriction=self._resolve_top_restriction(),
            include_empties=include_empties,
            empty_fallback=True,
        )
        if query is None:  # no parts declared at all
            return None
        return query.preview()

    def __repr__(self):
        """Show the merged preview by default, else the master's."""
        out = self.view()
        if out is not None:
            return out
        return repr(self._master_only())

    def _master_only(self) -> dj.expression.QueryExpression:
        """Return a plain DataJoint view of the master, bypassing this class.

        Wraps self as a subquery so ``preview`` and ``proj``, which both keep
        the receiver's class, operate on the master alone.

        Returns
        -------
        dj.expression.QueryExpression
            The master heading, carrying this instance's restriction and any
            ``dj.Top``.
        """
        return self.make_subquery()

    def super_view(self):
        """Show master-only preview (no part resolution).

        Returns
        -------
        str
            The raw DataJoint master-table preview (``merge_id``, ``source``).
        """
        return repr(self._master_only())

    def _repr_html_(self):
        """HTML repr for notebooks, showing merged view as HTML string."""
        if self._merge_id_column() is None:  # no rows to find in the parts
            return repr_html(self._master_only())
        query = self._merge_repr(
            restriction=self._resolve_top_restriction(),
            include_empties=False,
            empty_fallback=True,
        )
        if query is None:  # no parts declared at all
            return "<i>&lt;empty&gt;</i>"
        return repr_html(query)

    def html(self, include_empties: bool = False):
        """Return HTML merged view for self.restriction (notebooks).

        Instance-method replacement for ``merge_html``. Use as
        ``(T & restriction).html()``.
        Respects ``dj.Top`` limits set via ``T & dj.Top(limit=n)``.

        Parameters
        ----------
        include_empties : bool
            Default False. Include part tables with no matching rows.

        Returns
        -------
        IPython.core.display.HTML
            The merged view as HTML. A restriction matching no row still
            gives the columns, as a plain table does.
        """
        if self._merge_id_column() is None:  # no rows to find in the parts
            return HTML(repr_html(self._master_only()))
        query = self._merge_repr(
            restriction=self._resolve_top_restriction(),
            include_empties=include_empties,
            empty_fallback=True,
        )
        if query is None:  # no parts declared at all
            return HTML("<i>&lt;empty&gt;</i>")
        return HTML(repr_html(query))

    def populate(self, *restrictions, **kwargs):
        """Populate the source tables a restriction names, and insert them.

        Follows DataJoint's ``populate`` signature. Each source's
        ``key_source`` is restricted, populated, and its new keys inserted
        into the matching part.

        Parameters
        ----------
        *restrictions
            DataJoint restrictions, applied as a conjunction. A ``source``
            value selects one part, and must be given as a dict: a
            restriction is rewritten for each source table, and no source
            table has a ``source`` column, so ``'source = "X"'`` selects
            nothing. A source whose ``key_source`` lacks a restricted column
            is skipped, as is one with no ``key_source``, which DataJoint
            cannot populate.
        **kwargs
            Forwarded to each source's ``populate``.

        Returns
        -------
        dict
            Rows inserted, keyed by source name.
        """
        if self.restriction:  # as DataJoint's populate does
            raise DataJointError(
                "Cannot call populate on a restricted table. "
                "Instead, pass conditions to populate() as arguments."
            )
        restrictions = restrictions or (True,)
        inserted = {}

        for source_name, source_class in self.source_class_dict.items():
            key_source = getattr(source_class, "key_source", None)
            if key_source is None:
                logger.info(
                    f"Skipping {source_name}: inserted directly, not populated."
                )
                continue

            # Rewrite each restriction for this source. One that cannot
            # describe it resolves to False, which skips the source rather
            # than populating it whole.
            per_source = [
                self._restriction_for_names(
                    restr,
                    names=set(key_source.heading.names),
                    source_name=source_name,
                )
                for restr in restrictions
            ]
            if any(restr is False for restr in per_source):
                continue

            keys = (key_source & dj.AndList(per_source)).fetch(
                "KEY", as_dict=True
            )
            if not keys:
                continue

            source_class.populate(keys, **kwargs)
            successes = (source_class & keys).fetch("KEY", as_dict=True)
            if successes:
                self.insert(
                    successes, part_name=source_name, skip_duplicates=True
                )
            inserted[source_name] = len(successes)

        return inserted

    def delete(self, force_permission=False, *args, **kwargs):
        """Delete master and all part entries for current restriction.

        DataJoint cascades master→part deletions automatically when deleting
        from the master table, so no need to delete Part rows separately.
        `force_permission` is forwarded to ``CautiousDeleteMixin.delete``
        (downstream in the MRO), where it bypasses the delete-permission check.
        """
        if not len(self):
            return
        super().delete(force_permission=force_permission, *args, **kwargs)

    def super_delete(self, warn=True, *args, **kwargs):
        """Alias for datajoint.table.Table.delete.

        Added to support MRO of SpyglassMixin
        """
        if warn:
            self._warn_msg("!! Bypassing cautious_delete !!")
            self._log_delete(start=time(), super_delete=True)
        super().delete(*args, **kwargs)

    @classmethod
    def extract_merge_id(cls, restriction) -> Union[dict, list]:
        """Utility function to extract merge_id from a restriction

        Removes all other restricted attributes, and defaults to a
        universal set (either empty dict or True) when there is no
        merge_id present in the input, relying on parent func to
        restrict on secondary or part-parent key(s).

        Assumes that a valid set of merge_id keys should have OR logic
        to allow selection of an entries.

        Parameters
        ----------
        restriction : str, dict, or dj.condition.AndList
            A datajoint restriction

        Returns
        -------
        restriction
            A restriction containing only the merge_id key
        """
        if restriction is None:
            return None
        if isinstance(restriction, dict):
            if merge_id := restriction.get("merge_id"):
                return {"merge_id": merge_id}
            else:
                return {}
        merge_restr = []
        if isinstance(restriction, dj.condition.AndList) or isinstance(
            restriction, List
        ):
            merge_id_list = [cls.extract_merge_id(r) for r in restriction]
            merge_restr = [x for x in merge_id_list if x is not None]
        elif isinstance(restriction, str):
            parsed = [x.split(")")[0] for x in restriction.split("(") if x]
            merge_restr = [x for x in parsed if "merge_id" in x]

        if len(merge_restr) == 0:
            return True
        return merge_restr


_Merge = Merge

# Underscore as class name avoids errors when this included in a Diagram
# Aliased because underscore otherwise excludes from API docs.
