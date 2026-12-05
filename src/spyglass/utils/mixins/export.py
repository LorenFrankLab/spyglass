from atexit import register as exit_register
from atexit import unregister as exit_unregister
from collections import defaultdict
from contextvars import ContextVar
from copy import copy
from functools import cached_property
from inspect import stack as inspect_stack
from os import environ
from typing import List

from datajoint.condition import AndList, Top, make_condition
from datajoint.expression import QueryExpression
from datajoint.table import Table
from packaging.version import parse as version_parse

from spyglass.utils.dj_helper_fn import is_trivially_true
from spyglass.utils.mixins.fetch import FetchMixin
from spyglass.utils.sql_helper_fn import bash_escape_sql

EXPORT_ENV_VAR = "SPYGLASS_EXPORT_ID"
FETCH_LOG_FLAG = ContextVar("FETCH_LOG_FLAG", default=True)


class ExportMixin(FetchMixin):
    """Mixin for DataJoint tables to support export logging.

    Uses FetchMixin._log_fetch to log fetch calls to an Export table.
    """

    _export_cache = defaultdict(set)

    # ------------------------------ Version Info -----------------------------

    @cached_property
    def _maximum_export_restriction_size(self):
        """Get maximum restriction size from ExportSelection table definition."""
        from spyglass.common.common_usage import ExportSelection

        restr_size = int(
            ExportSelection.Table.definition.split("restriction")[-1]
            .split("(")[1]
            .split(")")[0]
        )
        return restr_size

    def compare_versions(
        self, version: str, other: str = None, msg: str = None
    ) -> None:
        """Compare two versions. Raise error if not equal.

        Parameters
        ----------
        version : str
            Version to compare.
        other : str, optional
            Other version to compare. Default None. Use self._spyglass_version.
        msg : str, optional
            Additional error message info. Default None.
        """
        if self._test_mode:
            return

        other = other or self._spyglass_version

        if version_parse(version) != version_parse(other):
            raise RuntimeError(
                f"Found mismatched versions: {version} vs {other}\n{msg}"
            )

    # ------------------------------- Dependency -------------------------------

    @cached_property
    def _export_table(self):
        """Lazy load export selection table."""
        from spyglass.common.common_usage import ExportSelection

        return ExportSelection()

    # ------------------------------ ID Property ------------------------------

    @property
    def export_id(self):
        """ID of export in progress.

        NOTE: User of an env variable to store export_id may not be thread safe.
        Exports must be run in sequence, not parallel.
        """

        return int(environ.get(EXPORT_ENV_VAR, 0))

    @export_id.setter
    def export_id(self, value):
        """Set ID of export using `table.export_id = X` notation."""
        if self.export_id != 0 and self.export_id != value:
            raise RuntimeError("Export already in progress.")
        environ[EXPORT_ENV_VAR] = str(value)
        exit_register(self._export_id_cleanup)  # End export on exit

    @export_id.deleter
    def export_id(self):
        """Delete ID of export using `del table.export_id` notation."""
        self._export_id_cleanup()

    def _export_id_cleanup(self):
        """Cleanup export ID."""
        self._export_cache = defaultdict(set)
        if environ.get(EXPORT_ENV_VAR):
            del environ[EXPORT_ENV_VAR]
        exit_unregister(self._export_id_cleanup)  # Remove exit hook

    # ------------------------------- Export API -------------------------------

    def _start_export(self, paper_id, analysis_id):
        """Start export process."""
        if self.export_id:
            self._info_msg(
                f"Export {self.export_id} in progress. Starting new."
            )
            self._stop_export(warn=False)

        self.export_id = self._export_table.insert1_return_pk(
            dict(
                paper_id=paper_id,
                analysis_id=analysis_id,
                spyglass_version=self._spyglass_version,
            )
        )

    def _stop_export(self, warn=True):
        """End export process."""
        if not self.export_id and warn:
            self._warn_msg("Export not in progress.")
        del self.export_id

    # --------------------------- Utility Functions ---------------------------

    def _is_projected(self):
        """Check if name projection has occurred in table"""
        for attr in self.heading.attributes.values():
            if attr.attribute_expression is not None:
                return True
        return False

    def undo_projection(self, table_to_undo=None):
        """Undo name projection on table

        Parameters
        ----------
        table_to_undo : Table, optional
            Table to undo projection on, by default None (uses self)

        Returns
        -------
        Table
            Table reverted to original column names
        """
        if table_to_undo is None:
            table_to_undo = self
        assert set(
            [attr.name for attr in table_to_undo.heading.attributes.values()]
        ) <= set(
            [attr.name for attr in self.heading.attributes.values()]
        ), "table_to_undo must be a projection of table"

        anti_alias_dict = {
            attr.original_name: attr.name
            for attr in self.heading.attributes.values()
            if attr.attribute_expression is not None
        }
        if len(anti_alias_dict) == 0:
            return table_to_undo
        return table_to_undo.proj(**anti_alias_dict)

    def _get_restricted_entries(self, restricted_table):
        """Get the keys of the rows to log, in the table's own attribute names

        Parameters
        ----------
        restricted_table : QueryExpression
            `self` narrowed to the rows to log. It can be a plain DataJoint
            query, not a Spyglass table: for example, a subquery of a table
            that is projected or carries a `dj.Top`.

        Returns
        -------
        List[dict]
            List of keys for restricted table entries
        """
        if self._is_projected():
            # The restricted, projected table is a FreeTable, log_export keyword not relevant
            return (self.undo_projection(restricted_table)).fetch("KEY")
        if isinstance(restricted_table, ExportMixin):
            return restricted_table.fetch("KEY", log_export=False)
        # A subquery of a table that carries a `dj.Top` is a plain query,
        # whose fetch is not logged
        return restricted_table.fetch("KEY")

    # ------------------------------- Log Fetch -------------------------------

    def _called_funcs(self):
        """Get stack trace functions."""
        ignore = {
            "__and__",  # caught by restrict
            "__mul__",  # caught by join
            "_called_funcs",  # run here
            "_log_fetch",  # run here
            "_log_fetch_nwb",  # run here
            "<module>",
            "_exec_file",
            "_pseudo_sync_runner",
            "_run_cell",
            "_run_cmd_line_code",
            "_run_with_log",
            "execfile",
            "init_code",
            "initialize",
            "inner",
            "interact",
            "launch_instance",
            "mainloop",
            "run",
            "run_ast_nodes",
            "run_cell",
            "run_cell_async",
            "run_code",
            "run_line_magic",
            "safe_execfile",
            "start",
            "start_ipython",
        }

        ret = {i.function for i in inspect_stack()} - ignore
        return ret

    def _log_fetch(
        self,
        restriction=None,
        selected=None,
        limit=None,
        offset=None,
        order_by=None,
    ):
        """Log the rows a fetch, restrict or join selects, for the export.

        Parameters
        ----------
        restriction : any DataJoint restriction, optional
            Restriction the call applies on top of the one `self` carries.
        selected : QueryExpression, optional
            `self` with `restriction` applied, if the caller already has it.
        limit, offset, order_by : optional
            Row limit of a `fetch`, as DataJoint takes them.

        Raises
        ------
        RuntimeError
            If `restriction` is a `dj.Top`.
        """
        if (
            not self.export_id
            or self.database == "common_usage"
            or not FETCH_LOG_FLAG.get()
        ):
            return
        elif isinstance(restriction, Top):
            raise RuntimeError(
                "Cannot log fetch with Top() restriction, as it is not "
                "deterministic.\nUse a specific restriction, like a dict."
            )

        banned = [
            "head",  # Prevents on Table().head() call
            "tail",  # Prevents on Table().tail() call
            "preview",  # Prevents on Table() call
            "_repr_html_",  # Prevents on Table() call in notebook
            "cautious_delete",  # Prevents add on permission check during delete
            # "get_abs_path",  # Assumes that fetch_nwb will catch file/table
            "_check_delete_permission",  # Prevents on Table().delete()
            "delete",  # Prevents on Table().delete()
            "_load_admin",  # Prevents on permission check
        ]  # if called by any in banned, return
        if set(banned) & self._called_funcs():
            return

        # Log the query DataJoint built, so the restriction is read only once.
        # DataJoint's own `restrict` neither logs nor warns of a no-op.
        if selected is None:
            selected = (
                self
                if restriction is None
                else QueryExpression.restrict(self, restriction)
            )

        # DataJoint stores each condition of a query already rendered, or as
        # `False`. Restricting a projection, or a table that carries a
        # `dj.Top`, gives a subquery that holds only the new condition.
        conditions = list(selected.restriction)
        if not isinstance(selected, ExportMixin):
            conditions = [*self.restriction, *conditions]
        if any(cond is False for cond in conditions):
            return  # Matches no row, so there is nothing to export
        # A condition that matches every row adds nothing. Kept, it would
        # hide a whole-table restriction from the checks below.
        conditions = [c for c in conditions if not is_trivially_true(c)]
        restr_str = "AND".join(f"({cond})" for cond in conditions) or "True"

        # A row limit is not part of a restriction, so a limited query is
        # logged by the keys of its rows, read with the same limit. The limit
        # comes from `limit` or `offset` passed to `fetch`, or from a
        # `dj.Top` the table already carries. A limit that orders by anything
        # but the primary key can return tied rows differently the second
        # time, so it is left out and the log covers every row it chose from.
        top = Top(limit, order_by, offset) if limit or offset else None
        tops = [t for t in (self._top, top) if t]
        limit_by_key = bool(tops) and all(
            order.split()[:1] == ["KEY"] for t in tops for order in t.order_by
        )

        log_by_keys = (
            limit_by_key
            or len(restr_str) > self._maximum_export_restriction_size
            or "SELECT" in restr_str
            or self._is_projected()
            or (is_trivially_true(restr_str) and self._is_shared_schema)
        )
        if not log_by_keys:
            self._insert_log(restr_str)
            return

        if limit_by_key:
            self._logger.debug(
                "Query has a row limit. Exporting entry restrictions instead"
            )

        elif "SELECT" in restr_str:
            self._logger.debug(
                "Restriction contains subquery. Exporting entry restrictions instead"
            )

        elif is_trivially_true(restr_str):
            # An unrestricted fetch of a shared table. Logging the condition
            # verbatim would store a restriction that matches everything, and
            # export leaves are the OR of a table's logged restrictions -- so
            # one of these widens its leaf to the whole table, at whatever
            # size that table has grown to by export time, sweeping in other
            # people's rows. Log the keys actually fetched instead, which is
            # both narrower and a true record of what the analysis used.
            # Tables outside the shared schemas are left alone: they hold one
            # user's own data, where exporting all of it may be the intent.
            self._logger.debug(
                "Unrestricted fetch of a shared table. "
                "Exporting entry restrictions instead"
            )

        else:
            # handle excessive restrictions caused by long OR list of dicts
            self._logger.debug(
                f"Restriction too long ({len(restr_str)} > "
                + f"{self._maximum_export_restriction_size})."
                + "Attempting to chunk restriction by subsets of entry keys."
            )
        # get list of entry keys
        restricted_table = selected
        if self._top and not limit_by_key:
            # Leave the carried limit out. If DataJoint put the limited table
            # in a subquery, build the same subquery on the table without it.
            restricted_table = copy(self)
            restricted_table._top = None
            if selected is not self:
                restricted_table = restricted_table.make_subquery()
                restricted_table._restriction = AndList(selected.restriction)
        if top and limit_by_key:
            restricted_table = QueryExpression.restrict(restricted_table, top)

        restricted_entries = self._get_restricted_entries(restricted_table)
        if not restricted_entries:
            # No export entry needed if no selected entries
            return

        if is_trivially_true(restr_str) and not limit_by_key:
            self._warn_unrestricted_fetch(len(restricted_entries))

        self._insert_entries_log(restricted_entries)
        return

    @cached_property
    def _is_shared_schema(self):
        """Whether this table lives in a spyglass-managed schema.

        Fetching a shared table unrestricted sweeps in rows belonging to
        everyone else on the server, so those fetches are logged as keys. A
        table under a user's own prefix holds only their data, and exporting
        all of it can be exactly what was meant.
        """
        from spyglass.utils.database_settings import table_is_shared

        return table_is_shared(self)

    def _warn_unrestricted_fetch(self, n_keys: int):
        """Warn that a whole table was fetched while export logging was on.

        The fetch is logged as explicit keys, so the export stays correct,
        but sweeping in every row of a table shared with everyone else on the
        server is nearly always accidental, and worth saying out loud however
        few rows it is today.

        Parameters
        ----------
        n_keys : int
            Number of keys logged for the fetch. Taken from the keys the
            caller already has, rather than a `COUNT` over the same rows.
        """
        self._logger.warning(
            f"Unrestricted fetch of shared table {self.full_table_name} "
            f"logged for export {self.export_id} as {n_keys} "
            "keys. If the export does not need the whole table, restrict the "
            "fetch and remove this export's log entries for it."
        )

    def _insert_entries_log(self, entries):
        """Inserts table access log given list of entry keys.

        If the restriction string exceeds _maximum_export_restriction_size characters,
        the entries are chunked into smaller groups to fit within the limit.
        Parameters
        ----------
        entries : List[dict]
            List of keys for restricted table entries
        Returns
        -------
        None
        """
        all_entries_restr_str = make_condition(
            self.undo_projection(), entries, set()
        )
        if len(all_entries_restr_str) <= self._maximum_export_restriction_size:
            self._insert_log(all_entries_restr_str)
            return

        if len(entries) == 1:
            raise RuntimeError(
                "Single entry restriction exceeds maximum restriction size of "
                + f"{self._maximum_export_restriction_size} characters.\n\t"
                + "Cannot proceed with export logging.\n\t"
                + f"Restriction: {all_entries_restr_str}"
            )
        chunk_size = max(
            int(
                self._maximum_export_restriction_size
                // (len(all_entries_restr_str) / len(entries))
                - 1
            ),
            1,
        )
        for i in range(len(entries) // chunk_size + 1):
            chunk_entries = entries[i * chunk_size : (i + 1) * chunk_size]
            if not chunk_entries:
                break
            self._insert_entries_log(chunk_entries)

    def _insert_log(self, restr_str):
        """Executes insert log entry for export table and restriction."""

        if len(restr_str) > self._maximum_export_restriction_size:
            raise RuntimeError(
                "Export cannot handle restrictions > "
                + f"{self._maximum_export_restriction_size}.\n\t"
                + "If required, please open an issue on GitHub.\n\t"
                + f"Restriction: {restr_str}"
            )
        if isinstance(restr_str, str):
            restr_str = bash_escape_sql(restr_str, add_newline=False)

        # Keyed by export as well as table: each export's log has to stand
        # on its own, so the same restriction seen under a later export_id is
        # not a duplicate. `_export_id_cleanup` cannot be relied on to scope
        # this -- it only reaches the instance that ended the export.
        cache_key = (self.export_id, self.full_table_name)
        if restr_str in self._export_cache[cache_key]:
            return
        self._export_cache[cache_key].add(restr_str)

        self._export_table.Table.insert1(
            dict(
                export_id=self.export_id,
                table_name=self.full_table_name,
                restriction=restr_str,
            )
        )
        restr_logline = restr_str.replace("AND", "\n\tAND").replace(
            "OR", "\n\tOR"
        )
        self._logger.debug(
            f"\nTable: {self.full_table_name}\nRestr: {restr_logline}"
        )

    @property
    def _custom_analysis_parent(self):
        """Check for custom AnalysisNwbfile parent table.

        Returns
        -------
        custom_analysis_parent : str or None
            Custom AnalysisNwbfile parent table if exists, else None.
        """
        this_name = self.full_table_name

        custom_parent = [
            p
            for p in self.parents()
            if p.endswith("nwbfile`.`analysis_nwbfile`")
            and not p.startswith("`common_")
        ]
        if not custom_parent:
            return None

        if len(custom_parent) > 1:
            raise RuntimeError(
                f"Multiple AnalysisNwbfile parents found for "
                f"{this_name}: {custom_parent}"
            )

        from spyglass.common.common_nwbfile import AnalysisRegistry

        return AnalysisRegistry().get_class(custom_parent[0])()

    def _parent_copy_to_common(self, fnames: List[str] = None):
        """Copy parent custom AnalysisNwbfile entries to common.

        Also used by `sharing_kachery.py` to ensure common table integrity.

        Parameters
        ----------
        fnames : List[str], optional
            List of analysis_file_name to copy, by default None (fetches all
            from self, likely restricted).
        """
        custom_parent = self._custom_analysis_parent
        if not custom_parent:
            return

        if not fnames:
            fnames = self.fetch("analysis_file_name", log_export=False)
        f_dict = [{"analysis_file_name": fname} for fname in fnames]

        parent_name = custom_parent.full_table_name
        self._logger.debug(f"Copying parent {parent_name} entries to common")

        (custom_parent & f_dict)._copy_to_common()

    def _log_fetch_nwb(self, table, table_attr):
        """Log fetch_nwb for export table.

        For custom AnalysisNwbfile tables, copy entries to common table
        to maintain referential integrity in ExportSelection.File.
        """
        from spyglass.common.common_nwbfile import AnalysisNwbfile

        this_name = self.full_table_name
        tbl_pk = "analysis_file_name"
        fnames = self.fetch(tbl_pk, log_export=True)
        self._logger.debug(
            f"Export: fetch_nwb\nTable:{this_name},\nFiles: {fnames}"
        )

        # Check if this table is itself a custom AnalysisNwbfile table
        is_custom_analysis = (
            this_name.endswith("_nwbfile`.`analysis_nwbfile`")
            and this_name != AnalysisNwbfile().full_table_name
        )

        if is_custom_analysis:
            # Self is custom AnalysisNwbfile, copy to common
            self._logger.debug(
                f"Export: detected custom AnalysisNwbfile table {this_name}"
            )
            self._copy_to_common()
        elif self._custom_analysis_parent:
            self._parent_copy_to_common(fnames=fnames)

        # Insert into ExportSelection.File (FK now guaranteed valid)
        self._logger.debug(
            f"Export: inserting {len(fnames)} files from {this_name}"
        )
        self._export_table.File.insert(
            [{"export_id": self.export_id, tbl_pk: fname} for fname in fnames],
            skip_duplicates=True,
        )

        # Log fetch on common AnalysisNwbfile (entries were copied there)
        this_restr = None
        if len(fnames) == 1:
            this_restr = f"{tbl_pk} = '{fnames[0]}'"
        elif len(fnames) > 1:
            this_restr = f"{tbl_pk} IN {tuple(fnames)}"
        if this_restr:
            AnalysisNwbfile()._log_fetch(restriction=this_restr)

    def _run_join(self, **kwargs):
        """Log join for export.

        Special case to log primary keys of each table in join, avoiding
        long restriction strings.
        """
        table_list = [self]
        other = kwargs.get("other")

        if hasattr(other, "_log_fetch"):  # Check if other has mixin
            table_list.append(other)  # can other._log_fetch
        else:
            self._logger.warning(f"Cannot export log join for\n{other}")

        joined = self.proj().join(other.proj(), log_export=False)
        for table in table_list:  # log separate for unique pks
            if isinstance(table, type) and issubclass(table, Table):
                # instancing table if class
                table = table()  # adapted from dj.declare.compile_foreign_key
            restr = joined.fetch(*table.primary_key, as_dict=True)
            table._log_fetch(restriction=restr)

    def _run_with_log(self, method, *args, log_export=True, **kwargs):
        """Run method, log fetch, and return result.

        Uses FETCH_LOG_FLAG to prevent multiple logs in one user call.
        """
        log_this_call = FETCH_LOG_FLAG.get()  # One log per fetch call

        if log_this_call and not self.database == "common_usage":
            FETCH_LOG_FLAG.set(False)

        try:
            ret = method(*args, **kwargs)
        finally:
            if log_this_call:
                FETCH_LOG_FLAG.set(True)

        if log_export and self.export_id and log_this_call:
            if getattr(method, "__name__", None) == "join":  # special case
                self._run_join(**kwargs)
            else:
                self._log_fetch(
                    restriction=kwargs.get("restriction"),
                    # `restrict` returns the query it built
                    selected=ret if "restriction" in kwargs else None,
                    limit=kwargs.get("limit"),
                    offset=kwargs.get("offset"),
                    order_by=kwargs.get("order_by"),
                )
            self._logger.debug(f"Export: {self._called_funcs()}")

        return ret

    # -------------------------- Intercept DJ methods --------------------------

    def fetch(self, *args, log_export=True, **kwargs):
        """Log fetch for export."""
        if not self.export_id:
            return super().fetch(*args, **kwargs)
        return self._run_with_log(
            super().fetch, *args, log_export=log_export, **kwargs
        )

    def fetch1(self, *args, log_export=True, **kwargs):
        """Log fetch1 for export."""
        if not self.export_id:
            return super().fetch1(*args, **kwargs)
        return self._run_with_log(
            super().fetch1, *args, log_export=log_export, **kwargs
        )

    def restrict(self, restriction, log_export=True):  # NOTE: added param
        """Log restrict for export."""
        if not self.export_id or log_export is False:
            return super().restrict(restriction)

        if log_export is None:
            log_export = "fetch_nwb" not in self._called_funcs()
        return self._run_with_log(
            super().restrict, restriction=restriction, log_export=log_export
        )

    def join(self, other, log_export=True, *args, **kwargs):
        """Log join for export.

        Join in dj_helper_func related to fetch_nwb have `log_export=False`
        because these entries are caught on the file cascade in RestrGraph.
        """
        if not self.export_id:
            return super().join(other=other, *args, **kwargs)

        return self._run_with_log(
            super().join, other=other, log_export=log_export, *args, **kwargs
        )
