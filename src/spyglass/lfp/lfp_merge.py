import datajoint as dj
import pandas as pd

from spyglass.common.common_ephys import LFP as CommonLFP  # noqa: F401
from spyglass.common.common_filter import FirFilterParameters  # noqa: F401
from spyglass.common.common_interval import IntervalList  # noqa: F401
from spyglass.lfp.lfp_imported import ImportedLFP  # noqa: F401
from spyglass.lfp.v1.lfp import LFPV1  # noqa: F401
from spyglass.lfp.v2.lfp import LFPV2  # noqa: F401
from spyglass.utils.dj_merge_tables import _Merge
from spyglass.utils.dj_mixin import SpyglassMixin

schema = dj.schema("lfp_merge")


@schema
class LFPOutput(_Merge, SpyglassMixin):
    definition = """
    merge_id: uuid
    ---
    source: varchar(32)
    """

    class LFPV1(SpyglassMixin, dj.Part):  # noqa: F811
        definition = """
        -> master
        ---
        -> LFPV1
        """

    class LFPV2(SpyglassMixin, dj.Part):  # noqa: F811
        definition = """
        -> master
        ---
        -> LFPV2
        """

    class ImportedLFP(SpyglassMixin, dj.Part):  # noqa: F811
        definition = """
        -> master
        ---
        -> ImportedLFP
        """

    class CommonLFP(SpyglassMixin, dj.Part):  # noqa: F811
        """Table to pass-through legacy LFP"""

        definition = """
        -> master
        ---
        -> CommonLFP
        """

    def fetch1_dataframe(self, *attrs, **kwargs):
        """Fetch a single dataframe from the merged table.

        Returns
        -------
        pd.DataFrame, shape (n_time, n_electrodes)
            LFP indexed by time in seconds, with columns numbered from 0 in the
            order of the file. Values are as stored: microvolts for ``LFPV2``
            rows, but the counts of the raw data for ``LFPV1`` rows.
            ``LFPV2.fetch1_dataframe`` names the columns by electrode.
            ``attrs["unit"]`` is "uV" for ``LFPV2`` rows and missing for others.
        """
        # Note: `proj` below facilitates operator syntax eg Table & restrict
        _ = self.ensure_single_entry()
        try:
            nwb_lfp = self.fetch_nwb(self.proj())[0]
            lfp = pd.DataFrame(
                nwb_lfp["lfp"].data,
                index=pd.Index(nwb_lfp["lfp"].timestamps, name="time"),
            )
        finally:
            # Same projection the fetch used, or release misses the sources
            self.close_nwb(self.proj())
        if self.fetch1("source") == "LFPV2":
            lfp.attrs["unit"] = "uV"
        return lfp
