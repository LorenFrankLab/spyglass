"""Tables that filter and downsample raw data to LFP."""

from __future__ import annotations

import datajoint as dj
import numpy as np

from spyglass.lfp.v2.filtering import check_filter_edges
from spyglass.lfp.v2.table_checks import new_parameter_rows
from spyglass.utils import SpyglassMixin

schema = dj.schema("lfp_v2")


@schema
class LFPParams(SpyglassMixin, dj.Lookup):
    """Lowpass filter and output rate of an LFP.

    The filter is described by its frequencies. Its coefficients are designed
    for the true rate of each recording. A stored row does not change: insert
    new values under a new name.
    """

    definition = """
    lfp_params_name: varchar(64)  # name of this set of values
    ---
    pass_hz: double               # frequencies up to this one are kept, in Hz
    stop_hz: double               # frequencies from this one on are removed, in Hz
    target_sampling_rate: double  # requested output rate, in Hz
    min_segment_s: double         # shorter stretches are left out of the valid times, in s
    """

    # The wider transition of the first row gives a shorter filter, which loses
    # less data at gaps. The second has the frequencies of v1's LFP 0-400 Hz.
    _default_rows = [
        ("lowpass_400_1khz", 400.0, 500.0, 1000.0, 1.0),
        ("v1_400_425_1khz", 400.0, 425.0, 1000.0, 1.0),
    ]

    @classmethod
    def insert_default(cls) -> None:
        """Insert the shipped rows, keeping any that are already stored."""
        cls().insert(
            [
                row
                for row in cls._default_rows
                if not cls() & {"lfp_params_name": row[0]}
            ]
        )

    def insert(
        self, rows, *, ignore_extra_fields: bool = False, **kwargs
    ) -> None:
        """Check rows, then insert those that are not stored yet.

        Parameters
        ----------
        rows : iterable
            Rows as dictionaries, numpy records or sequences in column order,
            or a DataFrame.
        ignore_extra_fields : bool, optional
            Drop fields that are not columns instead of raising.
        **kwargs
            Passed to ``datajoint.Table.insert``.

        Raises
        ------
        ValueError
            If a row is incomplete or not valid, or if its name is already used
            for different values.
        """
        super().insert(
            new_parameter_rows(
                self, rows, self._check_row, ignore_extra_fields
            ),
            **kwargs,
        )

    def update1(self, row) -> None:
        """Refuse to change a stored row, which existing LFPs were made with."""
        raise NotImplementedError(
            "LFPParams rows cannot be changed. Insert the new values under a "
            f"new name instead of {row}"
        )

    @staticmethod
    def _check_row(row: dict) -> dict:
        """Return the row with its values as floats, or raise."""
        name = row.pop("lfp_params_name")
        try:
            values = {column: float(value) for column, value in row.items()}
        except (TypeError, ValueError) as err:
            raise ValueError(f"each value must be a number, not {row}") from err
        check_filter_edges((values["pass_hz"], values["stop_hz"]))
        if not 0 < values["target_sampling_rate"] < np.inf:
            raise ValueError("target_sampling_rate must be positive, in Hz")
        if not 0 <= values["min_segment_s"] < np.inf:
            raise ValueError("min_segment_s must be 0 or more seconds")
        return {"lfp_params_name": name, **values}
