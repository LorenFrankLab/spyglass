"""Mixin that rejects in-place edits of parameter rows.

Tables use it through ``SpyglassParams``. See the "Parameter Tables" section
of the Spyglass Mixin docs.
"""

from spyglass.utils.mixins.base import BaseMixin


class ParamsMixin(BaseMixin):
    """Reject in-place mutation of a parameter row.

    Downstream rows refer to a parameter row by name, so new content under
    the same name silently changes what existing rows mean. Guards
    ``update1`` and ``insert(..., replace=True)``. A table inherits it through
    ``SpyglassParams``; a part table lists it before ``SpyglassMixinPart``.
    """

    _REASON = (
        "downstream rows refer to this row by name, so new content under the "
        "same name changes what they mean. Insert a new named row instead"
    )

    def update1(self, row, *, allow_mutation=False):
        """Reject an in-place row mutation unless ``allow_mutation``.

        Parameters
        ----------
        row : dict
            The row to update, forwarded to ``dj.Table.update1``.
        allow_mutation : bool, optional
            Escape hatch for a deliberate maintenance or test mutation of a
            parameter row. Default ``False``.

        Raises
        ------
        ValueError
            If ``allow_mutation`` is ``False`` (the default),
            directing the caller to insert a new named row instead.
        """
        if not allow_mutation:
            raise ValueError(
                f"In-place update1 of {type(self).__name__} is not supported: "
                f"{self._REASON}, or pass allow_mutation=True for a "
                "maintenance edit of a row with no live references."
            )
        return super().update1(row)

    def insert(self, rows, replace=False, *args, **kwargs):
        """Reject ``replace=True``; otherwise forward to the next ``insert``.

        No escape hatch: a content change needs a new named row. ``replace``
        keeps DataJoint's second position so ``insert(rows, True)`` is caught.

        Parameters
        ----------
        rows
            Forwarded to ``super().insert`` unchanged.
        replace : bool, optional
            Must be ``False`` (the default); ``True`` raises.
        *args
            DataJoint's later positional flags, forwarded in position.
        **kwargs
            Forwarded to ``super().insert``.

        Raises
        ------
        ValueError
            If ``replace=True``.
        """
        if replace:
            raise ValueError(
                f"insert(replace=True) on {type(self).__name__} is not "
                f"supported: {self._REASON}."
            )
        return super().insert(rows, replace, *args, **kwargs)
