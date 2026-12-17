"""`spyglass.utils.interval` works without the table modules."""


def test_interval_without_tables():
    """Import and use `Interval` directly.

    On a run with no database this fails if the import reaches a table.
    """
    from spyglass.utils.interval import Interval

    assert Interval([[0, 2]]).subtract([[1, 3]]) == [[0, 1]]
