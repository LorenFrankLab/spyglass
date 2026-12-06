import numpy as np
import pytest


def test_fetch_interval_error(interval_list):
    query = interval_list & 'interval_list_name = "FAKE"'
    with pytest.raises(ValueError):
        query.fetch_interval()


@pytest.fixture(scope="session")
def cautious_interval(interval_list, mini_dict):
    insert = dict(
        mini_dict,
        interval_list_name="TEST CAUTION",
        valid_times=[[0, 1]],
        pipeline="",
    )
    # Always clean up before inserting to handle --no-teardown reruns where
    # test_cautious_insert_update may have changed the times to [[0, 2]]
    pk = {k: insert[k] for k in interval_list.primary_key if k in insert}
    (interval_list & pk).delete_quick()
    interval_list.insert1(insert, skip_duplicates=True)
    yield insert


def test_cautious_insert_update_error(cautious_interval, interval_list):
    insert = dict(cautious_interval, valid_times=[[0, 5]])
    with pytest.raises(ValueError):
        interval_list.cautious_insert(insert, update=False)


def test_cautious_insert_update(cautious_interval, interval_list):
    new_times = [[0, 2]]
    insert = dict(cautious_interval, valid_times=new_times)
    interval_list.cautious_insert(insert, update=True)
    query = interval_list & 'interval_list_name = "TEST CAUTION"'
    assert np.array_equal(
        new_times,
        query.fetch_interval().times,
    ), "Problem with cautious_insert(update=True)"


def test_cautious_insert_match(interval_list):
    key = (interval_list & 'interval_list_name = "TEST CAUTION"').fetch1()
    before = len(interval_list)
    interval_list.cautious_insert(key, update=False)
    after = len(interval_list)
    assert before == after, "Problem with cautious_insert(update=False)"


@pytest.fixture(scope="session")
def interval_obj(common):
    yield common.common_interval.Interval


def test_invalid_interval_order(interval_obj):
    with pytest.raises(ValueError):
        interval_obj(np.array([[1, 0]]))  # End time before start time


def test_invalid_interval_shape(interval_obj):
    with pytest.raises(ValueError):
        interval_obj(np.array([[0, 1, 2]]))  # Invalid shape for intervals


def test_interval_no_duplicates(interval_obj):
    # Test with a list of intervals
    intervals = np.array([[0, 1], [0, 1], [3, 4]])
    obj = interval_obj(intervals, no_duplicates=True)
    assert len(obj) == 2, "Problem Interval.__init__ no_duplicates"


def test_interval_no_overlap(interval_obj):
    # Test with a list of intervals
    intervals = np.array([[0, 2], [1, 3], [5, 6]])
    times = interval_obj(intervals, no_overlap=True).times
    expected = np.array([[0, 3], [5, 6]])
    assert np.array_equal(
        times, expected
    ), "Problem Interval.__init__ no_overlap"


def test_interval_repr(interval_obj):
    # Test with a list of intervals
    intervals = np.array([[0, 2], [1, 3], [5, 6]])
    obj = interval_obj(intervals)
    expected = "Interval([0 2]\n\t[1 3]\n\t[5 6])"
    assert repr(obj) == expected, "Problem Interval.__repr__"


def test_interval_getitem(interval_obj):
    # Test with a list of intervals
    intervals = np.array([[0, 2], [5, 6]])
    obj = interval_obj(intervals)[1:]
    assert np.array_equal(obj, intervals[1:]), "Problem Interval.__getitem__"


def test_interval_getitem_tuple(interval_obj):
    # Test tuple indexing, e.g. interval[:, 0] for all start times
    intervals = np.array([[0, 2], [5, 6]])
    obj = interval_obj(intervals)
    starts = obj[:, 0]
    assert np.array_equal(
        starts, intervals[:, 0]
    ), "Problem Interval.__getitem__ tuple"


def test_interval_getitem_err(interval_obj):
    obj = interval_obj(np.array([[0, 2], [5, 6]]))
    with pytest.raises(ValueError):
        obj["invalid_key"]  # Invalid key for __getitem__


def test_interval_iter(interval_obj):
    # Test with a list of intervals
    intervals = np.array([[0, 2], [5, 6]])
    obj = interval_obj(intervals)
    assert np.array_equal(
        [interval for interval in obj], intervals
    ), "Problem Interval.__iter__"


def test_interval_len(interval_obj):
    intervals = np.array([[0, 2], [5, 6]])
    obj = interval_obj(intervals)
    assert len(obj) == len(intervals), "Problem Interval.__len__"


def test_interval_setter(interval_obj):
    obj = interval_obj(np.array([[0, 2], [5, 6]]))
    key = dict(interval_list_name="TEST", pipeline="FAKE")
    obj.set_key(**key)
    ret = {k: v for k, v in obj.as_dict.items() if k != "valid_times"}
    assert ret == key, "Problem Interval.set_key"


def test_interval_pk(interval_obj):
    obj = interval_obj(np.array([[0, 2]]), name="TEST", nwb_file_name="OTHER")
    assert (
        obj.primary_key["interval_list_name"] == "TEST"
    ), "Problem Interval.primary_key"


def test_interval_pk_err(interval_obj):
    obj = interval_obj(np.array([[0, 2], [5, 6]]))
    with pytest.raises(ValueError):
        obj.primary_key  # No name set


def test_interval_equal(interval_obj):
    intervals = np.array([[0, 2], [5, 6]])
    obj1 = interval_obj(intervals)
    obj2 = interval_obj(intervals)
    assert obj1 == obj2, "Problem Interval.__eq__"


def test_interval_from_interval(interval_obj):
    intervals = np.array([[0, 2], [5, 6]])
    obj1 = interval_obj(intervals)
    obj2 = interval_obj(obj1)
    assert obj1 == obj2, "Problem Interval._extract using Interval"


def test_interval_from_key(interval_list, interval_obj):
    key = interval_list.fetch("KEY", as_dict=True, limit=1)[0]
    query = interval_list & key
    obj_from_key = interval_obj(key)
    obj_from_tbl = query.fetch_interval()
    assert obj_from_key == obj_from_tbl, "Problem Interval._import_from_table"


def test_interval_type_err(interval_obj):
    with pytest.raises(TypeError):
        interval_obj("invalid_type")  # Invalid type for Interval


@pytest.mark.parametrize(
    "one, two, result",
    [
        (
            np.array([[0, 10], [3, 5], [14, 16]]),
            np.array([[10, 11], [9, 14], [13, 18]]),
            np.array([[9, 10], [14, 16]]),
        ),
        (  # Empty result for no intersection
            np.array([[0, 10], [3, 5]]),
            np.array([[11, 14]]),
            np.array([]),
        ),
    ],
)
def test_list_intersect(interval_obj, one, two, result):
    assert np.array_equal(
        interval_obj(one).intersect(two).times, result
    ), "Problem with common_interval.Interval.intersect"


@pytest.mark.parametrize(
    "one, two, min_length, expected_result",
    [
        (  # Indices, No overlap
            [(0, 5), (8, 10)],
            [(5, 8)],
            None,
            [(0, 5), (8, 10)],
        ),
        (  # Indices, Overlap
            [(0, 5), (8, 10)],
            [(1, 2), (3, 4), (6, 9)],
            None,
            [(0, 1), (2, 3), (4, 5), (9, 10)],
        ),
        (  # Indices, One empty
            [],
            [(1, 2), (3, 4), (6, 9)],
            None,
            [],
        ),
        (  # Indices, Two empty
            [(0, 5), (8, 10)],
            [],
            None,
            [(0, 5), (8, 10)],
        ),
        (  # Indices, Equal intervals
            [(0, 5), (8, 10)],
            [(0, 5), (8, 10)],
            None,
            [],
        ),
        (  # Indices, Multiple overlaps
            [(0, 10)],
            [(1, 3), (4, 6), (7, 9)],
            None,
            [(0, 1), (3, 4), (6, 7), (9, 10)],
        ),
        (  # Arrays, Overlap
            np.array([[0, 2], [4, 5]]),
            np.array([[1, 3], [2, 4]]),
            0,
            np.array([[0, 1], [4, 5]]),
        ),
        (  # Arrays, Min length
            np.array([[0, 2], [4, 5]]),
            np.array([[1, 3], [2, 4]]),
            1,
            np.zeros((0, 2)),
        ),
        (  # Arrays, No overlap
            np.array([[0, 2], [4, 6]]),
            np.array([[5, 8], [2, 4]]),
            1,
            np.array([[0, 2]]),
        ),
    ],
)
def test_subtract(interval_obj, one, two, min_length, expected_result):
    ret = interval_obj(one).subtract(two, min_length=min_length)
    assert np.array_equal(
        ret.times, expected_result
    ), "Problem with Interval.subtract"


@pytest.mark.parametrize(
    "expected_result, min_len, max_len",
    [
        (np.array([[0, 1]]), 0.0, 10),
        (np.array([[0, 1], [0, 1e11]]), 0.0, 1e12),
        (np.array([[0, 0], [0, 1]]), -1, 10),
    ],
)
def test_intervals_by_length(interval_obj, expected_result, min_len, max_len):
    inds = interval_obj(np.array([[0, 0], [0, 1], [0, 1e11]])).by_length(
        min_length=min_len, max_length=max_len
    )
    assert np.array_equal(
        inds.times, expected_result
    ), "Problem with Interval.by_length"


@pytest.fixture
def example_interval() -> tuple:
    yield np.array([[1, 4], [6, 8]]), np.array([0, 1, 5, 7, 8, 9])


def test_interval_to_seconds(interval_obj, example_interval):
    interval, _ = example_interval
    obj = interval_obj(interval)
    seconds = obj.to_seconds(np.arange(10))
    assert np.array_equal(seconds, interval), "Problem with Interval.to_seconds"


def test_interval_list_contains_ind(interval_obj, example_interval):
    interval, timestamps = example_interval
    idxs = interval_obj(interval).contains(timestamps, as_indices=True)
    assert np.array_equal(
        idxs, np.array([1, 3, 4])
    ), "Problem with Interval.contains"


def test_interval_list_contains(interval_obj, example_interval):
    interval, timestamps = example_interval
    idxs = interval_obj(interval).contains(timestamps)
    assert np.array_equal(
        idxs, np.array([1, 7, 8])
    ), "Problem with Interval.contains"


def test_interval_list_contains_padding(interval_obj, example_interval):
    interval, timestamps = example_interval
    idxs = interval_obj(interval).contains(timestamps, padding=1)
    assert np.array_equal(
        idxs, np.array([0, 7, 9])
    ), "Problem with Interval.contains padding"


def test_interval_list_excludes_ind(interval_obj, example_interval):
    interval, timestamps = example_interval
    idxs = interval_obj(interval).excludes(timestamps, as_indices=True)
    assert np.array_equal(
        idxs, np.array([0, 2, 5])
    ), "Problem with Interval.excludes"


def test_interval_list_excludes(interval_obj, example_interval):
    interval, timestamps = example_interval
    idxs = interval_obj(interval).excludes(timestamps)
    assert np.array_equal(
        idxs, np.array([0, 5, 9])
    ), "Problem with Interval.excludes"


def test_union_consolidate(interval_obj):
    interval = np.array([[0, 3], [2, 3], [5, 8], [7, 9]])
    obj = interval_obj(interval).union_consolidate()
    assert np.array_equal(
        obj.times, np.array([[0, 3], [5, 9]])
    ), "Problem with Interval.union_consolidate"


def test_consolidate_intervals_1dim(interval_obj):
    exp = interval_obj(np.array([0, 1])).consolidate().times
    assert np.array_equal(
        exp, np.array([[0, 1]])
    ), "Problem with Interval.consolidate"


@pytest.mark.parametrize(
    "one, two, expected_result",
    [
        (
            np.array([[0, 1]]),
            np.array([[2, 3]]),
            np.array([[0, 3]]),
        ),
        (
            np.array([[2, 3]]),
            np.array([[0, 1]]),
            np.array([[0, 3]]),
        ),
        (
            np.array([[0, 3]]),
            np.array([[2, 4]]),
            np.array([[0, 3], [2, 4]]),
        ),
    ],
)
def test_union_adjacent_index(interval_obj, one, two, expected_result):
    ret = interval_obj(one).union_adjacent_index(two).times
    assert np.array_equal(
        ret, expected_result
    ), "Problem with Interval.union_adjacent_index"


@pytest.mark.parametrize(
    "one, two, expected_result",
    [
        (
            np.array([[0, 3]]),
            np.array([[2, 4]]),
            np.array([[0, 4]]),
        ),
        (
            np.array([[0, 1]]),
            np.array([[2, 4]]),
            np.array([[0, 1], [2, 4]]),
        ),
        (
            np.array([[1, 3], [9, 10]]),
            np.array([[0, 2]]),
            np.array([[0, 3], [9, 10]]),
        ),
        (
            np.array([[0, 1]]),
            np.array([[2, 1e11]]),
            np.array([[0, 1], [2, 1e11]]),
        ),
    ],
)
def test_interval_list_union(interval_obj, one, two, expected_result):
    ret = interval_obj(one).union(two).times
    assert np.array_equal(ret, expected_result), "Problem with Interval.union"


def test_union_adjacent_consolidate(interval_obj):
    one = np.array([[0, 3], [2, 5]])
    ret = interval_obj(one).union_adjacent_consolidate().times
    assert np.array_equal(
        ret, one
    ), "Problem Interval.union_adjacent_consolidate"


def test_interval_list_censor_error(interval_obj):
    with pytest.raises(ValueError):
        interval_obj(np.array([[0, 1]])).censor(np.array([2]))


def test_interval_list_censor(interval_obj):
    ret = interval_obj(np.array([[0, 2], [4, 5]])).censor(np.array([1, 2, 4]))
    assert np.array_equal(
        ret.times, np.array([[1, 2]])
    ), "Problem with Interval.censor"


@pytest.mark.parametrize(
    "interval_list, expected_result",
    [
        (
            np.array([0, 1, 2, 3, 6, 7, 8, 9]),
            np.array([[0, 3], [6, 9]]),
        ),
        (
            np.array([0, 1, 2]),
            np.array([[0, 2]]),
        ),
        (
            np.array([2, 3, 1, 0]),
            np.array([[0, 3]]),
        ),
        (
            np.array([2, 3, 0]),
            np.array([[0, 0], [2, 3]]),
        ),
    ],
)
def test_interval_from_inds(interval_obj, interval_list, expected_result):
    assert np.array_equal(
        interval_obj(interval_list, from_inds=True).times, expected_result
    ), "Problem with Interval(x, from_inds=True)"


@pytest.mark.parametrize(
    "rows, expected_result",
    [
        ([[5, 9], [0, 2], [2, 3]], [[0, 3], [5, 9]]),  # touching rows merge
        ([[0, 5], [3, 3], [4, 8]], [[0, 8]]),  # zero-length row inside
        ([[0, 1], [4, 4]], [[0, 1], [4, 4]]),  # isolated zero-length row
        ([[0, 10], [2, 3], [12, 13]], [[0, 10], [12, 13]]),  # row inside
    ],
)
def test_consolidate_merge_touching(interval_obj, rows, expected_result):
    ret = interval_obj(np.array(rows)).consolidate(merge_touching=True).times
    assert ret.tolist() == expected_result, "Problem with merge_touching"
    assert ret.dtype == np.int64, "merge_touching changed the dtype"


def test_intersect_merge_touching(interval_obj):
    touching = np.array([[0.0, 5.0], [5.0, 10.0]])
    other = np.array([[0.0, 10.0]])
    merged = interval_obj(touching).intersect(other, merge_touching=True)
    assert merged.times.tolist() == [
        [0.0, 10.0]
    ], "Touching rows did not merge with merge_touching=True"
    assert interval_obj(touching).intersect(other).times.tolist() == [
        [0.0, 5.0],
        [5.0, 10.0],
    ], "Touching rows merged without merge_touching"
    empty = interval_obj(np.empty((0, 2)), warn=False)
    assert (
        len(empty.intersect(other, merge_touching=True)) == 0
    ), "Problem with merge_touching on an empty list"


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.float64])
def test_intersect_keeps_dtype(interval_obj, dtype):
    one = np.array([[0, 4], [6, 9]], dtype=dtype)
    two = np.array([[2, 7]], dtype=dtype)
    ret = interval_obj(one).intersect(two).times
    assert ret.tolist() == [[2, 4], [6, 7]], "Problem with Interval.intersect"
    assert ret.dtype == dtype, "Interval.intersect changed the dtype"


def test_intersect_matches_pairwise_reference(interval_obj):
    """Sweep and pairwise paths match a brute-force all-pairs overlap."""
    rng = np.random.default_rng(1729)
    for _ in range(2000):
        one, two = (
            np.sort(rng.integers(0, 30, size=(rng.integers(1, 6), 2)))
            for _ in range(2)
        )
        # no_duplicates=False: intersect consolidates `other` unsorted
        other = interval_obj(two, no_duplicates=False).consolidate().times
        overlaps = [
            (max(a[0], b[0]), min(a[1], b[1]))
            for a in interval_obj(one).consolidate().times
            for b in other
            if max(a[0], b[0]) < min(a[1], b[1])
        ]
        expected = np.unique(np.reshape(overlaps, (-1, 2)), axis=0)
        ret = interval_obj(one).intersect(two).times
        assert np.array_equal(
            ret.reshape(-1, 2), expected
        ), f"Interval.intersect mismatch for {one.tolist()} & {two.tolist()}"


def test_consolidate_disjoint_and_empty_lists(interval_obj):
    """Disjoint rows come back sorted and unmerged; an empty list is kept."""
    rows = np.array([[4, 6], [0, 2], [2, 3]])
    ret = interval_obj(rows).consolidate().times
    assert ret.tolist() == [
        [0, 2],
        [2, 3],
        [4, 6],
    ], "Problem with Interval.consolidate on disjoint rows"
    empty = interval_obj(np.empty((0, 2)), warn=True)
    assert empty.consolidate().times.shape == (
        0,
        2,
    ), "Problem with Interval.consolidate on an empty list"
    assert (
        len(empty.union_consolidate()) == 0
    ), "Problem with Interval.union_consolidate on an empty list"


@pytest.mark.parametrize("as_array", [False, True])
def test_valid_times_keyword(interval_obj, as_array):
    """Times given as `valid_times` are not carried into returned objects."""
    times = [[0, 10], [20, 30]]
    obj = interval_obj(
        valid_times=np.array(times) if as_array else times,
        interval_list_name="example",
    )
    assert obj.times.tolist() == times, "Problem with Interval(valid_times=x)"
    ret = obj.intersect([[2, 3]])
    assert ret.times.tolist() == [
        [2, 3]
    ], "Interval.intersect returned the valid_times keyword"
    assert ret.name == "example", "Interval.intersect dropped the name"
    assert (
        interval_obj(**obj.as_dict) == obj
    ), "Problem with Interval(**interval.as_dict)"
