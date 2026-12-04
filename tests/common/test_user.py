from unittest.mock import patch

import pytest
import yaml
from spikeinterface import __version__ as si_version

_CLEAN_INSTALL = {
    "is_dev": False,
    "commit_hash": None,
    "install_path": None,
    "has_local_changes": False,
    "is_stale": False,
    "is_official": True,
}


def _as_install(**facts):
    """Patch the process-wide install to report these facts.

    Each fact is a `cached_property`, so priming the instance dict is how they
    are set, and a test need only name what it exercises. Returns a context
    manager, so a test reads as "with this install, ...".
    """
    from spyglass.utils.git_utils import spyglass_install

    return patch.dict(spyglass_install.__dict__, facts)


@pytest.fixture(autouse=True, scope="module")
def _clean_install(user_env_tbl):
    """Pin the install state for this module.

    Every test here exercises the full-row path: the stored environment, its
    hash, the versions read back out. A dirty install stores none of that, and
    a developer's working tree is dirty by definition, so pinning keeps these
    assertions about `UserEnvironment` rather than about the checkout.

    Cached properties are cleared on both sides so the module neither inherits
    another module's cache nor leaves its own behind.
    """
    cached = ("env", "env_hash", "matching_env_id", "this_env")
    for attr in cached:
        user_env_tbl.__dict__.pop(attr, None)

    with _as_install(**_CLEAN_INSTALL):
        yield

    for attr in cached:
        user_env_tbl.__dict__.pop(attr, None)


def test_user_env(user_env_tbl):
    """Test capture of user environment.

    Tests that 'conda export env' captures the correct version of spikeinterface
    as reported by the package's __version__ attribute. Won't work if conda and
    pip versions differ, because we
    """

    env_dict = user_env_tbl.this_env
    restr_tbl = user_env_tbl & env_dict

    env_id = env_dict["env_id"]
    captured = restr_tbl.get_dep_version("spikeinterface", env_id)[env_id]
    assert captured == si_version, f"Expected {si_version}, got {captured}"

    no_version = restr_tbl.get_dep_version("nonexistent", env_id)[env_id]
    assert no_version == "", "Expected empty string for nonexistent package"


def test_comment_intstall_regex():
    """Test that install line comment is parsed correctly."""
    from spyglass.utils.env_cache import CondaEnvCache

    cache = CondaEnvCache()
    comment = "# (some-package==1.2.3)"
    assert cache._parse_pip_line(comment), f"Failed to parse '{comment}'"


@pytest.mark.parametrize("line", ["torch==2.5.1+cpu", "torch==2.5.1+cu121"])
def test_local_version_label_regex(line):
    """Test that a PEP 440 local version label (PyTorch wheels) is parsed."""
    from spyglass.utils.env_cache import CondaEnvCache

    assert CondaEnvCache()._parse_pip_line(line), f"Failed to parse '{line}'"


def test_editable_path_regex():
    """Test that editable path is parsed correctly."""
    from spyglass.utils.env_cache import CondaEnvCache

    cache = CondaEnvCache()
    comment = "# (some-package==1.2.3)"
    _ = cache._parse_pip_line(comment)  # set up comment for path
    path = "-e /path/to/some-package"
    assert cache._parse_pip_line(path), f"Failed to parse '{path}'"


def test_editable_path_error():
    """Test that an error is raised for an invalid editable path."""
    from spyglass.utils.env_cache import CondaEnvCache

    cache = CondaEnvCache()
    path = "-e /path/to/missing-comment"
    with pytest.raises(ValueError):
        cache._parse_pip_line(path)


def test_parse_fail():
    """Test that parsing returns false for invalid pip line."""
    from spyglass.utils.env_cache import CondaEnvCache

    cache = CondaEnvCache()
    invalid_line = "invalid pip line"
    returned = cache._parse_pip_line(invalid_line)
    assert returned is False, f"Expected False for invalid line, got {returned}"


def test_parse_env_fail(user_env_tbl):
    """Test that an empty dict is returned for an invalid environment."""
    expected = dict()  # Empty dict for invalid environment
    got = user_env_tbl.parse_env_dict("wrong data type")
    assert got == expected, f"Expected {expected}, got {got}"


def test_clear_cache(user_env_tbl):
    """Test that clearing cache returns same env id."""
    pre_env = user_env_tbl.this_env["env_id"]
    # Read it first so `del` has something to clear
    _ = user_env_tbl.matching_env_id
    del user_env_tbl.matching_env_id
    post_env = user_env_tbl.this_env["env_id"]
    assert pre_env == post_env, "Environment should change after clearing cache"


def test_null_increment(user_env_tbl):
    """Test that null increment does not change the environment."""
    new_env_name = "test_null_increment"
    got = user_env_tbl._increment_id(new_env_name)
    assert got == new_env_name, f"Expected {new_env_name}, got {got}"


def test_increment_matches_the_base_literally(user_env_tbl):
    """Suffixes come from ids sharing the base, not from LIKE wildcards.

    `_` matches any one character in LIKE, so `ann_base%` also matched
    `annXbase_07` and the next id jumped to `ann_base_08`.
    """
    rows = [
        {"env_id": "ann_base_00", "env_hash": None, "env": None},
        {"env_id": "annXbase_07", "env_hash": None, "env": None},
    ]
    user_env_tbl.insert(rows, skip_duplicates=True)
    try:
        got = user_env_tbl._increment_id("ann_base_00")
        assert got == "ann_base_01", f"Expected ann_base_01, got {got}"
    finally:
        for row in rows:
            eid = row["env_id"]
            (user_env_tbl & f'env_id="{eid}"').delete(safemode=False)


def test_null_insert_env(user_env_tbl):
    """Test that inserting a new environment skips if exists."""
    env = user_env_tbl.env
    matching_id = user_env_tbl.matching_env_id
    expected = dict(env_id=matching_id)
    got = user_env_tbl.insert_current_env(env)
    assert got == expected, f"Expected {expected}, got {got}"


def test_insert_env(user_env_tbl):
    """Test that inserting a new environment returns the new env id."""
    user_env_tbl.delete(safemode=False)
    assert user_env_tbl.has_matching_env() is False, "Table should be empty"

    user_env_tbl.insert_current_env()
    assert len(user_env_tbl.env) > 0, "Table should not be empty after insert"


def test_write_env_yaml(common):
    """Test that writing the environment to YAML works."""
    user_env_tbl = common.common_user.UserEnvironment()

    _ = user_env_tbl.insert_current_env()
    env_id = user_env_tbl.this_env["env_id"]

    user_env_tbl.write_env_yaml(env_id=env_id)

    with open(f"{env_id}.yaml") as f:
        env_data = yaml.safe_load(f)

    assert (
        env_data["name"] == env_id
    ), f"Expected env name {env_id}, got {env_data['name']}"
