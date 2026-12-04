"""The review controls name the FigPack releases that pyproject pins.

``controls.js`` reports ``FIGPACK_VERSIONS`` when FigPack's API differs, so a
pin bump must update it too. The protocol logic is tested under Node in
``tests/spikesorting/v2/js``.
"""

import json
import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTROLS_JS = REPO_ROOT / "src/spyglass/spikesorting/v2/_review/controls.js"
VERSIONS_LINE = re.compile(
    r"^const FIGPACK_VERSIONS = (\{.*\});$", re.MULTILINE
)


def test_controls_figpack_versions_match_pyproject_pins():
    match = VERSIONS_LINE.search(CONTROLS_JS.read_text())
    assert match, "controls.js must define FIGPACK_VERSIONS as one JSON line"
    recorded = json.loads(match.group(1))

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    extra = project["project"]["optional-dependencies"]
    pins = {
        req.name: str(req.specifier)
        for req in map(Requirement, extra["spikesorting-v2-curation"])
        if req.name.startswith("figpack")
    }
    assert pins == {
        name: f"=={version}" for name, version in recorded.items()
    }, f"Update FIGPACK_VERSIONS in controls.js to the pins {pins}"
