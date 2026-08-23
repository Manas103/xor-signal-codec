"""Find the compiled extension in build/ without an install step."""

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _find_extension_dir():
    for candidate in (REPO_ROOT / "build", REPO_ROOT / "out", REPO_ROOT):
        if candidate.is_dir() and any(candidate.glob("xorsig_ext*")):
            return candidate
    return None


_EXT_DIR = _find_extension_dir()
if _EXT_DIR is not None:
    sys.path.insert(0, str(_EXT_DIR))


@pytest.fixture(scope="session")
def xorsig():
    if _EXT_DIR is None:
        pytest.skip(
            "xorsig_ext not built. Configure with -DBUILD_PYTHON_BINDING=ON and run nmake."
        )
    import xorsig_ext

    return xorsig_ext
