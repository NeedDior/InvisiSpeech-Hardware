import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import invisitrain  # noqa: E402,F401  (puts the receiver on the path)
from invisirx.transcribe import DEFAULT_MODELS, model_files  # noqa: E402

MODEL = "base.en"


@pytest.fixture(scope="session")
def files():
    try:
        return model_files(MODEL, DEFAULT_MODELS, int8=False)
    except FileNotFoundError as e:
        pytest.skip(str(e))
