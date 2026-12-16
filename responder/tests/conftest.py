import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from invisitalk.speech import DEFAULT_MODELS, DEFAULT_VOICE  # noqa: E402

HAVE_VOICE = (DEFAULT_MODELS / DEFAULT_VOICE / "tokens.txt").exists()
needs_voice = pytest.mark.skipif(not HAVE_VOICE, reason="voice not downloaded (./fetch_models.sh)")


@pytest.fixture(scope="session")
def tts():
    if not HAVE_VOICE:
        pytest.skip("voice not downloaded (./fetch_models.sh)")
    from invisitalk.speech import Tts
    return Tts(deterministic=True)
