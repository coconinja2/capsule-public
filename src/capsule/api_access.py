"""Project-wide explicit API spending stop."""
from pathlib import Path


def require_api_enabled():
    if (Path(__file__).resolve().parents[2] / "API_DISABLED").exists():
        raise RuntimeError("Capsule API access is disabled at the user request. No model request was sent.")
