"""Filesystem locations used by the application.

Every path is anchored to the project root instead of the current working
directory, so the app behaves the same no matter where ``streamlit run`` is
launched from.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STYLES_PATH = PROJECT_ROOT / "styles.css"
ZERO_SHOT_MODELS_PATH = PROJECT_ROOT / "st_pages" / "zero_shot" / "zero_shot_models.json"

EXPERIMENTS_ENV_VAR = "CATEGORIZEAI_EXPERIMENTS_DIR"


def experiments_dir() -> Path:
    """Return the folder that stores experiments (datasets and trained models).

    Defaults to ``st_pages/experiments`` inside the project. Set the
    ``CATEGORIZEAI_EXPERIMENTS_DIR`` environment variable to keep experiments
    somewhere else (the test-suite uses this to stay out of the project tree).
    """
    override = os.environ.get(EXPERIMENTS_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return PROJECT_ROOT / "st_pages" / "experiments"
