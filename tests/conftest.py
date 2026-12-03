"""Shared fixtures for the CategorizeAI test-suite."""
import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import FakeUpload, OllamaStub, make_topic_corpus  # noqa: E402


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="also run tests that download a real Hugging Face model")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip_slow = pytest.mark.skip(reason="needs --run-slow (downloads a real model)")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture(autouse=True)
def experiments_home(tmp_path, monkeypatch):
    """Every test gets its own experiment store, far away from the project tree."""
    path = tmp_path / "experiments"
    monkeypatch.setenv("CATEGORIZEAI_EXPERIMENTS_DIR", str(path))
    return path


@pytest.fixture(autouse=True)
def clean_streamlit_caches():
    """Models and analyses cached by one test must not be served to the next one."""
    import streamlit as st
    # Outside a running app Streamlit logs a notice every time the data cache is touched.
    logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


@pytest.fixture(autouse=True)
def no_real_ollama(monkeypatch):
    """Never talk to an Ollama server running on the developer's machine."""
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:9")  # discard port: connection refused


@pytest.fixture(scope="session")
def nltk_ready():
    """Make sure the NLTK resources exist (downloads them once; skips when offline)."""
    import scheme.processing as pr
    try:
        pr.load_nltk_components()
    except pr.NLTKResourceError as error:
        pytest.skip(f"NLTK resources unavailable: {error}")


@pytest.fixture
def upload():
    """Factory for objects that look like Streamlit uploaded files."""
    return FakeUpload


@pytest.fixture
def topic_corpus() -> pd.DataFrame:
    """Three clearly separable topics; the word "label" appears in the music documents."""
    return make_topic_corpus()


@pytest.fixture
def binary_corpus() -> pd.DataFrame:
    corpus = make_topic_corpus()
    return corpus[corpus["label"].isin(["music", "sports"])].reset_index(drop=True)


@pytest.fixture
def ollama_stub(monkeypatch):
    """A local HTTP server that speaks the subset of the Ollama API the app uses."""
    stub = OllamaStub()
    stub.start()
    monkeypatch.setenv("OLLAMA_HOST", stub.host)
    yield stub
    stub.stop()
