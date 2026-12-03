"""Every page renders in Streamlit's test harness, and the menu routes to the right page."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import scheme.nav_loading as nav
from tests.helpers import messages, open_page

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


def page_paths():
    paths = []
    for entry in nav.get_pages().values():
        paths += [page["func"] for page in (entry if isinstance(entry, list) else [entry])]
    return paths


@pytest.mark.parametrize("func_path", page_paths())
def test_page_renders_without_exception_on_a_fresh_install(func_path, experiments_home):
    """No experiments, no models, no Ollama: every page must still load and explain what to do."""
    at = open_page(func_path)
    assert messages(at)["exception"] == []
    assert any("main-header" in block.value for block in at.markdown)
    assert not experiments_home.exists()  # opening a page writes nothing to disk


def run_app(monkeypatch, category=None, option=None, cwd=None):
    def fake_option_menu(menu_title, options, **kwargs):
        if menu_title == "Navigation":
            return category or options[0]
        return option or options[0]

    monkeypatch.setattr("streamlit_option_menu.option_menu", fake_option_menu)
    if cwd is not None:
        monkeypatch.chdir(cwd)
    return AppTest.from_file(str(ROOT / "navigation.py"), default_timeout=180).run()


def headers(at):
    return [block.value for block in at.markdown if "main-header" in block.value]


def test_application_starts_on_the_home_page(monkeypatch):
    at = run_app(monkeypatch)
    assert messages(at)["exception"] == []
    assert any("CategorizeAI - Home" in header for header in headers(at))
    assert any('class="footer"' in block.value and "</a></p>" in block.value for block in at.markdown)


def test_application_starts_from_any_working_directory(monkeypatch, tmp_path):
    """Regression: the stylesheet and the model catalog were opened relative to the working directory."""
    at = run_app(monkeypatch, "Zero-Shot Classification", "Batch Prediction", cwd=tmp_path)
    assert messages(at)["exception"] == []
    assert any("Zero-Shot Classification - Batch Prediction" in header for header in headers(at))
    assert any(block.value.startswith("<style>") for block in at.markdown)


@pytest.mark.parametrize("category, option, expected_header", [
    ("Supervised Classification", "Experiments Analysis", "Supervised Classification - Experiments Analysis"),
    ("Supervised Classification", "Model Training", "Supervised Classification - Model Training"),
    ("Supervised Classification", "Real-Time Prediction", "Supervised Classification - Real-Time Prediction"),
    ("Supervised Classification", "Batch Prediction", "Supervised Classification - Batch Prediction"),
    ("Zero-Shot Classification", "Batch Prediction", "Zero-Shot Classification - Batch Prediction"),
    ("LLM Text Classification", "LLM's Management", "LLM Text Classification - Models Management"),
    ("LLM Text Classification", "Batch Prediction", "LLM Text Classification - Batch Prediction"),
])
def test_menu_selection_opens_the_matching_page(monkeypatch, category, option, expected_header):
    at = run_app(monkeypatch, category, option)
    assert messages(at)["exception"] == []
    assert any(expected_header in header for header in headers(at))


def test_label_fields_are_not_shared_between_pages(monkeypatch):
    """Regression: three pages used the widget key "label_0", so a label typed on one page
    appeared on the others."""
    at = run_app(monkeypatch, "Zero-Shot Classification", "Batch Prediction")
    keys_zero_shot = {field.key for field in at.text_input}
    at = run_app(monkeypatch, "LLM Text Classification", "Batch Prediction")
    keys_llm = {field.key for field in at.text_input}
    at = run_app(monkeypatch, "Supervised Classification", "Experiments Analysis")
    keys_supervised = {field.key for field in at.text_input}

    assert keys_zero_shot and keys_llm and keys_supervised
    assert not keys_zero_shot & keys_llm and not keys_zero_shot & keys_supervised and not keys_llm & keys_supervised
