"""Navigation: every menu entry must resolve to a page function."""
import pytest

import home
import scheme.nav_loading as nav


def all_page_paths():
    paths = []
    for category, entry in nav.get_pages().items():
        entries = entry if isinstance(entry, list) else [entry]
        paths += [(category, page.get("name"), page["func"]) for page in entries]
    return paths


def test_menu_structure():
    pages = nav.get_pages()
    assert list(pages) == ["Home", "Supervised Classification", "Zero-Shot Classification", "LLM Text Classification"]
    assert [page["name"] for page in pages["Supervised Classification"]] == [
        "Experiments Analysis", "Model Training", "Real-Time Prediction", "Batch Prediction"]


@pytest.mark.parametrize("category, name, func_path", all_page_paths())
def test_every_menu_entry_resolves_to_a_callable(category, name, func_path):
    function = nav.get_page_function(category, name)
    assert callable(function)
    assert f"{function.__module__}.{function.__name__}" == func_path


def test_unknown_selections_fall_back_to_the_home_page():
    assert nav.get_page_function("No Such Category") is home.run
    assert nav.get_page_function("Supervised Classification", "No Such Page") is home.run
    assert nav.load_module_function("no_such_module.run") is home.run
    assert nav.load_module_function("home.no_such_function") is home.run


def test_unexpected_failure_while_resolving_a_page_falls_back_to_the_home_page(monkeypatch):
    def broken(func_path):
        raise RuntimeError("page module failed to import")

    monkeypatch.setattr(nav, "load_module_function", broken)
    assert nav.get_page_function("Home") is home.run
