"""The zero-shot page driven through its widgets, with the Hugging Face pipeline replaced by a double."""
import pytest

import scheme.zero_shot as zs
from tests.helpers import FakeZeroShotPipeline, assert_no_failures, button, messages, open_page, txt, widget

pytestmark = pytest.mark.integration

PAGE = "st_pages.zero_shot.zero_shot_prediction.run"


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Replaces model loading; records how often a model is loaded."""
    pipeline = FakeZeroShotPipeline({"sports": ["goal", "match"], "politics": ["vote", "election"]})
    loads = []

    def load(model_path):
        loads.append(model_path)
        return pipeline

    monkeypatch.setattr(zs, "load_classifier", load)
    pipeline.loads = loads
    return pipeline


def configure(at, labels=("sports", "politics"), context="news topics", files=None):
    for index, label in enumerate(labels):
        widget(at.text_input, f"zs_label_{index}").set_value(label).run()
    widget(at.text_input, "zs_context").set_value(context).run()
    if files is not None:
        widget(at.file_uploader, "zs_files").set_value(files).run()
    return at


FILES = [txt("a.txt", "The goal decided the match."), txt("b.txt", "The election vote was close."), txt("empty.txt", "")]


def test_run_button_is_disabled_until_the_form_is_complete(fake_pipeline):
    at = open_page(PAGE)
    assert button(at, "Run Classification").disabled
    assert "Please upload files and configure labels to run the experiment." in messages(at)["info"]

    configure(at, files=FILES)
    assert not button(at, "Run Classification").disabled
    assert fake_pipeline.loads == []  # nothing is loaded before the user asks for it


def test_classification_flow_and_results(fake_pipeline):
    at = configure(open_page(PAGE), files=FILES)
    button(at, "Run Classification").click().run()

    assert_no_failures(at)
    results = at.session_state["zs_results"]
    assert results["filename"].tolist() == ["a.txt", "b.txt"]
    assert results["prediction"].tolist() == ["sports", "politics"]
    assert list(results.columns) == ["filename", "text", "prediction", "sports_probability", "politics_probability",
                                     "hypothesis_template"]
    assert set(results["hypothesis_template"]) == {"This text is about news topics that is {}."}
    assert fake_pipeline.calls[0]["hypothesis_template"] == "This text is about news topics that is {}."
    assert any("Skipped 1 empty file" in text for text in messages(at)["warning"])
    assert [b.label for b in at.get("download_button")] == ["Download Predictions"]

    at.run()  # results survive a rerun
    assert len(at.get("download_button")) == 1


def test_model_is_loaded_once_and_reused(fake_pipeline):
    """Regression: the model (hundreds of MB to GBs) was reloaded on every click."""
    at = configure(open_page(PAGE), files=FILES)
    button(at, "Run Classification").click().run()
    button(at, "Run Classification").click().run()
    assert len(fake_pipeline.calls) == 2 and len(fake_pipeline.loads) == 1

    second_model = list(zs.load_model_catalog())[1]
    widget(at.selectbox, "zs_model").set_value(second_model).run()
    button(at, "Run Classification").click().run()
    assert fake_pipeline.loads == [entry["path"] for entry in list(zs.load_model_catalog().values())[:2]]


def test_labels_are_trimmed_and_duplicates_block_the_run(fake_pipeline):
    at = configure(open_page(PAGE), labels=(" sports ", "Sports"), files=FILES)
    assert button(at, "Run Classification").disabled
    assert any("unique" in text for text in messages(at)["warning"])

    widget(at.text_input, "zs_label_1").set_value("  politics").run()
    assert not button(at, "Run Classification").disabled
    button(at, "Run Classification").click().run()
    assert fake_pipeline.calls[0]["labels"] == ["sports", "politics"]


def test_custom_template_without_label_placeholder_is_reported(fake_pipeline):
    """Regression: this configuration crashed inside the pipeline with a raw traceback."""
    at = configure(open_page(PAGE), files=FILES)
    widget(at.checkbox, "zs_use_custom").set_value(True).run()
    widget(at.text_input, "zs_custom_template").set_value("This text is about {context}.").run()

    found = messages(at)
    assert found["exception"] == []
    assert any("{label} placeholder" in text for text in found["error"])
    assert button(at, "Run Classification").disabled

    widget(at.text_input, "zs_custom_template").set_value("Topic ({context}): {label}").run()
    button(at, "Run Classification").click().run()
    assert fake_pipeline.calls[0]["hypothesis_template"] == "Topic (news topics): {}"


def test_braces_in_the_context_do_not_break_the_template(fake_pipeline):
    at = configure(open_page(PAGE), context="tags like {urgent}", files=FILES)
    button(at, "Run Classification").click().run()
    assert_no_failures(at)
    template = fake_pipeline.calls[0]["hypothesis_template"]
    assert template.format("sports") == "This text is about tags like {urgent} that is sports."


def test_model_loading_failure_is_shown_as_an_error(monkeypatch):
    def broken(model_path):
        raise OSError("We couldn't connect to 'https://huggingface.co' to load this file")

    monkeypatch.setattr(zs, "load_classifier", broken)
    at = configure(open_page(PAGE), files=FILES)
    button(at, "Run Classification").click().run()

    found = messages(at)
    assert found["exception"] == []
    assert any("Error loading model" in text and "huggingface.co" in text for text in found["error"])
    assert "zs_results" not in at.session_state


def test_failure_during_classification_is_shown_as_an_error(monkeypatch):
    class Exploding(FakeZeroShotPipeline):
        def __call__(self, *args, **kwargs):
            raise RuntimeError("out of memory")

    monkeypatch.setattr(zs, "load_classifier", lambda model_path: Exploding())
    at = configure(open_page(PAGE), files=FILES)
    button(at, "Run Classification").click().run()
    found = messages(at)
    assert found["exception"] == [] and any("out of memory" in text for text in found["error"])


def test_more_labels_can_be_configured(fake_pipeline):
    at = open_page(PAGE)
    widget(at.number_input, "zs_num_labels").set_value(4).run()
    assert sorted(field.key for field in at.text_input if field.key.startswith("zs_label_")) == [
        "zs_label_0", "zs_label_1", "zs_label_2", "zs_label_3"]


def test_a_failed_run_does_not_leave_the_previous_results_on_screen(fake_pipeline, monkeypatch):
    """Regression: after a failure the page showed the error above the results of the earlier run."""
    at = configure(open_page(PAGE), files=FILES)
    button(at, "Run Classification").click().run()
    assert len(at.get("download_button")) == 1

    def broken(model_path):
        raise OSError("network unreachable")

    monkeypatch.setattr(zs, "load_classifier", broken)
    widget(at.selectbox, "zs_model").set_value(list(zs.load_model_catalog())[1]).run()
    assert len(at.get("download_button")) == 1  # choosing another model alone changes nothing
    button(at, "Run Classification").click().run()

    assert any("network unreachable" in text for text in messages(at)["error"])
    assert "zs_results" not in at.session_state and len(at.get("download_button")) == 0


def test_the_page_says_that_long_texts_are_only_partly_read(fake_pipeline):
    at = open_page(PAGE)
    assert any("first 500 tokens" in caption.value for caption in at.caption)
