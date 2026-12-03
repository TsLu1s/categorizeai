"""What the pages do when something goes wrong: a clear message for the user, never a traceback.

Each test breaks one thing a real installation can hit (a deleted file, a full
disk, a machine without internet, an Ollama server that answers with an error)
and checks what the page shows.
"""
import pandas as pd
import pytest

from scheme import experiments as ex
from scheme import plot_analysis as pa
from scheme import processing as pr
from scheme import training as tr
from tests.helpers import assert_no_failures, button, has_button, images, messages, open_page, txt, widget

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("nltk_ready")]

ANALYSIS = "st_pages.supervised_classification.data_analysis.run"
TRAINING = "st_pages.supervised_classification.model_training.run"
REALTIME = "st_pages.supervised_classification.real_time_prediction.run"
BATCH = "st_pages.supervised_classification.batch_prediction.run"
ZERO_SHOT = "st_pages.zero_shot.zero_shot_prediction.run"
LLM = "st_pages.llm_classifier.llm_text_classifier.run"
MANAGEMENT = "st_pages.llm_classifier.model_management.run"

NLTK_MESSAGE = "The NLTK resource 'stopwords' is missing and could not be downloaded."


def nltk_missing(*args, **kwargs):
    raise pr.NLTKResourceError(NLTK_MESSAGE)


def explode(*args, **kwargs):
    raise RuntimeError("boom")


def disk_full(*args, **kwargs):
    raise OSError(28, "No space left on device")


def errors(at):
    """The error messages on the page, after checking that nothing surfaced as a traceback."""
    found = messages(at)
    assert found["exception"] == []
    return found["error"]


def headings(at):
    return [block.value for block in at.markdown]


def open_saved_analysis():
    at = open_page(ANALYSIS)
    widget(at.radio, "da_option").set_value("💾 Saved Experiments").run()
    return at


def trained_model(corpus, experiment="News", context="topics"):
    ref = ex.save_dataset(corpus, experiment, context)
    run = tr.run_training(tr.prepare_data(ex.load_dataset(ref)))
    ex.save_model_bundle(ref, run.classifier, run.vectorizer, run.metadata)
    return ref


# ----------------------------------------------------------------------------- experiments analysis
def test_analysis_without_any_saved_experiment():
    at = open_saved_analysis()
    assert any("No experiments found" in text for text in errors(at))
    assert not has_button(at, "Load Selected Experiment")


def test_analysis_on_a_machine_without_language_resources(topic_corpus, monkeypatch):
    ex.save_dataset(topic_corpus, "News", "topics")
    monkeypatch.setattr(pr, "preprocess_texts", nltk_missing)
    at = open_saved_analysis()
    button(at, "Load Selected Experiment").click().run()

    assert errors(at) == [NLTK_MESSAGE]
    assert "### Label Distribution" in headings(at)  # the charts that need no preprocessing are still shown


def test_unexpected_analysis_failure_is_reported(topic_corpus, monkeypatch):
    ex.save_dataset(topic_corpus, "News", "topics")
    monkeypatch.setattr(pa.DataAnalyzer, "plot_label_distribution", explode)
    at = open_saved_analysis()
    button(at, "Load Selected Experiment").click().run()
    assert errors(at) == ["Error in dataset analysis: boom"]


def test_word_charts_are_limited_to_ten_labels():
    rows = [{"text": f"alpha beta gamma delta topic{label} sample{i}", "label": f"label {label:02d}"}
            for label in range(12) for i in range(3)]
    ex.save_dataset(pd.DataFrame(rows), "Many", "labels")
    at = open_saved_analysis()
    button(at, "Load Selected Experiment").click().run()

    assert_no_failures(at)
    assert "Showing the first 10 of 12 labels." in messages(at)["info"]
    assert sum(heading.startswith("#### Word Cloud - ") for heading in headings(at)) == 10
    assert len(images(at)) == 10


def test_label_whose_documents_have_no_words_is_explained():
    rows = ([{"text": f"the striker scored goal number {i}", "label": "sports"} for i in range(5)]
            + [{"text": f"{i}{i} {i * 7} ... !!", "label": "codes"} for i in range(5)])
    ex.save_dataset(pd.DataFrame(rows), "Mixed", "content")
    at = open_saved_analysis()
    button(at, "Load Selected Experiment").click().run()

    assert_no_failures(at)
    assert "No words left for this label after preprocessing." in messages(at)["info"]
    assert len(images(at)) == 1  # only "sports" has a word cloud


def test_dataset_deleted_while_its_analysis_is_displayed(topic_corpus):
    shown = ex.save_dataset(topic_corpus, "Alpha", "topics")
    ex.save_dataset(topic_corpus, "Beta", "topics")
    at = open_saved_analysis()
    button(at, "Load Selected Experiment").click().run()
    assert "### Dataset Overview" in headings(at)

    shown.dataset_path.unlink()
    at.run()
    assert any(text.startswith("Error loading dataset:") for text in errors(at))
    assert "### Dataset Overview" not in headings(at)


def test_dataset_without_labelled_rows_is_reported(topic_corpus):
    ref = ex.save_dataset(topic_corpus, "News", "topics")
    ref.dataset_path.write_text("text,label\n,\n", encoding="utf-8")
    at = open_saved_analysis()
    button(at, "Load Selected Experiment").click().run()
    assert errors(at) == ["The selected dataset contains no labelled documents."]


def configure_file_upload(at, labels=("cat", "dog")):
    widget(at.text_input, "da_experiment_name").set_value("Pets").run()
    widget(at.text_input, "da_context").set_value("pet detection").run()
    for index, label in enumerate(labels):
        widget(at.text_input, f"da_label_{index}").set_value(label).run()
    return at


def test_uploads_where_only_one_category_contains_text():
    at = configure_file_upload(open_page(ANALYSIS))
    widget(at.file_uploader, "da_files_0").set_value([txt("a.txt", "the cat purrs"), txt("b.txt", "the cat naps")]).run()
    widget(at.file_uploader, "da_files_1").set_value([txt("blank.txt", "   ")]).run()

    assert "At least two categories need files that contain text." in errors(at)
    assert not has_button(at, "Save and Analyze Experiment")


def test_failure_while_saving_a_new_experiment_is_reported(monkeypatch):
    at = configure_file_upload(open_page(ANALYSIS))
    widget(at.file_uploader, "da_files_0").set_value([txt("a.txt", "the cat purrs"), txt("b.txt", "the cat naps")]).run()
    widget(at.file_uploader, "da_files_1").set_value([txt("c.txt", "the dog barks"), txt("d.txt", "the dog runs")]).run()
    monkeypatch.setattr(ex, "save_dataset", disk_full)
    button(at, "Save and Analyze Experiment").click().run()

    assert any("Error saving dataset" in text and "No space left on device" in text for text in errors(at))
    assert messages(at)["success"] == [] and "### Dataset Overview" not in headings(at)


def open_csv_upload(content: bytes):
    at = open_page(ANALYSIS)
    widget(at.radio, "da_option").set_value("📑 Upload CSV Dataset").run()
    widget(at.text_input, "da_experiment_name").set_value("Exp").run()
    widget(at.text_input, "da_context").set_value("ctx").run()
    widget(at.file_uploader, "da_table_file").set_value(("data.csv", content, "text/csv")).run()
    return at


def test_choosing_the_same_column_for_text_and_label_is_refused():
    at = open_csv_upload(b"a,b\nfirst document,x\nsecond document,y\n")
    assert [widget(at.selectbox, key).value for key in ("da_table_text_column", "da_table_label_column")] == ["a", "b"]
    widget(at.selectbox, "da_table_label_column").set_value("a").run()

    assert "The text column and the label column must be different." in messages(at)["warning"]
    assert errors(at) == [] and not has_button(at, "Save and Analyze Experiment")


def test_a_label_column_with_too_many_values_raises_a_question():
    rows = "".join(f"document number {i},{i}\n" for i in range(60))
    at = open_csv_upload(("text,identifier\n" + rows).encode())
    assert any("60 different values" in text for text in messages(at)["warning"])
    assert errors(at) == []


def test_empty_csv_file_is_reported():
    at = open_csv_upload(b"\n\n")
    assert errors(at) == ["'data.csv' is empty."]
    assert len(at.selectbox) == 0


# ----------------------------------------------------------------------------- model training
def test_dataset_removed_before_it_is_loaded_for_training(topic_corpus):
    ref = ex.save_dataset(topic_corpus, "News", "topics")
    at = open_page(TRAINING)
    ref.dataset_path.unlink()
    button(at, "Load Data").click().run()

    assert any("No experiments found" in text for text in errors(at))
    assert not has_button(at, "Start Preprocessing")


def test_dataset_file_with_the_wrong_columns_cannot_be_loaded_for_training(topic_corpus):
    """A CSV copied by hand into the experiments folder is listed, but it may not have the expected columns."""
    ref = ex.save_dataset(topic_corpus, "News", "topics")
    ref.dataset_path.write_text("content,category\nsome text,a\nother text,b\n", encoding="utf-8")
    at = open_page(TRAINING)
    button(at, "Load Data").click().run()

    assert errors(at) == ["Error loading dataset: The dataset 'topics' has no 'text, label' column."]
    assert "Please load a dataset to proceed." in messages(at)["info"]
    assert not has_button(at, "Start Preprocessing")


def test_training_page_with_a_dataset_that_has_no_rows(topic_corpus):
    ref = ex.save_dataset(topic_corpus, "News", "topics")
    ref.dataset_path.write_text("text,label\n", encoding="utf-8")
    at = open_page(TRAINING)
    button(at, "Load Data").click().run()
    assert errors(at) == ["The selected dataset contains no labelled documents."]
    assert not has_button(at, "Start Preprocessing")


def test_split_summary_mentions_duplicates_and_documents_without_words(topic_corpus):
    extra = pd.DataFrame({"text": [topic_corpus.loc[0, "text"], "12345 67890 !!"],
                          "label": [topic_corpus.loc[0, "label"], "music"]})
    ex.save_dataset(pd.concat([topic_corpus, extra], ignore_index=True), "News", "topics")
    at = open_page(TRAINING)
    button(at, "Load Data").click().run()
    button(at, "Start Preprocessing").click().run()

    assert_no_failures(at)
    captions = [caption.value for caption in at.caption]
    assert any("1 duplicated document(s) were removed before splitting" in caption for caption in captions)
    assert any("1 document(s) have no words left after preprocessing." in caption for caption in captions)


def test_dataset_without_any_usable_word_cannot_be_trained():
    rows = [{"text": f"{i} {i * 3} {i * 11}", "label": "even" if i % 2 == 0 else "odd"} for i in range(1, 21)]
    ex.save_dataset(pd.DataFrame(rows), "Numbers", "parity")
    at = open_page(TRAINING)
    button(at, "Load Data").click().run()
    button(at, "Start Preprocessing").click().run()
    assert any("20 document(s) have no words left" in caption.value for caption in at.caption)

    button(at, "Train Model").click().run()
    assert any("No usable words were found" in text for text in errors(at))
    assert messages(at)["success"] == [] and ex.list_models() == []


def test_unexpected_training_failure_is_reported_and_nothing_is_saved(topic_corpus, monkeypatch):
    ex.save_dataset(topic_corpus, "News", "topics")
    at = open_page(TRAINING)
    button(at, "Load Data").click().run()
    button(at, "Start Preprocessing").click().run()
    monkeypatch.setattr(tr, "run_training", explode)
    button(at, "Train Model").click().run()

    assert errors(at) == ["Error training model: boom"]
    assert messages(at)["success"] == [] and ex.list_models() == []


def test_failure_while_saving_the_model_is_reported(topic_corpus, monkeypatch):
    ex.save_dataset(topic_corpus, "News", "topics")
    at = open_page(TRAINING)
    button(at, "Load Data").click().run()
    button(at, "Start Preprocessing").click().run()
    monkeypatch.setattr(ex, "save_model_bundle", disk_full)
    button(at, "Train Model").click().run()

    assert any("Error saving model artifacts" in text and "No space left on device" in text for text in errors(at))
    assert messages(at)["success"] == []  # a model that could not be saved is not announced as trained


def test_preprocessing_on_a_machine_without_language_resources(topic_corpus, monkeypatch):
    ex.save_dataset(topic_corpus, "News", "topics")
    at = open_page(TRAINING)
    button(at, "Load Data").click().run()
    monkeypatch.setattr(pr, "preprocess_texts", nltk_missing)
    button(at, "Start Preprocessing").click().run()
    assert errors(at) == [NLTK_MESSAGE] and not has_button(at, "Train Model")


# ----------------------------------------------------------------------------- prediction pages
@pytest.mark.parametrize("failure, expected", [
    (nltk_missing, NLTK_MESSAGE),
    (explode, "Error predicting text: boom"),
])
def test_real_time_prediction_failures_are_reported(topic_corpus, monkeypatch, failure, expected):
    trained_model(topic_corpus)
    at = open_page(REALTIME)
    widget(at.text_area, "rt_text").set_value("The striker scored a late goal.").run()
    monkeypatch.setattr(pr, "preprocess_texts", failure)
    button(at, "Predict").click().run()

    assert errors(at) == [expected]
    assert "### Result Analysis" not in headings(at)


@pytest.mark.parametrize("failure, expected", [
    (nltk_missing, NLTK_MESSAGE),
    (explode, "Error processing batch: boom"),
])
def test_batch_prediction_failures_are_reported(topic_corpus, monkeypatch, failure, expected):
    trained_model(topic_corpus)
    at = open_page(BATCH)
    widget(at.file_uploader, "bp_files").set_value([txt("a.txt", "The striker scored a late goal.")]).run()
    monkeypatch.setattr(pr, "preprocess_texts", failure)
    button(at, "Run Classification").click().run()

    assert errors(at) == [expected]
    assert "bp_results" not in at.session_state and len(at.get("download_button")) == 0


def test_batch_page_refuses_a_model_whose_files_do_not_belong_together(topic_corpus):
    ref = trained_model(topic_corpus)
    ref.vectorizer_path.write_bytes(b"not a vectorizer")
    at = open_page(BATCH)
    assert any("Error loading model components" in text for text in errors(at))
    assert len(at.file_uploader) == 0  # nothing can be classified with a broken model


def test_zero_shot_run_with_only_empty_files(monkeypatch):
    import scheme.zero_shot as zs
    loads = []
    monkeypatch.setattr(zs, "load_classifier", lambda path: loads.append(path))
    at = open_page(ZERO_SHOT)
    for index, label in enumerate(("sports", "politics")):
        widget(at.text_input, f"zs_label_{index}").set_value(label).run()
    widget(at.text_input, "zs_context").set_value("news topics").run()
    widget(at.file_uploader, "zs_files").set_value([txt("blank.txt", " \n ")]).run()
    button(at, "Run Classification").click().run()

    assert errors(at) == ["None of the uploaded files contains text."]
    assert loads == []  # no model is loaded when there is nothing to classify


# ----------------------------------------------------------------------------- Ollama pages
@pytest.mark.parametrize("page", [LLM, MANAGEMENT])
def test_ollama_answering_with_an_error_is_shown(ollama_stub, page):
    ollama_stub.tags_error = "internal failure while listing models"
    at = open_page(page)
    assert any("Error fetching models from Ollama: internal failure while listing models" in text for text in errors(at))


def test_duplicate_llm_labels_are_pointed_out(ollama_stub):
    at = open_page(LLM)
    widget(at.text_input, "llm_label_0").set_value("spam").run()
    widget(at.text_input, "llm_label_1").set_value(" Spam ").run()
    assert "Label names must be unique (ignoring upper/lower case)." in messages(at)["warning"]
    assert button(at, "Run Classification").disabled


def test_download_request_while_ollama_is_not_running():
    at = open_page(MANAGEMENT)
    widget(at.text_input, "llm_pull_model_name").set_value("llama3.2")
    button(at, "Download").click().run()
    assert any("Ollama is not reachable at http://127.0.0.1:9" in text and "start Ollama first" in text
               for text in errors(at))
    assert messages(at)["success"] == []


def test_management_page_when_no_model_is_installed(ollama_stub):
    ollama_stub.models = []
    at = open_page(MANAGEMENT)
    assert_no_failures(at)
    assert "No models currently installed. Enter a model name above to download one." in messages(at)["info"]
    assert len(at.expander) == 0
