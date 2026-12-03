"""The supervised pages driven through their real widgets (buttons, selectors, uploads)."""
import os

import pandas as pd
import pytest

from scheme import experiments as ex
from scheme import plot_analysis as pa
from scheme import processing as pr
from scheme import training as tr
from tests.helpers import (FINANCE_SENTENCE, MUSIC_SENTENCE, SPORTS_SENTENCE, assert_no_failures, button,
                           has_button, images, messages, open_page, txt, widget)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("nltk_ready")]

ANALYSIS = "st_pages.supervised_classification.data_analysis.run"
TRAINING = "st_pages.supervised_classification.model_training.run"
REALTIME = "st_pages.supervised_classification.real_time_prediction.run"
BATCH = "st_pages.supervised_classification.batch_prediction.run"


def pets_corpus():
    cats = [f"the cat purrs softly and naps indoors on day {i} with whiskers" for i in range(15)]
    dogs = [f"the dog barks loudly and runs outside on day {i} with a leash" for i in range(15)]
    return pd.DataFrame({"text": cats + dogs, "label": ["cat"] * 15 + ["dog"] * 15})


def trained_model(corpus, experiment="News", context="topics", algorithm="logistic_regression"):
    ref = ex.save_dataset(corpus, experiment, context)
    run = tr.run_training(tr.prepare_data(ex.load_dataset(ref)), algorithm)
    ex.save_model_bundle(ref, run.classifier, run.vectorizer, run.metadata)
    return ref


def select(at, key, ref, refs):
    widget(at.selectbox, key).set_value(refs.index(ref)).run()


# ----------------------------------------------------------------------------- model training
def test_training_page_full_flow_with_the_default_algorithm(topic_corpus):
    ref = ex.save_dataset(topic_corpus, "News Topics", "topic classification")
    at = open_page(TRAINING)
    assert [b.label for b in at.button] == ["Load Data"]
    assert "Please load a dataset to proceed." in messages(at)["info"]

    button(at, "Load Data").click().run()
    assert_no_failures(at)
    assert has_button(at, "Start Preprocessing") and not has_button(at, "Train Model")

    button(at, "Start Preprocessing").click().run()
    assert_no_failures(at)
    assert [(metric.label, metric.value) for metric in at.metric] == [("Training Set Size", "96"), ("Test Set Size", "24")]
    assert widget(at.selectbox, "mt_algorithm").value == tr.DEFAULT_ALGORITHM

    button(at, "Train Model").click().run()
    assert_no_failures(at)
    assert any("Logistic Regression model trained" in text for text in messages(at)["success"])
    assert ex.list_models() == [ref]
    bundle = ex.load_model_bundle(ref)
    assert bundle.labels == ["finance", "music", "sports"]
    assert bundle.metadata["experiment"] == "news_topics" and bundle.metadata["metrics"]["accuracy"] >= 0.95

    # Results are kept in the session: they are still there after an unrelated rerun.
    at.run()
    assert any("Logistic Regression model trained" in text for text in messages(at)["success"])
    assert any("Metrics per Label" in block.value for block in at.markdown)


def test_training_page_with_catboost_selected(binary_corpus):
    ref = ex.save_dataset(binary_corpus, "Binary", "music or sports")
    at = open_page(TRAINING, timeout=600)
    button(at, "Load Data").click().run()
    button(at, "Start Preprocessing").click().run()
    widget(at.selectbox, "mt_algorithm").set_value("catboost").run()
    button(at, "Train Model").click().run()

    assert_no_failures(at)
    assert any("CatBoost model trained" in text for text in messages(at)["success"])
    bundle = ex.load_model_bundle(ref)
    assert bundle.model_type == "catboost" and bundle.metadata["model"]["trees"] == 1000
    assert bundle.classifier.n_features_ == len(bundle.vectorizer.vocabulary_)


def test_loading_another_dataset_discards_the_previous_preprocessing(topic_corpus):
    """Regression: after preprocessing dataset A and loading dataset B, "Train Model" trained on A's
    data and saved the result as B's model (wrong labels, wrong vocabulary)."""
    ref_a = ex.save_dataset(topic_corpus, "Alpha", "topics")
    ref_b = ex.save_dataset(pets_corpus(), "Beta", "pets")
    refs = ex.list_datasets()

    at = open_page(TRAINING)
    select(at, "mt_experiment", ref_a, refs)
    button(at, "Load Data").click().run()
    button(at, "Start Preprocessing").click().run()
    button(at, "Train Model").click().run()
    assert ex.load_model_bundle(ref_a).labels == ["finance", "music", "sports"]

    select(at, "mt_experiment", ref_b, refs)
    assert any("selected but not loaded" in text for text in messages(at)["info"])
    button(at, "Load Data").click().run()
    assert not has_button(at, "Train Model")          # nothing prepared for B yet
    assert messages(at)["success"] == []               # A's results are gone
    assert ex.list_models() == [ref_a]

    button(at, "Start Preprocessing").click().run()
    button(at, "Train Model").click().run()
    assert_no_failures(at)
    assert ex.load_model_bundle(ref_b).labels == ["cat", "dog"]
    assert ex.load_model_bundle(ref_a).labels == ["finance", "music", "sports"]


def test_changing_the_test_size_requires_preprocessing_again(topic_corpus):
    ex.save_dataset(topic_corpus, "News", "topics")
    at = open_page(TRAINING)
    button(at, "Load Data").click().run()
    button(at, "Start Preprocessing").click().run()
    assert has_button(at, "Train Model")

    widget(at.slider, "mt_test_size").set_value(0.3).run()
    assert not has_button(at, "Train Model")
    assert any("Run the preprocessing again" in text for text in messages(at)["info"])

    button(at, "Start Preprocessing").click().run()
    assert has_button(at, "Train Model")
    assert [metric.value for metric in at.metric] == ["84", "36"]


def test_unusable_dataset_is_explained_instead_of_crashing():
    """Regression: a label with a single document made the stratified split raise a traceback."""
    data = pd.DataFrame({"text": [f"alpha beta gamma {i}" for i in range(8)] + ["lonely delta"],
                         "label": ["common"] * 8 + ["rare"]})
    ex.save_dataset(data, "Tiny", "imbalanced")
    at = open_page(TRAINING)
    button(at, "Load Data").click().run()
    button(at, "Start Preprocessing").click().run()

    found = messages(at)
    assert found["exception"] == []
    assert any("at least 2 documents" in text and "'rare' (1)" in text for text in found["error"])
    assert not has_button(at, "Train Model")


def test_training_page_without_experiments_points_to_the_analysis_page():
    at = open_page(TRAINING)
    assert any("No experiments found" in text for text in messages(at)["error"])
    assert len(at.button) == 0


# ----------------------------------------------------------------------------- real-time prediction
@pytest.mark.parametrize("sentence, expected", [
    (SPORTS_SENTENCE, "sports"), (MUSIC_SENTENCE, "music"), (FINANCE_SENTENCE, "finance"),
])
def test_real_time_prediction_names_the_class_plainly(topic_corpus, sentence, expected):
    """Regression: multiclass predictions were displayed as "['sports']"."""
    trained_model(topic_corpus)
    at = open_page(REALTIME)
    assert any("Logistic Regression" in caption.value and "test accuracy" in caption.value for caption in at.caption)

    widget(at.text_area, "rt_text").set_value(sentence).run()
    button(at, "Predict").click().run()

    assert_no_failures(at)
    [result] = [text for text in messages(at)["info"] if text.startswith("Predicted Class")]
    assert result.startswith(f"Predicted Class: **{expected}** (Confidence: ") and "[" not in result
    assert messages(at)["warning"] == []


def test_real_time_prediction_warns_about_unknown_vocabulary_and_empty_input(topic_corpus):
    trained_model(topic_corpus)
    at = open_page(REALTIME)
    button(at, "Predict").click().run()
    assert "Please enter text to analyze." in messages(at)["warning"]

    widget(at.text_area, "rt_text").set_value("Zxqv wvut 12345").run()
    button(at, "Predict").click().run()
    assert any("None of the words in this text were seen during training" in text for text in messages(at)["warning"])


def test_real_time_page_uses_a_retrained_model_immediately(topic_corpus):
    ref = trained_model(topic_corpus)
    at = open_page(REALTIME)
    assert any("Logistic Regression" in caption.value for caption in at.caption)

    run = tr.run_training(tr.prepare_data(ex.load_dataset(ref)), "catboost", iterations=30, learning_rate=0.3)
    ex.save_model_bundle(ref, run.classifier, run.vectorizer, run.metadata)
    at.run()
    assert any("CatBoost" in caption.value for caption in at.caption)


def test_model_from_an_older_version_is_flagged(topic_corpus):
    ref = trained_model(topic_corpus)
    ref.metadata_path.unlink()
    at = open_page(REALTIME)
    assert any("earlier version" in text for text in messages(at)["warning"])
    assert has_button(at, "Predict")


def test_inconsistent_model_files_block_prediction(topic_corpus):
    ref = trained_model(topic_corpus)
    other = trained_model(pets_corpus(), "Other", "pets")
    ref.vectorizer_path.write_bytes(other.vectorizer_path.read_bytes())

    at = open_page(REALTIME)
    select(at, "rt_experiment", ref, ex.list_models())
    assert any("please retrain" in text for text in messages(at)["error"])
    assert not has_button(at, "Predict")


# ----------------------------------------------------------------------------- batch prediction
def test_batch_prediction_classifies_uploaded_files(topic_corpus):
    ref = trained_model(topic_corpus)
    at = open_page(BATCH)
    assert not has_button(at, "Run Classification")

    widget(at.file_uploader, "bp_files").set_value([
        txt("sports.txt", SPORTS_SENTENCE),
        txt("music_windows.txt", MUSIC_SENTENCE + " café", encoding="cp1252"),
        txt("blank.txt", "   "),
        txt("finance.txt", FINANCE_SENTENCE),
        txt("gibberish.txt", "zxqv wvut"),
    ]).run()
    button(at, "Run Classification").click().run()

    assert_no_failures(at)
    stored_ref, results = at.session_state["bp_results"]
    assert stored_ref == ref
    assert results["filename"].tolist() == ["sports.txt", "music_windows.txt", "finance.txt", "gibberish.txt"]
    assert results["prediction"].tolist()[:3] == ["sports", "music", "finance"]
    assert results["matched_terms"].tolist()[3] == 0
    warnings = messages(at)["warning"]
    assert any("Skipped 1 empty file" in text and "blank.txt" in text for text in warnings)
    assert any("share no words with the training data" in text for text in warnings)
    assert [b.label for b in at.get("download_button")] == ["Download Predictions"]

    # Regression: the results used to vanish on the next rerun (for instance after downloading).
    at.run()
    assert [b.label for b in at.get("download_button")] == ["Download Predictions"]
    assert len(at.dataframe) == 2


def test_batch_results_belong_to_the_model_that_produced_them(topic_corpus):
    ref = trained_model(topic_corpus)
    other = trained_model(pets_corpus(), "Other", "pets")
    refs = ex.list_models()

    at = open_page(BATCH)
    select(at, "bp_experiment", ref, refs)
    widget(at.file_uploader, "bp_files").set_value([txt("sports.txt", SPORTS_SENTENCE)]).run()
    button(at, "Run Classification").click().run()
    assert len(at.get("download_button")) == 1

    select(at, "bp_experiment", other, refs)
    assert len(at.get("download_button")) == 0  # another model is selected: its page shows no foreign results


def test_batch_page_with_only_empty_files_reports_it(topic_corpus):
    trained_model(topic_corpus)
    at = open_page(BATCH)
    widget(at.file_uploader, "bp_files").set_value([txt("blank.txt", " \n ")]).run()
    button(at, "Run Classification").click().run()
    assert "None of the uploaded files contains text." in messages(at)["error"]
    assert messages(at)["exception"] == []


# ----------------------------------------------------------------------------- experiments analysis
def test_analysis_of_a_saved_experiment(topic_corpus):
    ex.save_dataset(topic_corpus, "News Topics", "topic classification")
    at = open_page(ANALYSIS)
    widget(at.radio, "da_option").set_value("💾 Saved Experiments").run()
    button(at, "Load Selected Experiment").click().run()

    assert_no_failures(at)
    sections = [block.value for block in at.markdown]
    for title in ("### Dataset Overview", "### Label Distribution", "### Text Length Analysis", "### Word Frequency Analysis",
                  "#### Word Cloud - finance", "#### Common Words - sports"):
        assert title in sections
    assert any("120 documents · 3 labels" in caption.value for caption in at.caption)
    assert any("News Topics - topic_classification" in caption.value for caption in at.caption)

    at.run()  # the analysis is still displayed after a rerun
    assert "### Word Frequency Analysis" in [block.value for block in at.markdown]


@pytest.fixture
def analysis_work(monkeypatch):
    """Counts the expensive steps of the dataset analysis: preprocessing passes and word clouds drawn."""
    counts = {"preprocess": 0, "wordcloud": 0}
    preprocess_texts, generate_wordcloud = pr.preprocess_texts, pa.DataAnalyzer.generate_wordcloud

    def counting_preprocess(texts):
        counts["preprocess"] += 1
        return preprocess_texts(texts)

    def counting_wordcloud(self, *args, **kwargs):
        counts["wordcloud"] += 1
        return generate_wordcloud(self, *args, **kwargs)

    monkeypatch.setattr(pr, "preprocess_texts", counting_preprocess)
    monkeypatch.setattr(pa.DataAnalyzer, "generate_wordcloud", counting_wordcloud)
    return counts


def test_analysis_is_computed_once_and_reused_on_reruns(topic_corpus, analysis_work):
    """Regression: every rerun preprocessed the dataset and drew all word clouds again (seconds each time)."""
    ex.save_dataset(topic_corpus, "News Topics", "topic classification")
    at = open_page(ANALYSIS)
    widget(at.radio, "da_option").set_value("💾 Saved Experiments").run()
    button(at, "Load Selected Experiment").click().run()
    assert_no_failures(at)
    assert analysis_work == {"preprocess": 1, "wordcloud": 3}
    assert len(images(at)) == 3  # one word cloud per label

    at.run()
    at.run()
    assert analysis_work == {"preprocess": 1, "wordcloud": 3}
    assert len(images(at)) == 3 and "#### Common Words - sports" in [block.value for block in at.markdown]


def test_analysis_follows_the_dataset_when_its_file_changes(topic_corpus, analysis_work):
    ref = ex.save_dataset(topic_corpus, "News Topics", "topic classification")
    at = open_page(ANALYSIS)
    widget(at.radio, "da_option").set_value("💾 Saved Experiments").run()
    button(at, "Load Selected Experiment").click().run()
    assert any("120 documents · 3 labels" in caption.value for caption in at.caption)

    topic_corpus[topic_corpus["label"] != "finance"].to_csv(ref.dataset_path, index=False)
    changed = ref.dataset_path.stat().st_mtime_ns + 5_000_000_000
    os.utime(ref.dataset_path, ns=(changed, changed))
    at.run()
    assert_no_failures(at)
    assert any("80 documents · 2 labels" in caption.value for caption in at.caption)
    assert analysis_work == {"preprocess": 2, "wordcloud": 5} and len(images(at)) == 2


def test_each_saved_experiment_gets_its_own_analysis(topic_corpus, analysis_work):
    ex.save_dataset(topic_corpus, "News", "topics")
    ex.save_dataset(pets_corpus(), "Pets", "pet detection")
    at = open_page(ANALYSIS)
    widget(at.radio, "da_option").set_value("💾 Saved Experiments").run()
    button(at, "Load Selected Experiment").click().run()
    assert "#### Word Cloud - finance" in [block.value for block in at.markdown]

    widget(at.selectbox, "da_saved_experiment").set_value(1).run()   # browsing keeps the loaded analysis, at no cost
    assert analysis_work == {"preprocess": 1, "wordcloud": 3}
    button(at, "Load Selected Experiment").click().run()
    sections = [block.value for block in at.markdown]
    assert "#### Word Cloud - cat" in sections and "#### Word Cloud - finance" not in sections
    assert analysis_work == {"preprocess": 2, "wordcloud": 5}


def test_common_words_chart_shows_content_words_not_negations():
    rows = ([{"text": f"this film was not good and not funny at all, take {i}", "label": "negative"} for i in range(6)]
            + [{"text": f"a wonderful and moving film, take {i}", "label": "positive"} for i in range(6)])
    ex.save_dataset(pd.DataFrame(rows), "Reviews", "sentiment")
    at = open_page(ANALYSIS)
    widget(at.radio, "da_option").set_value("💾 Saved Experiments").run()
    button(at, "Load Selected Experiment").click().run()

    assert_no_failures(at)
    chart = next(c for c in at.get("plotly_chart") if "da_common_words_negative" in str(c.proto.id))
    assert "film" in chart.proto.spec and '"not"' not in chart.proto.spec


def test_new_experiment_from_uploaded_text_files():
    at = open_page(ANALYSIS)
    assert "Please complete all configuration fields with unique labels." in messages(at)["warning"]
    assert len(at.file_uploader) == 0

    widget(at.text_input, "da_experiment_name").set_value("Pet Detector").run()
    widget(at.text_input, "da_context").set_value("pet detection").run()
    widget(at.text_input, "da_label_0").set_value(" cat ").run()
    widget(at.text_input, "da_label_1").set_value("dog").run()
    assert [uploader.label for uploader in at.file_uploader] == ["Upload cat Files", "Upload dog Files"]
    assert ex.list_datasets() == []  # completing the form must not create anything on disk yet

    corpus = pets_corpus()
    cats = [txt(f"cat{i}.txt", text) for i, text in enumerate(corpus[corpus.label == "cat"]["text"])]
    dogs = [txt(f"dog{i}.txt", text, encoding="cp1252") for i, text in enumerate(corpus[corpus.label == "dog"]["text"])]
    widget(at.file_uploader, "da_files_0").set_value(cats + [txt("empty.txt", "")]).run()
    assert not has_button(at, "Save and Analyze Experiment")  # two categories are needed
    widget(at.file_uploader, "da_files_1").set_value(dogs).run()
    assert any("Skipped 1 empty file" in text for text in messages(at)["warning"])

    button(at, "Save and Analyze Experiment").click().run()
    assert_no_failures(at)
    [ref] = ex.list_datasets()
    assert (ref.experiment, ref.dataset) == ("pet_detector", "pet_detection")
    saved = ex.load_dataset(ref)
    assert saved["label"].value_counts().to_dict() == {"cat": 15, "dog": 15}
    assert any("Experiment saved as: Pet Detector - pet_detection" in text for text in messages(at)["success"])
    assert "#### Word Cloud - cat" in [block.value for block in at.markdown]


def test_duplicate_labels_keep_the_upload_step_closed():
    at = open_page(ANALYSIS)
    widget(at.text_input, "da_experiment_name").set_value("Exp").run()
    widget(at.text_input, "da_context").set_value("ctx").run()
    widget(at.text_input, "da_label_0").set_value("Spam").run()
    widget(at.text_input, "da_label_1").set_value("spam").run()
    assert len(at.file_uploader) == 0
    assert "Please complete all configuration fields with unique labels." in messages(at)["warning"]


def test_new_experiment_from_a_csv_dataset(topic_corpus):
    at = open_page(ANALYSIS)
    widget(at.radio, "da_option").set_value("📑 Upload CSV Dataset").run()
    widget(at.text_input, "da_experiment_name").set_value("CSV News").run()
    widget(at.text_input, "da_context").set_value("topics").run()

    table = topic_corpus.rename(columns={"text": "review", "label": "category"})
    table.insert(0, "id", range(len(table)))
    csv_bytes = table.to_csv(index=False).encode("utf-8")
    widget(at.file_uploader, "da_table_file").set_value(("news.csv", csv_bytes, "text/csv")).run()

    assert_no_failures(at)
    assert widget(at.selectbox, "da_table_text_column").value == "review"      # guessed from the column names
    assert widget(at.selectbox, "da_table_label_column").value == "category"
    assert any("120 labelled documents · 3 labels" in caption.value for caption in at.caption)

    button(at, "Save and Analyze Experiment").click().run()
    assert_no_failures(at)
    [ref] = ex.list_datasets()
    assert ex.load_dataset(ref)["label"].value_counts().to_dict() == {"finance": 40, "music": 40, "sports": 40}
    assert any("Experiment saved as: Csv News - topics" in text for text in messages(at)["success"])


def test_csv_with_a_single_label_value_is_rejected():
    at = open_page(ANALYSIS)
    widget(at.radio, "da_option").set_value("📑 Upload CSV Dataset").run()
    widget(at.text_input, "da_experiment_name").set_value("Bad").run()
    widget(at.text_input, "da_context").set_value("ctx").run()
    widget(at.file_uploader, "da_table_file").set_value(("one.csv", b"text,label\nfirst doc,same\nsecond doc,same\n", "text/csv")).run()
    assert any("at least two different values" in text for text in messages(at)["error"])
    assert not has_button(at, "Save and Analyze Experiment")


def open_csv_upload(name="Exp", context="ctx"):
    at = open_page(ANALYSIS)
    widget(at.radio, "da_option").set_value("📑 Upload CSV Dataset").run()
    widget(at.text_input, "da_experiment_name").set_value(name).run()
    widget(at.text_input, "da_context").set_value(context).run()
    return at


def test_csv_with_an_unquoted_separator_in_the_text_is_reported():
    """Regression: such rows were loaded with texts and labels shifted, without any message."""
    at = open_csv_upload()
    content = b"label,text\npos,fine film\nneg,I liked it, really, a lot\n"
    widget(at.file_uploader, "da_table_file").set_value(("reviews.csv", content, "text/csv")).run()
    found = messages(at)
    assert found["exception"] == []
    assert any("Line 3 of 'reviews.csv' has 4 values" in text and "double quotes" in text for text in found["error"])
    assert not has_button(at, "Save and Analyze Experiment") and ex.list_datasets() == []


def test_pipe_delimited_dataset_is_understood(topic_corpus):
    at = open_csv_upload()
    content = topic_corpus.to_csv(index=False, sep="|").encode("utf-8")
    widget(at.file_uploader, "da_table_file").set_value(("news.csv", content, "text/csv")).run()
    assert_no_failures(at)
    assert [widget(at.selectbox, key).value for key in ("da_table_text_column", "da_table_label_column")] == ["text", "label"]
    assert any("120 labelled documents · 3 labels" in caption.value for caption in at.caption)


def test_single_column_csv_is_rejected_with_the_reason():
    at = open_csv_upload()
    widget(at.file_uploader, "da_table_file").set_value(("one.csv", b"text\nfirst doc\nsecond doc\n", "text/csv")).run()
    assert any("at least two columns" in text for text in messages(at)["error"])
    assert len(at.selectbox) == 0


def test_csv_labels_that_differ_only_by_case_are_pointed_out():
    at = open_csv_upload()
    rows = "".join(f"message number {i},{label}\n" for i, label in enumerate(["Spam", "spam", "ham", "ham"] * 3))
    widget(at.file_uploader, "da_table_file").set_value(("sms.csv", ("text,label\n" + rows).encode(), "text/csv")).run()
    found = messages(at)
    assert found["exception"] == [] and found["error"] == []
    assert any("'Spam' / 'spam'" in text and "separate classes" in text for text in found["warning"])
    assert has_button(at, "Save and Analyze Experiment")  # a warning, not a refusal: the user decides


def test_names_without_letters_or_digits_are_explained():
    """Regression: with every field filled in, the page only repeated "complete all configuration fields"."""
    at = open_csv_upload(name="!!!", context="???")
    warnings = messages(at)["warning"]
    assert "The experiment name must contain at least one letter or digit." in warnings
    assert "The context must contain at least one letter or digit." in warnings
    assert len(at.file_uploader) == 0
