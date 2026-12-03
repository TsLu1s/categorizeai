"""End-to-end supervised workflow without the UI: dataset -> training -> saved model -> prediction."""
import json

import pandas as pd
import pytest

from scheme import experiments as ex
from scheme import inference as inf
from scheme import text_io
from scheme import training as tr
from tests.helpers import FINANCE_SENTENCE, MUSIC_SENTENCE, SPORTS_SENTENCE, FakeUpload

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("nltk_ready")]

FAST = {"catboost": {"iterations": 60, "learning_rate": 0.3}, "logistic_regression": {}}


def train_and_save(ref, algorithm, test_size=0.2):
    prepared = tr.prepare_data(ex.load_dataset(ref), test_size)
    run = tr.run_training(prepared, algorithm, **FAST[algorithm])
    ex.save_model_bundle(ref, run.classifier, run.vectorizer, {"experiment": ref.experiment, "dataset": ref.dataset, **run.metadata})
    return run


@pytest.mark.parametrize("algorithm", sorted(tr.ALGORITHMS))
def test_multiclass_workflow_from_dataset_to_prediction(topic_corpus, algorithm):
    ref = ex.save_dataset(topic_corpus, "News Topics", "topic classification")
    run = train_and_save(ref, algorithm)
    assert run.evaluation.metrics["accuracy"] >= 0.95

    assert ex.list_models() == [ref]
    bundle = ex.load_model_bundle(ref)
    assert bundle.model_type == algorithm and not bundle.legacy
    assert bundle.metadata["dataset"] == "topic_classification"

    # Regression for the feature misalignment: with the word "label" in the vocabulary the
    # original app answered 'music' (87.6% confident) for this sports sentence.
    result = inf.predict_texts(bundle, [SPORTS_SENTENCE, MUSIC_SENTENCE, FINANCE_SENTENCE])
    assert result.predictions == ["sports", "music", "finance"]
    assert all(confidence > 0.5 for confidence in result.confidences)


@pytest.mark.parametrize("algorithm", sorted(tr.ALGORITHMS))
def test_binary_workflow_reports_roc_auc(binary_corpus, algorithm):
    ref = ex.save_dataset(binary_corpus, "Binary", "music or sports")
    run = train_and_save(ref, algorithm, test_size=0.25)

    assert run.evaluation.is_binary and run.evaluation.positive_label == "sports"
    assert run.evaluation.metrics["roc_auc"] >= 0.95
    saved_metrics = json.loads(ref.metadata_path.read_text())["metrics"]
    assert saved_metrics["accuracy"] == run.evaluation.metrics["accuracy"]  # what is shown is what is stored


def test_retraining_with_another_algorithm_replaces_the_model(topic_corpus):
    ref = ex.save_dataset(topic_corpus, "exp", "topics")
    train_and_save(ref, "catboost")
    assert ref.model_path("catboost").exists()

    train_and_save(ref, "logistic_regression")
    assert not ref.model_path("catboost").exists() and ref.model_path("logistic_regression").exists()
    assert ex.list_models() == [ref] and ex.load_model_bundle(ref).model_type == "logistic_regression"


def test_dataset_built_from_uploaded_text_files(topic_corpus):
    """Files in mixed encodings, one group per label, as the Experiments Analysis page builds them."""
    files_by_label = {}
    for index, row in topic_corpus.iterrows():
        encoding = "cp1252" if index % 2 else "utf-8"
        files_by_label.setdefault(row["label"], []).append(FakeUpload(f"{index}.txt", row["text"] + " café", encoding))
    frame, report = text_io.labelled_frame_from_uploads(files_by_label)
    assert report.loaded == len(topic_corpus) and not report.failed and all("café" in text for text in frame["text"])

    ref = ex.save_dataset(frame, "Uploaded", "topics")
    run = train_and_save(ref, "logistic_regression")
    assert run.evaluation.metrics["accuracy"] >= 0.95


def test_dataset_built_from_a_csv_table(topic_corpus):
    table_bytes = topic_corpus.rename(columns={"text": "body", "label": "category"}).assign(id=range(len(topic_corpus))) \
        .to_csv(index=False, sep=";").encode("utf-8")
    table = text_io.read_table(FakeUpload("news.csv", table_bytes))
    frame = text_io.labelled_frame_from_table(table, "body", "category")

    ref = ex.save_dataset(frame, "CSV experiment", "topics")
    run = train_and_save(ref, "logistic_regression")
    assert run.evaluation.labels == ["finance", "music", "sports"] and run.evaluation.metrics["accuracy"] >= 0.95


def test_labels_named_like_missing_values_survive_the_whole_workflow(binary_corpus):
    """Regression: a label called "None" came back from disk as NaN and training crashed."""
    renamed = binary_corpus.assign(label=binary_corpus["label"].map({"music": "None", "sports": "NA"}))
    ref = ex.save_dataset(renamed, "exp", "odd labels")
    run = train_and_save(ref, "logistic_regression", test_size=0.25)
    assert run.evaluation.labels == ["NA", "None"]
    assert inf.predict_texts(ex.load_model_bundle(ref), [SPORTS_SENTENCE]).predictions == ["NA"]


def test_portuguese_documents_are_classified_using_accented_words():
    """Regression: accented characters were stripped, so "ação" and "aço" style words collapsed."""
    desporto = [f"O avançado marcou um golo no estádio durante a época {i} e o árbitro apitou" for i in range(12)]
    economia = [f"A inflação subiu e o banco aumentou os juros das ações no trimestre {i}" for i in range(12)]
    frame = pd.DataFrame({"text": desporto + economia, "label": ["desporto"] * 12 + ["economia"] * 12})
    ref = ex.save_dataset(frame, "PT", "notícias")
    run = train_and_save(ref, "logistic_regression", test_size=0.25)

    assert {"inflação", "ações", "estádio", "árbitro"} <= set(run.vectorizer.vocabulary_)
    result = inf.predict_texts(ex.load_model_bundle(ref), ["O banco central falou sobre a inflação e os juros"])
    assert result.predictions == ["economia"]
