"""Supervised training pipeline: dataset checks, split, features, evaluation, metadata."""
import json

import numpy as np
import pandas as pd
import pytest

from scheme import training as tr
from scheme.models import CLASSIFIERS

pytestmark = pytest.mark.usefixtures("nltk_ready")

FAST = {"catboost": {"iterations": 40, "learning_rate": 0.3}, "logistic_regression": {}}


@pytest.fixture(params=sorted(tr.ALGORITHMS))
def algorithm(request):
    return request.param


def test_algorithm_catalogue_matches_the_classifier_registry():
    assert set(tr.ALGORITHMS) == set(CLASSIFIERS)
    assert tr.DEFAULT_ALGORITHM in tr.ALGORITHMS
    for key, spec in tr.ALGORITHMS.items():
        assert spec.key == key and spec.name and spec.description
        assert {"max_features", "ngram_range"} <= set(spec.vectorizer_params)


# ----------------------------------------------------------------------------- dataset checks
def frame(labels, texts=None):
    texts = texts or [f"document number {i} about topic {label}" for i, label in enumerate(labels)]
    return pd.DataFrame({"text": texts, "label": labels})


@pytest.mark.parametrize("df, test_size, fragment", [
    (pd.DataFrame(columns=["text", "label"]), 0.2, "empty"),
    (None, 0.2, "empty"),
    (pd.DataFrame({"content": ["x"], "label": ["a"]}), 0.2, "no 'text' column"),
    (frame(["a"] * 10), 0.2, "at least two different labels"),
    (frame(["a"] * 9 + ["b"]), 0.2, "at least 2 documents"),
    (frame(["a", "a", "b", "b", "c", "c"]), 0.2, "would not contain"),
])
def test_check_dataset_explains_what_is_wrong(df, test_size, fragment):
    problems = tr.check_dataset(df, test_size)
    assert problems and any(fragment in problem for problem in problems)


def test_check_dataset_accepts_a_usable_dataset(topic_corpus):
    assert tr.check_dataset(topic_corpus, 0.2) == []


def test_drop_duplicates_removes_repeated_text_label_pairs():
    df = frame(["a", "a", "b", "a"], ["same text", " same text ", "same text", "other"])
    cleaned, removed = tr.drop_duplicates(df)
    assert removed == 1
    assert cleaned.to_dict("list") == {"text": ["same text", "same text", "other"], "label": ["a", "b", "a"]}


# ----------------------------------------------------------------------------- split
def test_prepare_data_makes_a_stratified_split(topic_corpus):
    prepared = tr.prepare_data(topic_corpus, test_size=0.25)

    assert (prepared.n_train, prepared.n_test) == (90, 30)
    assert prepared.labels == ["finance", "music", "sports"] and prepared.test_size == 0.25
    assert pd.Series(prepared.y_test).value_counts().to_dict() == {"finance": 10, "music": 10, "sports": 10}
    assert all(text == text.lower() for text in prepared.train_texts)
    assert prepared.duplicates_removed == 0 and prepared.empty_after_preprocessing == 0


def test_prepare_data_is_deterministic(topic_corpus):
    first, second = tr.prepare_data(topic_corpus), tr.prepare_data(topic_corpus)
    assert list(first.test_texts) == list(second.test_texts) and list(first.y_test) == list(second.y_test)


def test_prepare_data_removes_duplicates_before_splitting(topic_corpus):
    doubled = pd.concat([topic_corpus, topic_corpus.head(15)], ignore_index=True)
    prepared = tr.prepare_data(doubled)
    assert prepared.duplicates_removed == 15
    assert prepared.n_train + prepared.n_test == len(topic_corpus)
    assert not set(prepared.train_texts) & set(prepared.test_texts)


def test_prepare_data_counts_documents_left_empty():
    df = frame(["a"] * 6 + ["b"] * 6, [f"alpha beta gamma {w}" for w in "one two six ten red big".split()]
               + [f"delta epsilon zeta {w}" for w in "one two six ten red big".split()])
    df.loc[0, "text"] = "12345 !!! ??"
    assert tr.prepare_data(df, test_size=0.25).empty_after_preprocessing == 1


def test_prepare_data_raises_dataset_error_with_the_reason():
    with pytest.raises(tr.DatasetError, match="at least two different labels"):
        tr.prepare_data(frame(["only"] * 12))
    with pytest.raises(tr.DatasetError, match="empty"):
        tr.prepare_data(pd.DataFrame(columns=["text", "label"]))


def test_prepare_data_accepts_pandas_string_columns(topic_corpus):
    as_strings = topic_corpus.astype("string")
    prepared = tr.prepare_data(as_strings)
    assert prepared.y_train.dtype == object and isinstance(prepared.y_train[0], str)


# ----------------------------------------------------------------------------- features
def test_features_are_fitted_on_the_training_part_only(topic_corpus, algorithm):
    prepared = tr.prepare_data(topic_corpus)
    prepared.test_texts[0] = prepared.test_texts[0] + " zyxwvutsrqp"
    vectorizer, X_train, X_test = tr.build_features(prepared, algorithm)

    assert "zyxwvutsrqp" not in vectorizer.vocabulary_
    assert X_train.shape == (prepared.n_train, len(vectorizer.vocabulary_))
    assert X_test.shape == (prepared.n_test, len(vectorizer.vocabulary_))
    assert X_train.dtype == np.float32 and hasattr(X_train, "tocsr")  # stays sparse


def test_rare_terms_are_kept_for_tiny_datasets():
    labels = ["a"] * 6 + ["b"] * 6
    prepared = tr.prepare_data(frame(labels, [f"unique{i} shared word" for i in range(12)]), test_size=0.25)
    vectorizer, _, _ = tr.build_features(prepared, "logistic_regression")
    assert vectorizer.get_params()["min_df"] == 1
    assert any(term.startswith("unique") for term in vectorizer.vocabulary_)


def test_no_vocabulary_raises_dataset_error():
    df = frame(["a"] * 6 + ["b"] * 6, [f"{i} + {i} = {2 * i}" for i in range(12)])
    prepared = tr.prepare_data(df, test_size=0.25)
    with pytest.raises(tr.DatasetError, match="No usable words"):
        tr.build_features(prepared, "catboost")


# ----------------------------------------------------------------------------- training
def test_the_word_label_in_the_corpus_does_not_misalign_features(topic_corpus, algorithm):
    """Regression for the most damaging original bug: the target column was written into the
    TF-IDF frame under the name "label", overwriting the feature of the same name. The model
    was then trained on one feature fewer than the saved vectorizer produced."""
    assert topic_corpus["text"].str.contains(r"\blabel\b").any()
    run = tr.run_training(tr.prepare_data(topic_corpus), algorithm, **FAST[algorithm])

    assert "label" in run.vectorizer.vocabulary_
    assert run.classifier.n_features_ == len(run.vectorizer.vocabulary_)


def test_run_training_learns_the_separable_corpus(topic_corpus, algorithm):
    run = tr.run_training(tr.prepare_data(topic_corpus), algorithm, **FAST[algorithm])

    assert run.algorithm == algorithm
    assert run.evaluation.metrics["accuracy"] >= 0.95
    assert run.evaluation.labels == ["finance", "music", "sports"]
    assert list(run.top_features.columns) == ["feature", "importance"] and len(run.top_features) == 20
    assert run.top_features["importance"].is_monotonic_decreasing
    assert set(run.top_features["feature"]) <= set(run.vectorizer.vocabulary_)


def test_top_features_refuses_a_model_that_does_not_match_the_vectorizer(topic_corpus):
    run = tr.run_training(tr.prepare_data(topic_corpus), "logistic_regression")

    class OneFeatureShort:
        def feature_importance(self):
            return run.classifier.feature_importance()[:-1]

    with pytest.raises(ValueError, match="disagree on the number of features"):
        tr.top_features(OneFeatureShort(), run.vectorizer)


def test_unknown_algorithm_is_rejected(topic_corpus):
    with pytest.raises(ValueError, match="Unknown algorithm"):
        tr.run_training(tr.prepare_data(topic_corpus), "random_forest")


# ----------------------------------------------------------------------------- evaluation
class ScriptedClassifier:
    """Returns predetermined probabilities so the metrics can be checked by hand."""

    def __init__(self, classes, probabilities):
        self.classes_ = classes
        self._probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, X):
        return self._probabilities

    def predict(self, X):
        return np.asarray(self.classes_, dtype=object)[self._probabilities.argmax(axis=1)]


def test_evaluate_binary_metrics_by_hand():
    y_test = np.array(["ham", "ham", "ham", "spam"], dtype=object)
    classifier = ScriptedClassifier(["ham", "spam"], [[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.4, 0.6]])
    result = tr.evaluate_model(classifier, None, y_test, np.array(["ham"] * 9 + ["spam"], dtype=object))

    assert result.is_binary and result.positive_label == "spam"
    assert result.metrics["accuracy"] == pytest.approx(0.75)
    assert result.metrics["majority_baseline_accuracy"] == pytest.approx(0.75)
    assert result.metrics["roc_auc"] == pytest.approx(2 / 3)
    assert result.confusion.tolist() == [[2, 1], [0, 1]]
    spam = next(row for row in result.per_class if row["label"] == "spam")
    assert (spam["precision"], spam["recall"], spam["support"]) == (pytest.approx(0.5), pytest.approx(1.0), 1)
    assert result.metrics["f1_macro"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert result.metrics["f1_weighted"] == pytest.approx(0.75 * 0.8 + 0.25 * 2 / 3)


def test_evaluate_multiclass_has_no_roc_auc_and_handles_unpredicted_classes():
    y_test = np.array(["a", "b", "c"], dtype=object)
    classifier = ScriptedClassifier(["a", "b", "c"], [[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    result = tr.evaluate_model(classifier, None, y_test, y_test)

    assert not result.is_binary and result.positive_label is None and "roc_auc" not in result.metrics
    assert result.confusion.shape == (3, 3) and result.confusion.sum() == 3
    assert next(row for row in result.per_class if row["label"] == "b")["precision"] == 0.0
    assert sum(row["support"] for row in result.per_class) == 3


def test_metadata_is_json_serialisable_and_complete(topic_corpus, algorithm):
    prepared = tr.prepare_data(topic_corpus, test_size=0.25)
    run = tr.run_training(prepared, algorithm, **FAST[algorithm])
    metadata = json.loads(json.dumps(run.metadata))

    assert metadata["labels"] == ["finance", "music", "sports"]
    assert metadata["data"] == {"n_train": 90, "n_test": 30, "test_size": 0.25, "duplicates_removed": 0, "random_state": 42}
    assert metadata["preprocessing"]["version"] >= 2
    assert metadata["vectorizer"]["n_features"] == len(run.vectorizer.vocabulary_)
    assert metadata["model"]["type"] == algorithm and metadata["model"]["problem_type"] == "multiclass"
    assert metadata["model"]["training_seconds"] >= 0
    assert metadata["metrics"]["accuracy"] == run.evaluation.metrics["accuracy"]
    assert "scikit-learn" in metadata["versions"] and ("catboost" in metadata["versions"]) == (algorithm == "catboost")
