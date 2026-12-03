"""The two classifier wrappers share one interface; both are exercised here."""
import os

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from scheme.models import CLASSIFIERS, CatBoost_NLPClassifier, Linear_NLPClassifier


def make(model_type):
    """Fast configurations for tests."""
    if model_type == "catboost":
        return CatBoost_NLPClassifier(iterations=40, learning_rate=0.3)
    return Linear_NLPClassifier()


def features_and_labels(corpus):
    vectorizer = TfidfVectorizer()
    return vectorizer.fit_transform(corpus["text"]), corpus["label"].to_numpy(dtype=object)


@pytest.fixture(params=sorted(CLASSIFIERS))
def model_type(request):
    return request.param


def test_registry_maps_type_names_to_classes():
    assert CLASSIFIERS == {"catboost": CatBoost_NLPClassifier, "logistic_regression": Linear_NLPClassifier}
    assert {cls.file_suffix for cls in CLASSIFIERS.values()} == {"_model.cbm", "_model.joblib"}


def test_multiclass_fit_predict(model_type, topic_corpus):
    X, y = features_and_labels(topic_corpus)
    classifier = make(model_type).fit(X, y)

    assert classifier.problem_type == "multiclass"
    assert classifier.classes_ == ["finance", "music", "sports"]
    predictions = classifier.predict(X)
    # Regression: CatBoost returns a column vector for multiclass, which used to be shown as "['music']".
    assert predictions.shape == (len(y),) and all(isinstance(p, str) for p in predictions)
    assert (predictions == y).mean() > 0.95
    probabilities = classifier.predict_proba(X)
    assert probabilities.shape == (len(y), 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert classifier.n_features_ == X.shape[1]
    assert classifier.feature_importance().shape == (X.shape[1],)


def test_binary_fit_predict(model_type, binary_corpus):
    X, y = features_and_labels(binary_corpus)
    classifier = make(model_type).fit(X, y)

    assert classifier.problem_type == "binary"
    assert classifier.classes_ == ["music", "sports"]
    probabilities = classifier.predict_proba(X)
    assert probabilities.shape == (len(y), 2)
    predicted_from_probabilities = np.array(classifier.classes_, dtype=object)[probabilities.argmax(axis=1)]
    assert (classifier.predict(X) == predicted_from_probabilities).all()


def test_accepts_dense_arrays_and_pandas_string_labels(model_type, binary_corpus):
    """Regression: pandas 3 string columns are Arrow-backed and CatBoost rejects them as labels."""
    X, _ = features_and_labels(binary_corpus)
    labels = binary_corpus["label"].astype("string")
    classifier = make(model_type).fit(X.toarray(), labels)
    assert set(classifier.predict(X.toarray())) <= {"music", "sports"}


def test_numeric_labels_are_handled_as_strings(model_type, binary_corpus):
    X, y = features_and_labels(binary_corpus)
    numeric = np.where(y == "music", 0, 1)
    classifier = make(model_type).fit(X, numeric)
    assert classifier.classes_ == ["0", "1"]
    assert set(classifier.predict(X)) == {"0", "1"}


def test_a_single_label_is_rejected(model_type):
    X = sparse.csr_matrix(np.eye(4, dtype=np.float32))
    with pytest.raises(ValueError, match="two different labels"):
        make(model_type).fit(X, ["same"] * 4)


def test_unfitted_model_refuses_to_predict_or_save(model_type, tmp_path):
    classifier = make(model_type)
    X = sparse.csr_matrix(np.eye(2, dtype=np.float32))
    with pytest.raises(AttributeError, match="not fitted"):
        classifier.predict(X)
    with pytest.raises(AttributeError, match="not fitted"):
        classifier.predict_proba(X)
    with pytest.raises(AttributeError, match="not fitted"):
        _ = classifier.classes_
    with pytest.raises(ValueError, match="No model to save"):
        classifier.save_model(tmp_path / "model.bin")


def test_save_and_load_round_trip(model_type, topic_corpus, tmp_path):
    X, y = features_and_labels(topic_corpus)
    classifier = make(model_type).fit(X, y)
    path = tmp_path / f"saved{classifier.file_suffix}"
    classifier.save_model(path)

    restored = CLASSIFIERS[model_type]().load_model(path)
    assert restored.is_fitted_ and restored.problem_type == "multiclass"
    assert restored.classes_ == classifier.classes_ and restored.n_features_ == classifier.n_features_
    assert np.allclose(restored.predict_proba(X), classifier.predict_proba(X), atol=1e-6)


def test_training_is_reproducible(model_type, topic_corpus):
    X, y = features_and_labels(topic_corpus)
    first = make(model_type).fit(X, y).predict_proba(X)
    second = make(model_type).fit(X, y).predict_proba(X)
    assert np.allclose(first, second)


def test_describe_reports_training_settings(model_type, binary_corpus):
    X, y = features_and_labels(binary_corpus)
    description = make(model_type).fit(X, y).describe()
    assert description["random_seed"] == 42
    assert ("trees" in description) == (model_type == "catboost")


def test_catboost_leaves_no_files_in_the_working_directory(binary_corpus, tmp_path, monkeypatch):
    """Regression: training used to drop a ``catboost_info`` folder wherever the app was started."""
    monkeypatch.chdir(tmp_path)
    X, y = features_and_labels(binary_corpus)
    make("catboost").fit(X, y)
    assert os.listdir(tmp_path) == []


def test_catboost_early_stopping_with_a_validation_set():
    """With labels that cannot be learned, the validation loss stops improving almost immediately."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 10)).astype(np.float32)
    y = rng.choice(["a", "b"], size=300)
    classifier = CatBoost_NLPClassifier(iterations=300, learning_rate=0.5, early_stopping_rounds=5)
    classifier.fit(X[:200], y[:200], eval_set=(X[200:], pd.Series(y[200:])))
    assert classifier.describe()["trees"] < 300
