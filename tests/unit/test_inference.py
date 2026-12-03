"""Prediction with a saved model bundle."""
import numpy as np
import pandas as pd
import pytest

from scheme import experiments as ex
from scheme import inference as inf
from scheme import training as tr
from tests.helpers import FINANCE_SENTENCE, MUSIC_SENTENCE, SPORTS_SENTENCE

pytestmark = pytest.mark.usefixtures("nltk_ready")


@pytest.fixture
def bundle(topic_corpus):
    ref = ex.save_dataset(topic_corpus, "topics", "three topics")
    run = tr.run_training(tr.prepare_data(topic_corpus), "logistic_regression")
    ex.save_model_bundle(ref, run.classifier, run.vectorizer, run.metadata)
    return ex.load_model_bundle(ref)


def test_predictions_match_the_most_probable_class(bundle):
    result = inf.predict_texts(bundle, [SPORTS_SENTENCE, MUSIC_SENTENCE, FINANCE_SENTENCE])

    assert result.labels == ["finance", "music", "sports"]
    assert result.predictions == ["sports", "music", "finance"]
    assert result.probabilities.shape == (3, 3)
    assert np.allclose(result.probabilities.sum(axis=1), 1.0)
    for row, prediction, confidence in zip(result.probabilities, result.predictions, result.confidences, strict=True):
        assert result.labels[int(row.argmax())] == prediction and confidence == pytest.approx(row.max())
    assert all(count > 0 for count in result.matched_terms)
    assert result.processed_texts[0].startswith("striker scored")


def test_text_without_known_words_is_flagged(bundle):
    result = inf.predict_texts(bundle, ["12345 !!!", "", "Zxqv wvut plok"])
    assert result.matched_terms.tolist() == [0, 0, 0]
    assert len(set(result.predictions)) == 1  # nothing to go on: every text gets the same answer


def test_empty_input_list(bundle):
    result = inf.predict_texts(bundle, [])
    assert result.predictions == [] and result.probabilities.shape == (0, 3) and len(result.confidences) == 0


def test_predictions_frame_layout(bundle):
    documents = pd.DataFrame({"filename": ["a.txt", "b.txt"], "text": [SPORTS_SENTENCE, MUSIC_SENTENCE]}, index=[7, 9])
    frame = inf.predictions_frame(documents, inf.predict_texts(bundle, documents["text"].tolist()))

    assert list(frame.columns) == ["filename", "text", "processed_text", "prediction", "finance_probability",
                                   "music_probability", "sports_probability", "matched_terms"]
    assert frame["prediction"].tolist() == ["sports", "music"] and frame.index.tolist() == [0, 1]
    assert list(documents.columns) == ["filename", "text"]  # the input frame is left untouched
