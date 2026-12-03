"""Prediction with a trained supervised model (shared by real-time and batch pages)."""
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import pandas as pd

import scheme.processing as pr
from scheme.experiments import ModelBundle
from scheme.text_io import TEXT_COLUMN


@dataclass
class PredictionResult:
    """Predictions for a list of texts."""
    labels: List[str]                 # class order of the probability columns
    predictions: List[str]            # predicted label per text
    probabilities: np.ndarray         # shape (n_texts, n_labels)
    processed_texts: List[str]        # preprocessed version of each text
    matched_terms: np.ndarray         # per text: how many known vocabulary terms it contains

    @property
    def confidences(self) -> np.ndarray:
        """Probability of the predicted class for each text."""
        if len(self.predictions) == 0:
            return np.zeros(0)
        return self.probabilities.max(axis=1)


def predict_texts(bundle: ModelBundle, texts: Sequence[str]) -> PredictionResult:
    """Classify raw texts with a trained model.

    The predicted label is the class with the highest probability, so the label
    and the reported confidence can never disagree. ``matched_terms`` is 0 for
    a text that shares no vocabulary with the training data: its prediction
    only reflects the class frequencies and should not be trusted.
    """
    labels = bundle.labels
    texts = list(texts)
    if not texts:
        return PredictionResult(labels, [], np.zeros((0, len(labels))), [], np.zeros(0, dtype=int))

    processed = pr.preprocess_texts(texts)
    features = bundle.vectorizer.transform(processed)
    probabilities = bundle.classifier.predict_proba(features)
    predictions = [labels[index] for index in probabilities.argmax(axis=1)]
    matched_terms = np.asarray(features.getnnz(axis=1)).ravel().astype(int)
    return PredictionResult(labels, predictions, probabilities, processed, matched_terms)


def predictions_frame(documents: pd.DataFrame, result: PredictionResult,
                      input_col: str = TEXT_COLUMN) -> pd.DataFrame:
    """Combine the input documents with their predictions for display and export."""
    df = documents.reset_index(drop=True).copy()
    df['processed_text'] = result.processed_texts
    df['prediction'] = result.predictions
    for position, label in enumerate(result.labels):
        df[f'{label}_probability'] = result.probabilities[:, position]
    df['matched_terms'] = result.matched_terms
    return df
