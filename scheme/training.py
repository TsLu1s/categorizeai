"""Supervised training pipeline: validation, splitting, feature extraction, training, evaluation.

The functions are independent of Streamlit so the exact code path used by the
"Model Training" page can be exercised in tests and scripts.
"""
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split

import scheme.processing as pr
from scheme.models import CLASSIFIERS
from scheme.text_io import LABEL_COLUMN, TEXT_COLUMN

RANDOM_STATE = 42


@dataclass(frozen=True)
class Algorithm:
    """A classifier type together with the TF-IDF settings that suit it."""
    key: str
    name: str
    description: str
    vectorizer_params: Dict[str, Any]


ALGORITHMS: Dict[str, Algorithm] = {
    'logistic_regression': Algorithm(
        key='logistic_regression',
        name='Logistic Regression',
        description='Linear model on word and word-pair TF-IDF features. Trains in seconds.',
        vectorizer_params={'max_features': 20000, 'ngram_range': (1, 2), 'sublinear_tf': True, 'min_df': 2},
    ),
    'catboost': Algorithm(
        key='catboost',
        name='CatBoost',
        description='Gradient-boosted trees on 1- to 3-word TF-IDF features. Slower to train.',
        vectorizer_params={'max_features': 5000, 'ngram_range': (1, 3)},
    ),
}
# Chosen by 3-fold cross-validation on two public benchmarks (movie-review sentiment and
# 4-topic newsgroups): the linear model was 3 to 8 accuracy points ahead of CatBoost and
# trained in well under a second. CatBoost stays available as an option.
DEFAULT_ALGORITHM = 'logistic_regression'
# Below this many training documents, rare terms are kept (min_df=1) so tiny datasets keep a vocabulary.
MIN_DOCUMENTS_FOR_MIN_DF = 50


class DatasetError(ValueError):
    """The dataset cannot be used for training; the message explains why."""


@dataclass
class PreparedData:
    """Preprocessed texts split into a training and a held-out test part."""
    train_texts: np.ndarray
    test_texts: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    labels: List[str]
    test_size: float
    duplicates_removed: int = 0
    empty_after_preprocessing: int = 0

    @property
    def n_train(self) -> int:
        return len(self.train_texts)

    @property
    def n_test(self) -> int:
        return len(self.test_texts)


@dataclass
class EvaluationResult:
    """Held-out performance of a trained classifier."""
    y_true: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray
    labels: List[str]
    metrics: Dict[str, float]
    per_class: List[Dict[str, Any]] = field(default_factory=list)
    confusion: Optional[np.ndarray] = None

    @property
    def is_binary(self) -> bool:
        return len(self.labels) == 2

    @property
    def positive_label(self) -> Optional[str]:
        """For binary problems, the class whose probability is ``y_proba[:, 1]``."""
        return self.labels[1] if self.is_binary else None


@dataclass
class TrainingRun:
    """Everything produced by one training run."""
    algorithm: str
    classifier: Any
    vectorizer: TfidfVectorizer
    evaluation: EvaluationResult
    top_features: pd.DataFrame
    metadata: Dict[str, Any]


def check_dataset(df: pd.DataFrame, test_size: float, input_col: str = TEXT_COLUMN,
                  target_col: str = LABEL_COLUMN) -> List[str]:
    """Return the reasons (if any) why ``df`` cannot be split and trained on."""
    if df is None or df.empty:
        return ["The dataset is empty."]
    missing = [column for column in (input_col, target_col) if column not in df.columns]
    if missing:
        return [f"The dataset has no '{', '.join(missing)}' column."]

    problems = []
    counts = df[target_col].value_counts()
    if len(counts) < 2:
        problems.append("The dataset needs at least two different labels.")
    rare = [f"'{label}' ({count})" for label, count in counts.items() if count < 2]
    if rare:
        problems.append("Every label needs at least 2 documents. Too few for: " + ", ".join(rare) + ".")
    n_test = math.ceil(test_size * len(df))
    n_train = len(df) - n_test
    if len(counts) >= 2 and (n_test < len(counts) or n_train < len(counts)):
        problems.append(
            f"With {len(df)} documents and a test size of {test_size:.0%}, the split would not contain "
            f"every one of the {len(counts)} labels. Add more documents or change the test size."
        )
    return problems


def drop_duplicates(df: pd.DataFrame, input_col: str = TEXT_COLUMN,
                    target_col: str = LABEL_COLUMN) -> Tuple[pd.DataFrame, int]:
    """Remove repeated (text, label) pairs so the same document cannot land in both train and test."""
    key = pd.DataFrame({
        'text': df[input_col].astype(str).str.strip().to_numpy(),
        'label': df[target_col].astype(str).to_numpy(),
    })
    duplicated = key.duplicated(keep='first').to_numpy()
    return df[~duplicated].reset_index(drop=True), int(duplicated.sum())


def prepare_data(df: pd.DataFrame, test_size: float = 0.2, input_col: str = TEXT_COLUMN,
                 target_col: str = LABEL_COLUMN, random_state: int = RANDOM_STATE) -> PreparedData:
    """Clean the texts and make a stratified train/test split.

    Raises:
        DatasetError: if the dataset cannot be split (too few documents or labels).
    """
    if df is not None and not df.empty and all(column in df.columns for column in (input_col, target_col)):
        df, duplicates_removed = drop_duplicates(df, input_col, target_col)
    else:
        duplicates_removed = 0
    problems = check_dataset(df, test_size, input_col, target_col)
    if problems:
        raise DatasetError(" ".join(problems))

    processed = np.asarray(pr.preprocess_texts(df[input_col].tolist()), dtype=object)
    labels = np.asarray([str(label) for label in df[target_col]], dtype=object)

    train_texts, test_texts, y_train, y_test = train_test_split(
        processed, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    return PreparedData(
        train_texts=train_texts, test_texts=test_texts, y_train=y_train, y_test=y_test,
        labels=sorted(set(labels)), test_size=float(test_size), duplicates_removed=duplicates_removed,
        empty_after_preprocessing=int(sum(1 for text in processed if not text)),
    )


def build_features(prepared: PreparedData, algorithm: str = DEFAULT_ALGORITHM) -> Tuple[TfidfVectorizer, Any, Any]:
    """Fit TF-IDF on the training texts only and transform both parts (kept sparse).

    Fitting on the training part alone means nothing about the test documents
    leaks into the features.

    Raises:
        DatasetError: if no vocabulary is left after preprocessing.
    """
    params = dict(ALGORITHMS[algorithm].vectorizer_params)
    if prepared.n_train < MIN_DOCUMENTS_FOR_MIN_DF:
        params.pop('min_df', None)
    vectorizer = TfidfVectorizer(dtype=np.float32, **params)
    try:
        X_train = vectorizer.fit_transform(prepared.train_texts)
    except ValueError as error:
        raise DatasetError(
            "No usable words were found in the training documents after preprocessing "
            "(they may contain only numbers, symbols or stop words)."
        ) from error
    return vectorizer, X_train, vectorizer.transform(prepared.test_texts)


def evaluate_model(classifier: Any, X_test: Any, y_test: np.ndarray, y_train: np.ndarray) -> EvaluationResult:
    """Score a fitted classifier on the held-out test set."""
    labels = classifier.classes_
    y_true = np.asarray(y_test, dtype=object)
    y_pred = classifier.predict(X_test)
    y_proba = classifier.predict_proba(X_test)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = [
        {'label': label, 'precision': float(p), 'recall': float(r), 'f1': float(f), 'support': int(s)}
        for label, p, r, f, s in zip(labels, precision, recall, f1, support, strict=True)
    ]
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average='macro', zero_division=0)

    train_labels, train_counts = np.unique(y_train, return_counts=True)
    majority_label = train_labels[train_counts.argmax()]
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision_weighted': float(weighted[0]),
        'recall_weighted': float(weighted[1]),
        'f1_weighted': float(weighted[2]),
        'precision_macro': float(macro[0]),
        'recall_macro': float(macro[1]),
        'f1_macro': float(macro[2]),
        # Accuracy of always answering the most frequent training label: the bar a useful model must clear.
        'majority_baseline_accuracy': float(np.mean(y_true == majority_label)),
    }
    if len(labels) == 2 and len(set(y_true)) == 2:
        metrics['roc_auc'] = float(roc_auc_score((y_true == labels[1]).astype(int), y_proba[:, 1]))

    return EvaluationResult(
        y_true=y_true, y_pred=y_pred, y_proba=y_proba, labels=labels, metrics=metrics,
        per_class=per_class, confusion=confusion_matrix(y_true, y_pred, labels=labels),
    )


def top_features(classifier: Any, vectorizer: TfidfVectorizer, top_n: int = 20) -> pd.DataFrame:
    """The ``top_n`` most important n-grams of the trained model, most important first."""
    importance = classifier.feature_importance()
    names = vectorizer.get_feature_names_out()
    if len(importance) != len(names):
        raise ValueError("The model and the vectorizer disagree on the number of features.")
    order = np.argsort(importance)[::-1][:top_n]
    return pd.DataFrame({'feature': names[order], 'importance': importance[order]})


def build_metadata(prepared: PreparedData, algorithm: str, classifier: Any, vectorizer: TfidfVectorizer,
                   evaluation: EvaluationResult, training_seconds: float) -> Dict[str, Any]:
    """Describe a training run so that it can be reproduced and audited later."""
    import sklearn

    versions = {'scikit-learn': sklearn.__version__}
    if algorithm == 'catboost':
        import catboost
        versions['catboost'] = catboost.__version__

    params = vectorizer.get_params()
    return {
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'labels': evaluation.labels,
        'data': {
            'n_train': prepared.n_train,
            'n_test': prepared.n_test,
            'test_size': prepared.test_size,
            'duplicates_removed': prepared.duplicates_removed,
            'random_state': RANDOM_STATE,
        },
        'preprocessing': {'version': pr.PREPROCESSING_VERSION, 'stopword_languages': sorted(pr.LANGUAGES)},
        'vectorizer': {
            'type': 'tfidf',
            'max_features': params['max_features'],
            'ngram_range': list(params['ngram_range']),
            'sublinear_tf': params['sublinear_tf'],
            'min_df': params['min_df'],
            'n_features': len(vectorizer.vocabulary_),
        },
        'model': {
            'type': algorithm,
            'name': ALGORITHMS[algorithm].name,
            'problem_type': classifier.problem_type,
            'training_seconds': round(training_seconds, 2),
            **classifier.describe(),
        },
        'metrics': evaluation.metrics,
        'per_class': evaluation.per_class,
        'versions': versions,
    }


def run_training(prepared: PreparedData, algorithm: str = DEFAULT_ALGORITHM, **classifier_params: Any) -> TrainingRun:
    """Build features, train the chosen classifier and evaluate it on the test part."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Choose one of: {', '.join(ALGORITHMS)}.")
    started = time.perf_counter()
    vectorizer, X_train, X_test = build_features(prepared, algorithm)
    classifier = CLASSIFIERS[algorithm](**classifier_params).fit(X_train, prepared.y_train)
    elapsed = time.perf_counter() - started

    evaluation = evaluate_model(classifier, X_test, prepared.y_test, prepared.y_train)
    return TrainingRun(
        algorithm=algorithm,
        classifier=classifier,
        vectorizer=vectorizer,
        evaluation=evaluation,
        top_features=top_features(classifier, vectorizer),
        metadata=build_metadata(prepared, algorithm, classifier, vectorizer, evaluation, elapsed),
    )
