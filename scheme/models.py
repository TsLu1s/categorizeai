from typing import Any, List, Optional, Tuple

import joblib
import numpy as np


def _as_labels(y) -> np.ndarray:
    """Labels are always handled as plain strings (never pandas extension arrays)."""
    return np.asarray([str(label) for label in y], dtype=object)


class _NLPClassifier:
    """Shared behaviour of the text classifiers (scikit-learn-like interface).

    Features and labels are passed separately and features may be a SciPy sparse
    matrix (the natural output of a TF-IDF vectorizer), so no dense copy of the
    document-term matrix is ever created.
    """

    model: Any = None
    problem_type: Optional[str] = None
    is_fitted_: bool = False

    def _detect_problem_type(self, y) -> None:
        """
        Automatically detects whether the classification task is binary or multiclass.

        Raises:
            ValueError: If fewer than two distinct labels are present
        """
        unique_labels = np.unique(y)
        if len(unique_labels) < 2:
            raise ValueError("At least two different labels are required to train a classifier.")
        self.problem_type = 'binary' if len(unique_labels) == 2 else 'multiclass'

    @staticmethod
    def _as_features(X) -> Any:
        """Sparse matrices are kept sparse, as 32-bit floats."""
        if hasattr(X, 'tocsr'):
            return X.tocsr().astype(np.float32)
        return X

    def check_is_fitted(self) -> None:
        """
        Checks if the model has been fitted.

        Raises:
            AttributeError: If the model hasn't been fitted yet
        """
        if not self.is_fitted_ or self.model is None:
            raise AttributeError("Model not fitted yet. Call 'fit' first.")

    @property
    def classes_(self) -> List[str]:
        """Class labels in the column order of ``predict_proba``."""
        self.check_is_fitted()
        return [str(label) for label in self.model.classes_]

    def predict(self, X) -> np.ndarray:
        """
        Generate predictions for new data.

        Parameters:
            X (array-like or sparse matrix): Features with the same columns as the training data

        Returns:
            numpy.ndarray: One-dimensional array of predicted class labels (strings)

        Raises:
            AttributeError: If the model hasn't been fitted yet
        """
        self.check_is_fitted()
        predictions = np.asarray(self.model.predict(self._as_features(X))).ravel()
        return _as_labels(predictions)

    def predict_proba(self, X) -> np.ndarray:
        """
        Generate probability predictions for new data.

        Parameters:
            X (array-like or sparse matrix): Features with the same columns as the training data

        Returns:
            numpy.ndarray: Array of shape (n_samples, n_classes); columns follow ``classes_``

        Raises:
            AttributeError: If the model hasn't been fitted yet
        """
        self.check_is_fitted()
        return np.asarray(self.model.predict_proba(self._as_features(X)))


class CatBoost_NLPClassifier(_NLPClassifier):
    """
    A wrapper class for CatBoost specifically designed for NLP classification tasks.

    This classifier automatically detects whether the task is binary or multiclass classification
    and configures CatBoost accordingly. It provides a scikit-learn-like interface for ease of use.

    Parameters:
        verbose (bool, optional): Whether to show training progress. Defaults to False
        iterations (int, optional): Maximum number of trees to build. Defaults to 1000
        learning_rate (float, optional): Learning rate for gradient descent. Defaults to 0.03
        early_stopping_rounds (int, optional): Only used when a validation set is given to ``fit``:
            training stops after this many iterations without improvement. Defaults to 50
        random_seed (int, optional): Seed for reproducible training. Defaults to 42

    Attributes:
        model: The underlying CatBoost model instance
        problem_type (str): Type of classification problem ('binary' or 'multiclass')
        is_fitted_ (bool): Whether the model has been fitted
    """

    model_type = 'catboost'
    file_suffix = '_model.cbm'

    def __init__(self,
                 verbose: bool = False,
                 iterations: int = 1000,
                 learning_rate: Optional[float] = 0.03,
                 early_stopping_rounds: int = 50,
                 random_seed: int = 42):
        self.verbose = verbose
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.early_stopping_rounds = early_stopping_rounds
        self.random_seed = random_seed
        self.model = None
        self.problem_type = None
        self.is_fitted_ = False

    def fit(self, X, y, eval_set: Optional[Tuple[Any, Any]] = None):
        """
        Fits the CatBoost model on the training data.

        Parameters:
            X (array-like or sparse matrix): Training features
            y (array-like): Training labels
            eval_set (tuple, optional): (X_val, y_val) used for early stopping

        Returns:
            self: The fitted classifier
        """
        from catboost import CatBoostClassifier

        y = _as_labels(y)
        self._detect_problem_type(y)

        # Configure CatBoost parameters based on problem type
        params = {
            'iterations': self.iterations,
            'verbose': self.verbose,
            'loss_function': 'Logloss' if self.problem_type == 'binary' else 'MultiClass',
            'random_seed': self.random_seed,
            'allow_writing_files': False,  # no catboost_info/ folder in the working directory
        }
        if self.learning_rate is not None:
            params['learning_rate'] = self.learning_rate

        self.model = CatBoostClassifier(**params)

        if eval_set is not None:
            X_val, y_val = eval_set
            self.model.fit(
                self._as_features(X), y,
                eval_set=(self._as_features(X_val), _as_labels(y_val)),
                early_stopping_rounds=self.early_stopping_rounds,
            )
        else:
            self.model.fit(self._as_features(X), y)

        self.is_fitted_ = True
        return self

    @property
    def n_features_(self) -> int:
        """Number of features the model was trained on."""
        self.check_is_fitted()
        return len(self.model.feature_names_)

    def feature_importance(self) -> np.ndarray:
        """Importance of every feature (CatBoost prediction-value change, sums to 100)."""
        self.check_is_fitted()
        return np.asarray(self.model.get_feature_importance())

    def describe(self) -> dict:
        """Training settings worth recording with the model."""
        self.check_is_fitted()
        return {
            'max_iterations': self.iterations,
            'trees': int(self.model.tree_count_),
            'learning_rate': self.learning_rate,
            'random_seed': self.random_seed,
        }

    def save_model(self, path: str) -> None:
        """Save the model to disk."""
        if self.model is None:
            raise ValueError("No model to save. Model must be fitted first.")
        self.model.save_model(str(path))

    def load_model(self, path: str):
        """Load a saved model from disk."""
        from catboost import CatBoostClassifier

        self.model = CatBoostClassifier()
        self.model.load_model(str(path))
        self.problem_type = 'binary' if len(self.model.classes_) == 2 else 'multiclass'
        self.is_fitted_ = True
        return self


class Linear_NLPClassifier(_NLPClassifier):
    """
    Logistic-regression text classifier with the same interface as ``CatBoost_NLPClassifier``.

    Linear models are the classic strong baseline for sparse TF-IDF features: they train in a
    fraction of a second and their coefficients are directly interpretable.

    Parameters:
        C (float, optional): Inverse regularisation strength. Defaults to 10.0
        max_iter (int, optional): Maximum number of solver iterations. Defaults to 2000
        random_seed (int, optional): Seed for reproducible training. Defaults to 42
    """

    model_type = 'logistic_regression'
    file_suffix = '_model.joblib'

    def __init__(self, C: float = 10.0, max_iter: int = 2000, random_seed: int = 42):
        self.C = C
        self.max_iter = max_iter
        self.random_seed = random_seed
        self.model = None
        self.problem_type = None
        self.is_fitted_ = False

    def fit(self, X, y, eval_set: Optional[Tuple[Any, Any]] = None):
        """
        Fits the logistic regression on the training data (``eval_set`` is accepted for
        interface compatibility and ignored).

        Returns:
            self: The fitted classifier
        """
        from sklearn.linear_model import LogisticRegression

        y = _as_labels(y)
        self._detect_problem_type(y)
        self.model = LogisticRegression(C=self.C, max_iter=self.max_iter, random_state=self.random_seed)
        self.model.fit(self._as_features(X), y)
        self.is_fitted_ = True
        return self

    @property
    def n_features_(self) -> int:
        """Number of features the model was trained on."""
        self.check_is_fitted()
        return int(self.model.n_features_in_)

    def feature_importance(self) -> np.ndarray:
        """Importance of every feature: mean absolute coefficient across classes."""
        self.check_is_fitted()
        return np.abs(self.model.coef_).mean(axis=0)

    def describe(self) -> dict:
        """Training settings worth recording with the model."""
        self.check_is_fitted()
        return {'C': self.C, 'max_iter': self.max_iter, 'random_seed': self.random_seed}

    def save_model(self, path: str) -> None:
        """Save the model to disk."""
        if self.model is None:
            raise ValueError("No model to save. Model must be fitted first.")
        joblib.dump(self.model, str(path))

    def load_model(self, path: str):
        """Load a saved model from disk."""
        self.model = joblib.load(str(path))
        self.problem_type = 'binary' if len(self.model.classes_) == 2 else 'multiclass'
        self.is_fitted_ = True
        return self


CLASSIFIERS = {
    CatBoost_NLPClassifier.model_type: CatBoost_NLPClassifier,
    Linear_NLPClassifier.model_type: Linear_NLPClassifier,
}
