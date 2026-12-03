"""On-disk experiment store: saved datasets and trained-model artefacts.

Layout (unchanged from earlier versions, plus the metadata file)::

    <experiments dir>/<experiment>/<dataset>.csv
    <experiments dir>/<experiment>/saved_models/<dataset>_model.cbm      (CatBoost)
    <experiments dir>/<experiment>/saved_models/<dataset>_model.joblib   (logistic regression)
    <experiments dir>/<experiment>/saved_models/<dataset>_metadata.json
    <experiments dir>/<experiment>/preprocessing/<dataset>_vectorizer.pkl
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd

from scheme.models import CLASSIFIERS, CatBoost_NLPClassifier
from scheme.paths import experiments_dir
from scheme.text_io import LABEL_COLUMN, TEXT_COLUMN

METADATA_SCHEMA_VERSION = 2
MODEL_SUFFIXES = {model_type: cls.file_suffix for model_type, cls in CLASSIFIERS.items()}
DEFAULT_MODEL_TYPE = CatBoost_NLPClassifier.model_type  # models saved before metadata existed
VECTORIZER_SUFFIX = '_vectorizer.pkl'
METADATA_SUFFIX = '_metadata.json'
TEMPORARY_SUFFIX = '.tmp'  # files being written; never listed as models


class ModelArtifactError(RuntimeError):
    """Raised when saved model files are missing, unreadable or inconsistent."""


@dataclass(frozen=True, order=True)
class ExperimentRef:
    """Identifies one dataset (and the model trained on it) inside an experiment."""
    experiment: str
    dataset: str

    @property
    def display_name(self) -> str:
        return f"{self.experiment.replace('_', ' ').title()} - {self.dataset}"

    @property
    def directory(self) -> Path:
        return experiments_dir() / self.experiment

    @property
    def dataset_path(self) -> Path:
        return self.directory / f"{self.dataset}.csv"

    def model_path(self, model_type: str = DEFAULT_MODEL_TYPE) -> Path:
        return self.directory / 'saved_models' / f"{self.dataset}{MODEL_SUFFIXES[model_type]}"

    @property
    def metadata_path(self) -> Path:
        return self.directory / 'saved_models' / f"{self.dataset}{METADATA_SUFFIX}"

    @property
    def vectorizer_path(self) -> Path:
        return self.directory / 'preprocessing' / f"{self.dataset}{VECTORIZER_SUFFIX}"


@dataclass
class ModelBundle:
    """Everything needed to serve predictions for one trained model."""
    ref: ExperimentRef
    classifier: Any
    vectorizer: Any
    metadata: Dict[str, Any]
    legacy: bool = False

    @property
    def labels(self) -> List[str]:
        return self.classifier.classes_

    @property
    def model_type(self) -> str:
        return self.classifier.model_type


def safe_name(name: str) -> str:
    """Create a safe directory/file name (letters and digits kept, the rest becomes "_")."""
    cleaned = "".join(c if c.isalnum() else "_" for c in (name or "").strip().lower())
    if not any(c.isalnum() for c in cleaned):
        raise ValueError("The name must contain at least one letter or digit.")
    return cleaned


def _experiment_folders() -> List[Path]:
    base = experiments_dir()
    if not base.is_dir():
        return []
    return sorted(path for path in base.iterdir() if path.is_dir())


def list_datasets() -> List[ExperimentRef]:
    """All saved datasets, sorted by experiment then dataset name."""
    return [
        ExperimentRef(folder.name, csv_file.stem)
        for folder in _experiment_folders()
        for csv_file in sorted(folder.glob('*.csv'))
    ]


def list_models() -> List[ExperimentRef]:
    """All datasets that have a trained model, sorted."""
    refs = set()
    for folder in _experiment_folders():
        for suffix in MODEL_SUFFIXES.values():
            for model_file in (folder / 'saved_models').glob(f'*{suffix}'):
                refs.add(ExperimentRef(folder.name, model_file.name[:-len(suffix)]))
    return sorted(refs)


def save_dataset(df: pd.DataFrame, experiment_name: str, context: str) -> ExperimentRef:
    """Save a labelled dataset as CSV inside an experiment.

    The context is used as the file name; an existing file is never
    overwritten (a numeric suffix is appended instead).
    """
    if df is None or df.empty:
        raise ValueError("There is no data to save.")
    experiment = safe_name(experiment_name)
    base_name = safe_name(context)
    folder = experiments_dir() / experiment
    folder.mkdir(parents=True, exist_ok=True)
    index = 0
    while True:
        dataset = f"{base_name}_{index}" if index else base_name
        ref = ExperimentRef(experiment, dataset)
        if not ref.dataset_path.exists():
            df.to_csv(ref.dataset_path, index=False)
            return ref
        index += 1


def load_dataset(ref: ExperimentRef, input_col: str = TEXT_COLUMN, target_col: str = LABEL_COLUMN) -> pd.DataFrame:
    """Load a saved dataset with texts and labels as strings.

    Labels such as "None", "NA" or "null" are kept as written (pandas would
    otherwise turn them into missing values). Rows without text or without a
    label are dropped.
    """
    df = pd.read_csv(ref.dataset_path, dtype=str, keep_default_na=False)
    missing = [column for column in (input_col, target_col) if column not in df.columns]
    if missing:
        raise ValueError(f"The dataset '{ref.dataset}' has no '{', '.join(missing)}' column.")
    df[target_col] = df[target_col].str.strip()
    keep = (df[input_col].str.strip() != '') & (df[target_col] != '')
    return df[keep].reset_index(drop=True)


def _to_jsonable(value: Any) -> Any:
    """Convert numpy scalars/arrays and tuples so ``json`` can serialise them."""
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(item) for item in value]
    if hasattr(value, 'tolist'):  # numpy arrays and numpy scalars
        return value.tolist()
    return value


def save_model_bundle(ref: ExperimentRef, classifier: Any, vectorizer: Any, metadata: Dict[str, Any]) -> None:
    """Persist the classifier, its vectorizer and the training metadata.

    A dataset has one model at a time: a model of another type left over from
    an earlier training run is removed. Everything is first written next to
    its destination under a temporary name, so a failure while saving (a full
    disk, for instance) leaves the previous model untouched. The metadata file
    is put in place last, so its presence marks a complete bundle.
    """
    ref.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    ref.vectorizer_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'schema_version': METADATA_SCHEMA_VERSION, **_to_jsonable(metadata)}
    payload.setdefault('model', {})['type'] = classifier.model_type

    targets = [ref.model_path(classifier.model_type), ref.vectorizer_path, ref.metadata_path]
    temporaries = [path.with_name(path.name + TEMPORARY_SUFFIX) for path in targets]
    try:
        classifier.save_model(str(temporaries[0]))
        joblib.dump(vectorizer, temporaries[1])
        temporaries[2].write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')

        for stale in [ref.metadata_path] + [ref.model_path(model_type) for model_type in MODEL_SUFFIXES]:
            if stale.exists():
                stale.unlink()
        for temporary, target in zip(temporaries, targets, strict=True):
            os.replace(temporary, target)
    finally:
        for temporary in temporaries:
            temporary.unlink(missing_ok=True)


def load_metadata(ref: ExperimentRef) -> Dict[str, Any]:
    """Return the saved training metadata ({} for models trained by older versions)."""
    try:
        metadata = json.loads(ref.metadata_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return metadata if isinstance(metadata, dict) else {}


def model_fingerprint(ref: ExperimentRef) -> Tuple[float, ...]:
    """Modification times of the artefacts; changes whenever a model is retrained."""
    paths = [ref.model_path(model_type) for model_type in MODEL_SUFFIXES] + [ref.vectorizer_path, ref.metadata_path]
    return tuple(path.stat().st_mtime if path.exists() else 0.0 for path in paths)


def load_model_bundle(ref: ExperimentRef) -> ModelBundle:
    """Load a trained model and verify that its parts belong together.

    Raises:
        ModelArtifactError: if files are missing or unreadable, or if the
            vectorizer does not produce the number of features the classifier
            was trained on (predictions would silently be wrong).
    """
    metadata = load_metadata(ref)
    model_type = (metadata.get('model') or {}).get('type')
    if model_type is None:  # no metadata: use whichever model file is present
        model_type = next((kind for kind in MODEL_SUFFIXES if ref.model_path(kind).exists()), DEFAULT_MODEL_TYPE)
    if model_type not in CLASSIFIERS:
        raise ModelArtifactError(f"Unknown model type '{model_type}' in the saved metadata.")
    model_path = ref.model_path(model_type)
    if not model_path.exists():
        raise ModelArtifactError("Model file not found. Please ensure the model has been trained.")
    if not ref.vectorizer_path.exists():
        raise ModelArtifactError("Vectorizer file not found. Please ensure preprocessing artifacts are available.")
    try:
        classifier = CLASSIFIERS[model_type]().load_model(str(model_path))
        vectorizer = joblib.load(ref.vectorizer_path)
        n_vectorizer_features = len(vectorizer.vocabulary_)
    except Exception as error:
        raise ModelArtifactError(f"Error loading model components: {error}") from error

    if classifier.n_features_ != n_vectorizer_features:
        raise ModelArtifactError(
            f"This model expects {classifier.n_features_} features but its vectorizer produces "
            f"{n_vectorizer_features}. It was saved by an earlier version that could misalign "
            "features; please retrain it in the Model Training section."
        )
    return ModelBundle(ref=ref, classifier=classifier, vectorizer=vectorizer,
                       metadata=metadata, legacy=not metadata)
