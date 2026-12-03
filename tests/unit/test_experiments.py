"""The on-disk experiment store: datasets, model bundles and their consistency checks."""
import json
import os
import time

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from scheme import experiments as ex
from scheme import paths
from scheme.models import Linear_NLPClassifier


def tiny_dataset():
    return pd.DataFrame({"text": ["cats purr", "dogs bark", "cats nap", "dogs run"], "label": ["cat", "dog", "cat", "dog"]})


def fitted_parts(texts=("cats purr softly", "dogs bark loudly", "cats nap often", "dogs run fast"),
                 labels=("cat", "dog", "cat", "dog")):
    vectorizer = TfidfVectorizer()
    features = vectorizer.fit_transform(texts)
    return Linear_NLPClassifier().fit(features, labels), vectorizer


# ----------------------------------------------------------------------------- locations
def test_experiments_dir_honours_the_environment_variable(experiments_home, monkeypatch):
    assert paths.experiments_dir() == experiments_home
    monkeypatch.delenv(paths.EXPERIMENTS_ENV_VAR)
    assert paths.experiments_dir() == paths.PROJECT_ROOT / "st_pages" / "experiments"


def test_project_files_are_located_independently_of_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert paths.STYLES_PATH.is_file()
    assert paths.ZERO_SHOT_MODELS_PATH.is_file()


def test_listing_does_not_create_directories(experiments_home):
    """Regression: merely opening a page used to create ``st_pages/experiments``."""
    assert ex.list_datasets() == [] and ex.list_models() == []
    assert not experiments_home.exists()


# ----------------------------------------------------------------------------- names
@pytest.mark.parametrize("name, expected", [
    ("News Classification v1", "news_classification_v1"),
    ("  Fake/News?  ", "fake_news_"),
    ("../../etc/passwd", "______etc_passwd"),
    ("Análise de Sentimento", "análise_de_sentimento"),
])
def test_safe_name(name, expected):
    assert ex.safe_name(name) == expected


@pytest.mark.parametrize("name", ["", "   ", "???", None])
def test_safe_name_rejects_names_without_letters_or_digits(name):
    with pytest.raises(ValueError):
        ex.safe_name(name)


# ----------------------------------------------------------------------------- datasets
def test_save_dataset_never_overwrites_and_lists_sorted(experiments_home):
    first = ex.save_dataset(tiny_dataset(), "Pets Study", "pet detection")
    second = ex.save_dataset(tiny_dataset(), "Pets Study", "pet detection")
    other = ex.save_dataset(tiny_dataset(), "Another One", "topic")

    assert (first.experiment, first.dataset) == ("pets_study", "pet_detection")
    assert second.dataset == "pet_detection_1"
    assert first.dataset_path == experiments_home / "pets_study" / "pet_detection.csv"
    assert ex.list_datasets() == [other, first, second]
    assert first.display_name == "Pets Study - pet_detection"


def test_save_dataset_rejects_empty_data():
    with pytest.raises(ValueError, match="no data"):
        ex.save_dataset(pd.DataFrame(columns=["text", "label"]), "exp", "ctx")


def test_load_dataset_keeps_labels_that_pandas_treats_as_missing():
    """Regression: labels such as "None" or "NA" were read back as NaN and broke training."""
    data = pd.DataFrame({"text": ["a b c", "d e f", "g h i", "j k l"], "label": ["None", "NA", "null", "1"]})
    ref = ex.save_dataset(data, "exp", "ctx")
    loaded = ex.load_dataset(ref)
    assert loaded["label"].tolist() == ["None", "NA", "null", "1"]
    assert all(isinstance(label, str) for label in loaded["label"])


def test_load_dataset_drops_rows_without_text_or_label(experiments_home):
    folder = experiments_home / "exp"
    folder.mkdir(parents=True)
    (folder / "ctx.csv").write_text('text,label\n"good text", pos \n"   ",pos\n"orphan",\n', encoding="utf-8")
    loaded = ex.load_dataset(ex.ExperimentRef("exp", "ctx"))
    assert loaded.to_dict("list") == {"text": ["good text"], "label": ["pos"]}


def test_load_dataset_reports_missing_columns(experiments_home):
    folder = experiments_home / "exp"
    folder.mkdir(parents=True)
    (folder / "bad.csv").write_text("content,category\nx,y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="text, label"):
        ex.load_dataset(ex.ExperimentRef("exp", "bad"))


# ----------------------------------------------------------------------------- model bundles
def test_model_bundle_round_trip_with_metadata():
    ref = ex.save_dataset(tiny_dataset(), "exp", "pets")
    classifier, vectorizer = fitted_parts()
    ex.save_model_bundle(ref, classifier, vectorizer, {"metrics": {"accuracy": np.float64(0.75)}, "labels": np.array(["cat", "dog"])})

    assert ex.list_models() == [ref]
    bundle = ex.load_model_bundle(ref)
    assert bundle.labels == ["cat", "dog"] and bundle.model_type == "logistic_regression" and not bundle.legacy
    assert bundle.metadata["schema_version"] == ex.METADATA_SCHEMA_VERSION
    assert bundle.metadata["metrics"]["accuracy"] == 0.75 and bundle.metadata["labels"] == ["cat", "dog"]
    assert bundle.metadata["model"]["type"] == "logistic_regression"
    probabilities = bundle.classifier.predict_proba(bundle.vectorizer.transform(["cats purr"]))
    assert probabilities.shape == (1, 2) and probabilities[0, 0] > 0.5


def test_failed_save_keeps_the_previous_model_and_leaves_no_temporary_files(monkeypatch):
    """Regression: the old model was deleted before the new one was written, so a failed save lost both."""
    ref = ex.save_dataset(tiny_dataset(), "exp", "pets")
    classifier, vectorizer = fitted_parts()
    ex.save_model_bundle(ref, classifier, vectorizer, {"metrics": {"accuracy": 0.75}})
    before = ex.model_fingerprint(ref)
    real_dump, written = ex.joblib.dump, []

    def disk_fills_up_while_saving_the_vectorizer(value, path, *args, **kwargs):
        """The model file is written; the disk is full when the vectorizer follows."""
        if str(path).endswith(ex.VECTORIZER_SUFFIX + ex.TEMPORARY_SUFFIX):
            raise OSError(28, "No space left on device")
        written.append(str(path))
        return real_dump(value, path, *args, **kwargs)

    retrained, new_vectorizer = fitted_parts(texts=("cats sleep", "dogs fetch", "cats climb", "dogs dig"))
    with monkeypatch.context() as patched, pytest.raises(OSError, match="No space left"):
        patched.setattr(ex.joblib, "dump", disk_fills_up_while_saving_the_vectorizer)
        ex.save_model_bundle(ref, retrained, new_vectorizer, {"metrics": {"accuracy": 0.99}})
    assert len(written) == 1 and written[0].endswith(ex.TEMPORARY_SUFFIX)  # the failure came after a file was written

    assert ex.model_fingerprint(ref) == before
    bundle = ex.load_model_bundle(ref)
    assert bundle.metadata["metrics"]["accuracy"] == 0.75 and not bundle.legacy
    assert "purr" in bundle.vectorizer.vocabulary_
    leftovers = [path.name for path in ref.directory.rglob("*") if path.name.endswith(ex.TEMPORARY_SUFFIX)]
    assert leftovers == []


def test_files_being_written_are_not_listed_as_models():
    ref = ex.save_dataset(tiny_dataset(), "exp", "pets")
    folder = ref.model_path().parent
    folder.mkdir(parents=True)
    for suffix in ex.MODEL_SUFFIXES.values():
        (folder / f"pets{suffix}{ex.TEMPORARY_SUFFIX}").write_bytes(b"partial")
    assert ex.list_models() == []


def test_bundle_without_metadata_is_flagged_as_legacy():
    ref = ex.save_dataset(tiny_dataset(), "exp", "pets")
    classifier, vectorizer = fitted_parts()
    ex.save_model_bundle(ref, classifier, vectorizer, {})
    ref.metadata_path.unlink()

    bundle = ex.load_model_bundle(ref)
    assert bundle.legacy and bundle.metadata == {} and bundle.labels == ["cat", "dog"]


def test_corrupt_metadata_is_treated_as_missing():
    ref = ex.save_dataset(tiny_dataset(), "exp", "pets")
    classifier, vectorizer = fitted_parts()
    ex.save_model_bundle(ref, classifier, vectorizer, {})
    ref.metadata_path.write_text("{ not json", encoding="utf-8")
    assert ex.load_metadata(ref) == {} and ex.load_model_bundle(ref).legacy


def test_feature_count_mismatch_is_refused():
    """Regression: a vectorizer that yields more features than the model was trained on
    used to be accepted, shifting every feature and producing confident wrong predictions."""
    ref = ex.save_dataset(tiny_dataset(), "exp", "pets")
    classifier, _ = fitted_parts()
    _, bigger_vectorizer = fitted_parts(texts=("cats purr softly every single day", "dogs bark loudly at night",
                                               "cats nap often indoors", "dogs run fast outside"))
    assert len(bigger_vectorizer.vocabulary_) != classifier.n_features_
    ex.save_model_bundle(ref, classifier, bigger_vectorizer, {})

    with pytest.raises(ex.ModelArtifactError, match="retrain"):
        ex.load_model_bundle(ref)


def test_missing_files_raise_artifact_errors():
    ref = ex.ExperimentRef("exp", "nothing")
    with pytest.raises(ex.ModelArtifactError, match="Model file not found"):
        ex.load_model_bundle(ref)

    ref = ex.save_dataset(tiny_dataset(), "exp", "pets")
    classifier, vectorizer = fitted_parts()
    ex.save_model_bundle(ref, classifier, vectorizer, {})
    ref.vectorizer_path.unlink()
    with pytest.raises(ex.ModelArtifactError, match="Vectorizer file not found"):
        ex.load_model_bundle(ref)


def test_unreadable_model_file_raises_artifact_error():
    ref = ex.save_dataset(tiny_dataset(), "exp", "pets")
    classifier, vectorizer = fitted_parts()
    ex.save_model_bundle(ref, classifier, vectorizer, {})
    ref.model_path("logistic_regression").write_bytes(b"not a model")
    with pytest.raises(ex.ModelArtifactError, match="Error loading model components"):
        ex.load_model_bundle(ref)


def test_unknown_model_type_in_metadata_is_refused():
    ref = ex.save_dataset(tiny_dataset(), "exp", "pets")
    classifier, vectorizer = fitted_parts()
    ex.save_model_bundle(ref, classifier, vectorizer, {})
    metadata = json.loads(ref.metadata_path.read_text())
    metadata["model"]["type"] = "quantum"
    ref.metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ex.ModelArtifactError, match="Unknown model type"):
        ex.load_model_bundle(ref)


def test_fingerprint_changes_when_the_model_is_saved_again():
    ref = ex.save_dataset(tiny_dataset(), "exp", "pets")
    assert ex.model_fingerprint(ref) == (0.0, 0.0, 0.0, 0.0)
    classifier, vectorizer = fitted_parts()
    ex.save_model_bundle(ref, classifier, vectorizer, {})
    before = ex.model_fingerprint(ref)
    future = time.time() + 5
    os.utime(ref.metadata_path, (future, future))
    assert ex.model_fingerprint(ref) != before


def test_to_jsonable_converts_numpy_and_tuples():
    value = {"a": np.int64(3), "b": np.array([1.5, 2.5]), "c": (1, 2), 4: {"nested": np.float32(0.5)}}
    converted = ex._to_jsonable(value)
    assert json.loads(json.dumps(converted)) == {"a": 3, "b": [1.5, 2.5], "c": [1, 2], "4": {"nested": 0.5}}
