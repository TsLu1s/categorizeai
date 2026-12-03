"""Zero-shot classification helpers: catalog, hypothesis templates, batching."""
import json
import math
import sys
import types

import pandas as pd
import pytest

from scheme import zero_shot as zs
from scheme.hypothesis_template import FlexibleHypothesis
from tests.helpers import FakeZeroShotPipeline


# ----------------------------------------------------------------------------- catalog
def test_shipped_catalog_is_well_formed():
    catalog = zs.load_model_catalog()
    assert len(catalog) >= 5
    for key, entry in catalog.items():
        assert entry["source"].startswith("https://huggingface.co/")
        assert entry["source"].endswith(entry["path"]), key


def test_catalog_contains_no_fill_mask_model():
    """Regression: vinai/bertweet-large is a masked-language model without an NLI head;
    offered as a zero-shot classifier it produced meaningless scores."""
    paths = [entry["path"].lower() for entry in zs.load_model_catalog().values()]
    assert not any("bertweet" in path for path in paths)


def test_catalog_keys_describe_their_model():
    """Regression: the key "distilbert_multilingual" pointed to an mDeBERTa model."""
    for key, entry in zs.load_model_catalog().items():
        assert "distilbert" not in key or "distilbert" in entry["path"].lower()


def test_incomplete_catalog_entry_is_rejected(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"broken": {"path": "org/model"}}))
    with pytest.raises(ValueError, match="broken"):
        zs.load_model_catalog(path)


# ----------------------------------------------------------------------------- templates
def test_build_hypothesis_template_fills_context_and_leaves_one_slot():
    template = zs.build_hypothesis_template("This text is about {context} that is {label}.", "  customer reviews ")
    assert template == "This text is about customer reviews that is {}."
    assert template.format("positive") == "This text is about customer reviews that is positive."


@pytest.mark.parametrize("template", ["No placeholder here.", "", None, "Only {context} is used."])
def test_template_without_label_placeholder_is_rejected(template):
    """Regression: such a template reached the pipeline and crashed the page with a traceback."""
    with pytest.raises(ValueError, match="{label}"):
        zs.build_hypothesis_template(template, "news")


def test_braces_typed_by_the_user_are_escaped():
    """Regression: a brace in the context made ``str.format`` raise inside the pipeline."""
    template = zs.build_hypothesis_template("About {context}: {label} {stray}", "sets like {a, b}")
    assert template.format("sports") == "About sets like {a, b}: sports {stray}"


def test_template_may_use_the_label_twice():
    template = zs.build_hypothesis_template("{label}! This is {label} {context}.", "news")
    assert template.format("fake") == "fake! This is fake news."


def test_every_built_in_template_is_usable():
    for raw in FlexibleHypothesis().templates:
        hypothesis = zs.build_hypothesis_template(raw, "sentiment").format("positive")
        assert "positive" in hypothesis and "sentiment" in hypothesis and "{" not in hypothesis


# ----------------------------------------------------------------------------- classification
def documents(*texts):
    return pd.DataFrame({"filename": [f"f{i}.txt" for i in range(len(texts))], "text": list(texts)})


def test_columns_follow_the_configured_label_order():
    """Regression: columns (and so chart colours) used to follow the score ranking of the first file."""
    classifier = FakeZeroShotPipeline({"sports": ["goal"], "politics": ["vote"], "tech": ["chip"]})
    labels = ["politics", "tech", "sports"]
    result = zs.classify_documents(classifier, documents("goal goal goal", "vote now", "new chip"), labels, "About {}.")

    assert list(result.columns) == ["filename", "text", "prediction", "politics_probability", "tech_probability",
                                    "sports_probability"]
    assert result["prediction"].tolist() == ["sports", "politics", "tech"]
    assert result.loc[0, "sports_probability"] == pytest.approx(4 / 6)
    assert result[[f"{label}_probability" for label in labels]].sum(axis=1).tolist() == pytest.approx([1, 1, 1])


def test_texts_are_sent_in_batches_with_progress_updates():
    classifier = FakeZeroShotPipeline()
    progress = []
    zs.classify_documents(classifier, documents(*[f"text {i}" for i in range(7)]), ["a", "b"], "{}", batch_size=3,
                          progress_callback=lambda done, total: progress.append((done, total)))
    assert [len(call["texts"]) for call in classifier.calls] == [3, 3, 1]
    assert progress == [(3, 7), (6, 7), (7, 7)]
    assert classifier.calls[0]["hypothesis_template"] == "{}"


def test_single_result_returned_as_a_dict_is_accepted():
    def unwrapping_pipeline(texts, labels, **kwargs):
        return {"sequence": texts[0], "labels": ["b", "a"], "scores": [0.9, 0.1]}

    result = zs.classify_documents(unwrapping_pipeline, documents("only one"), ["a", "b"], "{}")
    assert result.loc[0, "prediction"] == "b" and result.loc[0, "a_probability"] == pytest.approx(0.1)


def test_unexpected_number_of_results_raises():
    with pytest.raises(RuntimeError, match="unexpected number"):
        zs.classify_documents(lambda texts, labels, **kw: [], documents("a", "b"), ["x", "y"], "{}")


def test_label_missing_from_the_model_output_becomes_nan():
    def partial_pipeline(texts, labels, **kwargs):
        return [{"sequence": text, "labels": ["a"], "scores": [1.0]} for text in texts]

    result = zs.classify_documents(partial_pipeline, documents("t"), ["a", "b"], "{}")
    assert math.isnan(result.loc[0, "b_probability"])


def test_no_documents_gives_an_empty_frame_with_columns():
    result = zs.classify_documents(FakeZeroShotPipeline(), documents(), ["a", "b"], "{}")
    assert result.empty and "a_probability" in result.columns


# ----------------------------------------------------------------------------- model loading
def install_fake_transformers(monkeypatch, pipeline_factory):
    module = types.ModuleType("transformers")
    module.pipeline = pipeline_factory
    monkeypatch.setitem(sys.modules, "transformers", module)


def test_load_classifier_builds_a_cpu_zero_shot_pipeline(monkeypatch):
    created = {}

    def pipeline(task, model, device):
        created.update(task=task, model=model, device=device)
        return FakeZeroShotPipeline()

    install_fake_transformers(monkeypatch, pipeline)
    classifier = zs.load_classifier("org/nli-model")
    assert isinstance(classifier, FakeZeroShotPipeline)
    assert created == {"task": "zero-shot-classification", "model": "org/nli-model", "device": -1}


def test_model_without_entailment_class_is_refused(monkeypatch):
    class NotNLI(FakeZeroShotPipeline):
        entailment_id = -1

    install_fake_transformers(monkeypatch, lambda *args, **kwargs: NotNLI())
    with pytest.raises(ValueError, match="not a natural-language-inference model"):
        zs.load_classifier("vinai/bertweet-large")
