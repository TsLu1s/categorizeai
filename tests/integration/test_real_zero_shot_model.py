"""Opt-in check against a real Hugging Face model (run with ``pytest --run-slow``).

The rest of the suite replaces the model with a test double; this test proves that the
shipped default model loads with the installed backend and produces sensible labels.
The model (about 560 MB) is downloaded on first use.
"""
import pandas as pd
import pytest

import scheme.zero_shot as zs

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_default_catalog_model_classifies_real_text():
    catalog = zs.load_model_catalog()
    default_model = next(iter(catalog.values()))["path"]
    classifier = zs.load_classifier(default_model)

    documents = pd.DataFrame({
        "filename": ["sports.txt", "politics.txt", "desporto.txt"],
        "text": [
            "The team won the championship after a dramatic final match.",
            "Parliament voted on the new tax law after a long debate between the parties.",
            "O avançado marcou dois golos e a equipa venceu o campeonato.",  # the default model is multilingual
        ],
    })
    hypothesis = zs.build_hypothesis_template("This text is about {context} that is {label}.", "news topics")
    results = zs.classify_documents(classifier, documents, ["sports", "politics"], hypothesis, batch_size=2)

    assert results["prediction"].tolist() == ["sports", "politics", "sports"]
    assert results[["sports_probability", "politics_probability"]].sum(axis=1).tolist() == pytest.approx([1, 1, 1], abs=1e-4)
    assert (results[["sports_probability", "politics_probability"]].max(axis=1) > 0.7).all()
