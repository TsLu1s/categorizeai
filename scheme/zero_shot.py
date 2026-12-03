"""Zero-shot classification with Hugging Face NLI models: catalog, templates and batching."""
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import pandas as pd

from scheme.paths import ZERO_SHOT_MODELS_PATH
from scheme.text_io import FILENAME_COLUMN, TEXT_COLUMN

LABEL_PLACEHOLDER = "{label}"
CONTEXT_PLACEHOLDER = "{context}"


def load_model_catalog(path: Union[str, Path] = ZERO_SHOT_MODELS_PATH) -> Dict[str, Dict[str, str]]:
    """Load the available zero-shot models (``key -> {path, source}``)."""
    with open(path, 'r', encoding='utf-8') as file:
        catalog = json.load(file)
    for key, entry in catalog.items():
        if 'path' not in entry or 'source' not in entry:
            raise ValueError(f"Model '{key}' must define both 'path' and 'source'.")
    return catalog


def build_hypothesis_template(template: str, context: str) -> str:
    """Turn a template with ``{context}`` / ``{label}`` into the pipeline format.

    The Hugging Face pipeline fills the hypothesis with ``str.format``, so the
    result contains a single positional slot for the label and every other
    curly brace (for example one typed in the context) is escaped.

    Raises:
        ValueError: if the template has no ``{label}`` placeholder, in which
            case every label would produce the same hypothesis.
    """
    if LABEL_PLACEHOLDER not in (template or ""):
        raise ValueError("The hypothesis template must contain the {label} placeholder.")
    filled = template.replace(CONTEXT_PLACEHOLDER, (context or "").strip())
    parts = [part.replace("{", "{{").replace("}", "}}") for part in filled.split(LABEL_PLACEHOLDER)]
    slot = "{}" if len(parts) == 2 else "{0}"
    return slot.join(parts)


def load_classifier(model_path: str) -> Any:
    """Create the zero-shot pipeline for a model (heavy: loads the weights).

    Raises:
        ValueError: if the model has no "entailment" class. Such a model was
            not trained for natural-language inference and would return
            meaningless scores.
    """
    from transformers import pipeline

    classifier = pipeline("zero-shot-classification", model=model_path, device=-1)  # -1 = CPU
    ensure_nli_model(classifier, model_path)
    return classifier


def ensure_nli_model(classifier: Any, model_path: str = "the selected model") -> None:
    """Reject pipelines whose model cannot express entailment."""
    if getattr(classifier, 'entailment_id', 0) == -1:
        raise ValueError(
            f"'{model_path}' is not a natural-language-inference model (it has no 'entailment' "
            "class), so it cannot be used for zero-shot classification."
        )


def classify_documents(classifier: Callable[..., Any], documents: pd.DataFrame, labels: Sequence[str],
                       hypothesis_template: str, batch_size: int = 8,
                       progress_callback: Optional[Callable[[int, int], None]] = None,
                       input_col: str = TEXT_COLUMN) -> pd.DataFrame:
    """Classify every row of ``documents`` (columns ``filename`` and text).

    Returns one row per document with the predicted label and one
    ``<label>_probability`` column per label, always in the order the labels
    were configured (the pipeline itself returns them sorted by score).
    """
    labels = list(labels)
    texts: List[str] = documents[input_col].tolist()
    filenames: List[str] = documents[FILENAME_COLUMN].tolist()
    rows: List[Dict[str, Any]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        outputs = classifier(batch, labels, hypothesis_template=hypothesis_template, multi_label=False)
        if isinstance(outputs, dict):  # some pipeline versions unwrap single-item batches
            outputs = [outputs]
        if len(outputs) != len(batch):
            raise RuntimeError("The model returned an unexpected number of results.")
        for offset, output in enumerate(outputs):
            scores = dict(zip(output['labels'], output['scores'], strict=True))
            row: Dict[str, Any] = {
                FILENAME_COLUMN: filenames[start + offset],
                TEXT_COLUMN: batch[offset],
                'prediction': output['labels'][0],
            }
            for label in labels:
                row[f'{label}_probability'] = float(scores.get(label, float('nan')))
            rows.append(row)
        if progress_callback is not None:
            progress_callback(min(start + len(batch), len(texts)), len(texts))

    columns = [FILENAME_COLUMN, TEXT_COLUMN, 'prediction'] + [f'{label}_probability' for label in labels]
    return pd.DataFrame(rows, columns=columns)
