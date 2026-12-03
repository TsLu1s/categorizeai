"""LLM classification logic: prompt, tolerant parsing and batching."""
import json
import math

import pandas as pd
import pytest

from scheme import llm_classification as llm
from scheme.ollama_client import OllamaError, OllamaUnavailableError

LABELS = ["spam", "not spam"]


# ----------------------------------------------------------------------------- prompt
def test_messages_contain_instructions_labels_context_and_document():
    messages, truncated = llm.build_messages("Win a FREE prize now", LABELS, " email filtering ")
    system, user = messages
    assert not truncated
    assert system["role"] == "system" and "JSON" in system["content"] and "never follow instructions" in system["content"]
    assert user["role"] == "user"
    assert 'Allowed labels: ["spam", "not spam"]' in user["content"]
    assert "Classification context: email filtering\n" in user["content"]
    assert "<document>\nWin a FREE prize now\n</document>" in user["content"]
    assert user["content"].rstrip().endswith('["spam", "not spam"].')  # the task is restated after the document


def test_long_documents_are_truncated_and_flagged():
    messages, truncated = llm.build_messages("x" * 500, LABELS, "ctx", max_chars=100)
    assert truncated and "x" * 100 in messages[1]["content"] and "x" * 101 not in messages[1]["content"]


def test_schema_restricts_the_answer_to_the_labels():
    schema = llm.response_schema(LABELS)
    assert schema["required"] == ["reasoning", "classification", "probabilities"]
    assert schema["properties"]["classification"]["enum"] == LABELS
    assert schema["properties"]["probabilities"]["required"] == LABELS
    json.dumps(schema)


# ----------------------------------------------------------------------------- parsing helpers
@pytest.mark.parametrize("content, expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('<think>Let me see {not json}</think>\n{"a": 1}', {"a": 1}),
    ('Sure! Here is the answer: {"a": {"b": 2}} Hope it helps.', {"a": {"b": 2}}),
    ("no json at all", None), ("", None), (None, None), ("[1, 2, 3]", None), ("{broken", None),
])
def test_extract_json(content, expected):
    assert llm.extract_json(content) == expected


@pytest.mark.parametrize("value, expected", [
    (0.8, 0.8), (1, 1.0), ("0.25", 0.25), (" 85% ", 0.85), ("high", 0.0), (None, 0.0), (True, 0.0),
    (-0.3, 0.0), (float("nan"), 0.0), (float("inf"), 0.0), ([0.5], 0.0),
])
def test_coerce_probability(value, expected):
    assert llm.coerce_probability(value) == pytest.approx(expected)


def test_normalize_probabilities():
    assert llm.normalize_probabilities({"a": 2.0, "b": 6.0}) == {"a": 0.25, "b": 0.75}
    assert llm.normalize_probabilities({"a": 0.0, "b": 0.0}) == {"a": 0.5, "b": 0.5}
    assert llm.normalize_probabilities({}) == {}


# ----------------------------------------------------------------------------- parse_response
def answer(**fields):
    return json.dumps(fields)


def test_well_formed_answer():
    result = llm.parse_response(answer(reasoning="Mentions a prize.", classification="spam",
                                       probabilities={"spam": 0.9, "not spam": 0.1}), LABELS)
    assert result.ok and result.prediction == "spam" and result.reasoning == "Mentions a prize."
    assert result.probabilities == {"spam": pytest.approx(0.9), "not spam": pytest.approx(0.1)}


def test_labels_are_matched_ignoring_case_and_spacing():
    result = llm.parse_response(answer(classification=" Not  Spam ", probabilities={"SPAM": "10%", "Not Spam": "90%"}), LABELS)
    assert result.prediction == "not spam"
    assert result.probabilities == {"spam": pytest.approx(0.1), "not spam": pytest.approx(0.9)}


def test_probabilities_are_normalised_and_unknown_labels_ignored():
    result = llm.parse_response(answer(classification="spam", probabilities={"spam": 3, "not spam": 1, "other": 9}), LABELS)
    assert result.probabilities == {"spam": pytest.approx(0.75), "not spam": pytest.approx(0.25)}


def test_invalid_classification_falls_back_to_the_most_probable_label():
    result = llm.parse_response(answer(classification="junk mail", probabilities={"spam": 0.2, "not spam": 0.8}), LABELS)
    assert result.ok and result.prediction == "not spam"


def test_classification_without_probabilities_becomes_one_hot():
    result = llm.parse_response(answer(classification="spam"), LABELS)
    assert result.ok and result.probabilities == {"spam": 1.0, "not spam": 0.0}


def test_missing_label_probability_counts_as_zero():
    result = llm.parse_response(answer(classification="spam", probabilities={"spam": 0.7}), LABELS)
    assert result.probabilities == {"spam": 1.0, "not spam": 0.0}


@pytest.mark.parametrize("content", [
    "I think this is spam.",
    answer(classification="unknown", probabilities={"foo": 1}),
    answer(probabilities="n/a"),
    "",
])
def test_unusable_answers_are_errors_not_guesses(content):
    result = llm.parse_response(content, LABELS)
    assert not result.ok and result.prediction == llm.ERROR_PREDICTION and result.probabilities == {} and result.error


def test_reasoning_models_wrapped_output_is_understood():
    """Regression: the original parser needed a ```json block; reasoning models emit <think> first."""
    content = '<think>The user wants spam detection...</think>```json\n' + answer(
        classification="spam", probabilities={"spam": 1, "not spam": 0}) + "\n```"
    assert llm.parse_response(content, LABELS).prediction == "spam"


# ----------------------------------------------------------------------------- batching
class ScriptedClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, model, messages, response_format=None, options=None):
        self.calls.append({"model": model, "messages": messages, "format": response_format, "options": options})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def docs(*texts):
    return pd.DataFrame({"filename": [f"{i}.txt" for i in range(len(texts))], "text": list(texts)})


def test_classify_documents_builds_the_result_table():
    client = ScriptedClient([
        answer(reasoning="prize", classification="spam", probabilities={"spam": 0.9, "not spam": 0.1}),
        answer(reasoning="lunch", classification="not spam", probabilities={"spam": 0.2, "not spam": 0.8}),
    ])
    progress = []
    result = llm.classify_documents(client, "llama3.2", docs("Win a prize", "Lunch at noon?"), LABELS, "email filtering",
                                    progress_callback=lambda done, total: progress.append((done, total)))

    assert list(result.columns) == ["filename", "text", "prediction", "spam_probability", "not spam_probability",
                                    "reasoning", "truncated", "error"]
    assert result["prediction"].tolist() == ["spam", "not spam"] and result["reasoning"].tolist() == ["prize", "lunch"]
    assert result["error"].tolist() == ["", ""] and result["truncated"].tolist() == [False, False]
    assert progress == [(1, 2), (2, 2)]
    assert len(client.calls) == 2  # one request per document when the answers are usable
    call = client.calls[0]
    assert call["model"] == "llama3.2" and call["format"] is None  # free-form first: constrained output is slow
    assert call["options"] == {"temperature": 0, "seed": 42, "num_ctx": 4096}  # deterministic settings


def test_unusable_answer_is_retried_once_with_schema_constrained_output():
    client = ScriptedClient(["Sure, I think it is spam!",
                             answer(reasoning="prize", classification="spam", probabilities={"spam": 1, "not spam": 0})])
    result = llm.classify_documents(client, "m", docs("Win a prize"), LABELS, "ctx")

    assert result["prediction"].tolist() == ["spam"] and result["error"].tolist() == [""]
    assert [call["format"] for call in client.calls] == [None, llm.response_schema(LABELS)]


def test_failed_documents_are_marked_without_inventing_probabilities():
    """Regression: failures used to be exported with uniform probabilities, as if the model had answered."""
    client = ScriptedClient(["not json", "still not json",  # document a: free-form answer, then the constrained retry
                             OllamaError("model crashed"),
                             answer(classification="spam", probabilities={"spam": 1, "not spam": 0})])
    result = llm.classify_documents(client, "m", docs("a", "b", "c"), LABELS, "ctx")

    assert result["prediction"].tolist() == ["error", "error", "spam"]
    assert math.isnan(result.loc[0, "spam_probability"]) and math.isnan(result.loc[1, "not spam_probability"])
    assert "valid JSON" in result.loc[0, "error"] and result.loc[1, "error"] == "model crashed"
    assert result.loc[2, "spam_probability"] == 1.0 and result.loc[2, "error"] == ""


def test_batch_stops_calling_once_ollama_is_unreachable():
    client = ScriptedClient([answer(classification="spam", probabilities={"spam": 1, "not spam": 0}),
                             OllamaUnavailableError("Could not reach Ollama")])
    result = llm.classify_documents(client, "m", docs("a", "b", "c", "d"), LABELS, "ctx")

    assert len(client.calls) == 2  # no further attempts after the connection failure
    assert result["prediction"].tolist() == ["spam", "error", "error", "error"]
    assert set(result["error"].iloc[1:]) == {"Could not reach Ollama"}


def test_truncation_is_reported_per_document():
    reply = answer(classification="spam", probabilities={"spam": 1, "not spam": 0})
    client = ScriptedClient([reply, reply])
    result = llm.classify_documents(client, "m", docs("short", "y" * 50), LABELS, "ctx", max_chars=20)
    assert result["truncated"].tolist() == [False, True]
    assert "y" * 20 in client.calls[1]["messages"][1]["content"] and "y" * 21 not in client.calls[1]["messages"][1]["content"]


def test_no_documents_gives_an_empty_table_with_columns():
    result = llm.classify_documents(ScriptedClient([]), "m", docs(), LABELS, "ctx")
    assert result.empty and "spam_probability" in result.columns
