"""The LLM pages talking over real HTTP to a local stand-in for the Ollama server."""
import json

import pytest

from tests.helpers import (OllamaStub, assert_no_failures, button, has_button, messages, ollama_setup_card,
                           open_page, txt, widget)

pytestmark = pytest.mark.integration

CLASSIFIER = "st_pages.llm_classifier.llm_text_classifier.run"
MANAGEMENT = "st_pages.llm_classifier.model_management.run"

FILES = [txt("promo.txt", "WIN a free prize now, this is spam spam spam"), txt("lunch.txt", "A ham sandwich for lunch at noon?"),
         txt("empty.txt", " ")]


def configure(at, labels=("spam", "ham"), context="email filtering", files=FILES):
    for index, label in enumerate(labels):
        widget(at.text_input, f"llm_label_{index}").set_value(label).run()
    widget(at.text_area, "llm_context").set_value(context).run()
    widget(at.file_uploader, "llm_files").set_value(files).run()
    return at


# ----------------------------------------------------------------------------- classification page
def test_without_ollama_the_page_explains_and_stays_disabled():
    """Regression: with Ollama unreachable the page showed an empty selector and no explanation."""
    at = open_page(CLASSIFIER)
    found = messages(at)
    assert found["exception"] == [] and found["error"] == []
    assert "Ollama connection required" in ollama_setup_card(at)
    configure(at)
    assert button(at, "Run Classification").disabled


# ----------------------------------------------------------------------------- setup card
@pytest.mark.parametrize("page", [CLASSIFIER, MANAGEMENT])
def test_without_ollama_a_setup_card_replaces_the_connection_warning(page):
    """The card says what to do in plain words; the address is a footnote, not the message."""
    at = open_page(page)
    found = messages(at)
    assert found["exception"] == [] and found["error"] == [] and found["warning"] == []

    card = ollama_setup_card(at)
    for expected in ("Ollama connection required", "CategorizeAI could not connect to it",
                     "Install Ollama", "Open the Ollama app", "Check again",
                     "Looking for Ollama at <code>127.0.0.1:9</code>", "Using the online demo?"):
        assert expected in card
    assert "http://" not in card and "not reachable" not in card
    assert [(link.label, link.url) for link in at.get("link_button")] == [("Download Ollama", "https://ollama.com/download")]
    assert has_button(at, "Check again")


def test_setup_card_is_not_shown_while_ollama_answers(ollama_stub):
    for page in (CLASSIFIER, MANAGEMENT):
        at = open_page(page)
        assert ollama_setup_card(at) == ""
        assert not has_button(at, "Check again")


def test_check_again_says_when_there_is_still_no_connection():
    at = open_page(CLASSIFIER)
    button(at, "Check again").click().run()
    card = ollama_setup_card(at)
    assert "Still no connection to Ollama at <code>127.0.0.1:9</code>" in card
    assert "Looking for Ollama" not in card


def test_check_again_picks_up_ollama_once_it_is_running(monkeypatch):
    at = open_page(CLASSIFIER)
    assert has_button(at, "Check again")

    stub = OllamaStub()
    stub.start()
    try:
        monkeypatch.setenv("OLLAMA_HOST", stub.host)
        button(at, "Check again").click().run()
    finally:
        stub.stop()

    assert_no_failures(at)
    assert ollama_setup_card(at) == ""
    assert widget(at.selectbox, "llm_model").options == ["llama3.2:latest"]


def test_setup_card_escapes_the_configured_address(monkeypatch):
    """The address comes from an environment variable and is written into the page as HTML."""
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9/<b>")
    card = ollama_setup_card(open_page(MANAGEMENT))
    assert "127.0.0.1:9/&lt;b&gt;" in card and "<b>" not in card


def test_no_installed_model_points_to_the_management_page(ollama_stub):
    ollama_stub.models = [{"name": "nomic-embed-text:latest", "details": {"family": "nomic-bert"}}]
    at = open_page(CLASSIFIER)
    assert any("No language models are installed yet" in text for text in messages(at)["info"])
    assert button(at, "Run Classification").disabled


def test_classification_flow_over_http(ollama_stub):
    at = open_page(CLASSIFIER)
    assert widget(at.selectbox, "llm_model").options == ["llama3.2:latest"]  # the embedding model is not offered
    configure(at)
    button(at, "Run Classification").click().run()

    assert_no_failures(at)
    results = at.session_state["llm_results"]
    assert results["filename"].tolist() == ["promo.txt", "lunch.txt"]
    assert results["prediction"].tolist() == ["spam", "ham"]
    assert results.loc[0, "spam_probability"] > results.loc[0, "ham_probability"]
    assert results.loc[0, "reasoning"] == "The text mentions spam."
    assert any("Skipped 1 empty file" in text for text in messages(at)["warning"])
    assert [b.label for b in at.get("download_button")] == ["Download CSV"]

    chats = ollama_stub.paths("/api/chat")
    assert len(chats) == 2
    payload = chats[0]["payload"]
    assert payload["model"] == "llama3.2:latest" and payload["stream"] is False
    assert "format" not in payload  # usable answers need no constrained (slower) retry
    assert payload["options"] == {"temperature": 0, "seed": 42, "num_ctx": 4096}
    assert "email filtering" in payload["messages"][1]["content"]

    at.run()  # results survive a rerun and nothing is classified twice
    assert len(at.get("download_button")) == 1 and len(ollama_stub.paths("/api/chat")) == 2


def test_unparseable_model_answers_are_summarised_once(ollama_stub):
    """Regression: every failed text produced its own error box and uniform fake probabilities."""
    def reply(payload):
        if "free prize" in payload["messages"][1]["content"]:
            return "I cannot answer that."
        return json.dumps({"classification": "ham", "probabilities": {"spam": 0.1, "ham": 0.9}})

    ollama_stub.chat_reply = reply
    at = configure(open_page(CLASSIFIER))
    button(at, "Run Classification").click().run()

    found = messages(at)
    assert found["exception"] == []
    assert len(found["error"]) == 1 and "1 of 2 texts could not be classified" in found["error"][0]
    results = at.session_state["llm_results"]
    assert results["prediction"].tolist() == ["error", "ham"]
    assert results["spam_probability"].isna().tolist() == [True, False]
    # The unusable answer was retried once with schema-constrained output before giving up.
    formats = [request["payload"].get("format") for request in ollama_stub.paths("/api/chat")]
    assert [type(value).__name__ for value in formats] == ["NoneType", "dict", "NoneType"]
    assert formats[1]["properties"]["classification"]["enum"] == ["spam", "ham"]


def test_long_documents_are_truncated_and_reported(ollama_stub):
    files = [txt("long.txt", "spam " * 4000), txt("short.txt", "ham sandwich")]
    at = configure(open_page(CLASSIFIER), files=files)
    button(at, "Run Classification").click().run()

    assert any("1 long text(s) were shortened" in text for text in messages(at)["warning"])
    sent = ollama_stub.paths("/api/chat")[0]["payload"]["messages"][1]["content"]
    assert len(sent) < 9000
    assert sent.rstrip().endswith('["spam", "ham"].')  # the instructions are still there after the document


def test_server_going_away_mid_batch_stops_the_batch(ollama_stub):
    def reply_then_die(payload):
        ollama_stub.stop()
        return json.dumps({"classification": "spam", "probabilities": {"spam": 1, "ham": 0}})

    ollama_stub.chat_reply = reply_then_die
    files = [txt(f"{i}.txt", f"message {i}") for i in range(4)]
    at = configure(open_page(CLASSIFIER), files=files)
    button(at, "Run Classification").click().run()

    results = at.session_state["llm_results"]
    assert results["prediction"].tolist() == ["spam", "error", "error", "error"]
    assert all("Could not reach Ollama" in error for error in results["error"].iloc[1:])
    assert messages(at)["exception"] == []


def test_a_run_without_usable_files_clears_the_previous_results(ollama_stub):
    """Regression: the results of the earlier run stayed on screen under the new error."""
    at = configure(open_page(CLASSIFIER))
    button(at, "Run Classification").click().run()
    assert len(at.get("download_button")) == 1

    widget(at.file_uploader, "llm_files").set_value([txt("blank.txt", "  ")]).run()
    button(at, "Run Classification").click().run()
    assert "None of the uploaded files contains text." in messages(at)["error"]
    assert "llm_results" not in at.session_state and len(at.get("download_button")) == 0


# ----------------------------------------------------------------------------- model management page
def test_management_page_without_ollama():
    at = open_page(MANAGEMENT)
    found = messages(at)
    assert found["exception"] == [] and found["error"] == []
    assert "Ollama connection required" in ollama_setup_card(at)


def test_management_page_lists_installed_models_with_details(ollama_stub):
    at = open_page(MANAGEMENT)
    assert_no_failures(at)
    assert [expander.label for expander in at.expander] == ["📦 llama3.2:latest"]
    assert any("Parameters: 3.2B" in code.value and "Context Length: 131072" in code.value for code in at.code)


def test_model_is_downloaded_only_when_the_form_is_submitted(ollama_stub):
    """Regression: the pull ran again on every rerun for as long as the text field held a name."""
    at = open_page(MANAGEMENT)
    at.run()
    assert ollama_stub.paths("/api/pull") == []

    # Inside a form the typed value travels with the submission, as in the browser.
    widget(at.text_input, "llm_pull_model_name").set_value("mistral")
    button(at, "Download").click().run()
    assert_no_failures(at)
    assert [request["payload"]["model"] for request in ollama_stub.paths("/api/pull")] == ["mistral"]
    assert any("Successfully installed mistral" in text for text in messages(at)["success"])
    assert "📦 mistral" in [expander.label for expander in at.expander]

    at.run()
    assert len(ollama_stub.paths("/api/pull")) == 1


def test_invalid_model_name_is_rejected_without_contacting_ollama(ollama_stub):
    at = open_page(MANAGEMENT)
    widget(at.text_input, "llm_pull_model_name").set_value("--insecure")
    button(at, "Download").click().run()
    assert any("not a valid model name" in text for text in messages(at)["error"])
    assert ollama_stub.paths("/api/pull") == []


def test_download_error_from_ollama_is_shown(ollama_stub):
    ollama_stub.pull_error = "pull model manifest: file does not exist"
    at = open_page(MANAGEMENT)
    widget(at.text_input, "llm_pull_model_name").set_value("no-such-model")
    button(at, "Download").click().run()
    found = messages(at)
    assert found["exception"] == []
    assert any("Error pulling no-such-model" in text and "file does not exist" in text for text in found["error"])
    assert found["success"] == []
