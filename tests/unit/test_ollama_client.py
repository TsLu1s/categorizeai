"""The Ollama REST client, exercised against a local stub server and a scripted session."""
import pytest
import requests

from scheme import ollama_client as oc


# ----------------------------------------------------------------------------- pure helpers
@pytest.mark.parametrize("value, expected", [
    ("", "http://localhost:11434"),
    ("   ", "http://localhost:11434"),
    ("192.168.1.5", "http://192.168.1.5:11434"),
    ("myhost:8080", "http://myhost:8080"),
    (":5000", "http://127.0.0.1:5000"),
    ("0.0.0.0:11434", "http://127.0.0.1:11434"),
    ("http://0.0.0.0:11434/", "http://127.0.0.1:11434"),
    ("https://ollama.example.com", "https://ollama.example.com"),
])
def test_resolve_base_url(value, expected):
    assert oc.resolve_base_url(value) == expected


def test_base_url_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "gpu-box:9999")
    assert oc.OllamaClient().base_url == "http://gpu-box:9999"
    monkeypatch.delenv("OLLAMA_HOST")
    assert oc.OllamaClient().base_url == oc.DEFAULT_BASE_URL


@pytest.mark.parametrize("name, valid", [
    ("llama3.2", True), ("mistral:7b-instruct-q4_K_M", True), ("hf.co/user/repo-GGUF:Q4_K_M", True),
    ("library/gemma2:2b", True), ("", False), ("--insecure", False), ("-x", False), ("two words", False),
    ("name;rm -rf", False), ("a" * 300, False),
])
def test_is_valid_model_name(name, valid):
    assert oc.is_valid_model_name(name) is valid


@pytest.mark.parametrize("entry, expected", [
    ({"name": "llama3.2:latest", "details": {"family": "llama"}}, True),
    ({"name": "qwen2.5:0.5b"}, True),
    ({"name": "nomic-embed-text:latest", "details": {"family": "nomic-bert"}}, False),
    ({"name": "bge-m3:latest", "details": {"family": "bert"}}, False),
    ({"name": "all-minilm:latest", "details": {"family": "bert"}}, False),
    ({"name": "failed-download"}, False),
    ({}, False),
])
def test_is_chat_model(entry, expected):
    assert oc.is_chat_model(entry) is expected


def test_pull_progress_aggregates_layers():
    progress = oc.PullProgress()
    assert progress.update({"status": "pulling manifest"}) == 0.0
    assert progress.update({"status": "pulling a", "digest": "a", "total": 300, "completed": 150}) == pytest.approx(0.5)
    assert progress.update({"status": "pulling b", "digest": "b", "total": 100, "completed": 0}) == pytest.approx(0.375)
    assert progress.update({"status": "pulling a", "digest": "a", "total": 300, "completed": 999}) == pytest.approx(0.75)
    assert progress.update({"status": "verifying sha256 digest"}) == pytest.approx(0.75)
    assert progress.update({"status": "success"}) == 1.0 and progress.status == "success"


def test_describe_model_formats_the_details():
    text = oc.describe_model({
        "details": {"family": "llama", "parameter_size": "3.2B", "quantization_level": "Q4_K_M"},
        "model_info": {"general.architecture": "llama", "llama.context_length": 131072, "llama.embedding_length": 3072},
    })
    for fragment in ("Architecture: llama", "Parameters: 3.2B", "Quantization: Q4_K_M",
                     "Context Length: 131072", "Embedding Length: 3072"):
        assert fragment in text
    assert "Architecture: N/A" in oc.describe_model({})


# ----------------------------------------------------------------------------- against the stub server
def test_lists_only_chat_capable_models(ollama_stub):
    client = oc.OllamaClient()
    assert client.is_available() and client.version() == "0.0.0-stub"
    assert [model["name"] for model in client.list_models()] == ["llama3.2:latest", "nomic-embed-text:latest"]
    assert client.list_chat_models() == ["llama3.2:latest"]


def test_show_returns_details_and_reports_unknown_models(ollama_stub):
    client = oc.OllamaClient()
    assert client.show("llama3.2")["details"]["parameter_size"] == "3.2B"
    with pytest.raises(oc.OllamaError, match="not found"):
        client.show("does-not-exist")


def test_pull_streams_progress_events(ollama_stub):
    events = list(oc.OllamaClient().pull("mistral"))
    assert [event["status"] for event in events] == ["pulling manifest", "pulling abc", "pulling abc", "success"]
    assert ollama_stub.paths("/api/pull")[0]["payload"] == {"model": "mistral", "stream": True}


def test_pull_error_event_is_raised(ollama_stub):
    ollama_stub.pull_error = "pull model manifest: file does not exist"
    with pytest.raises(oc.OllamaError, match="file does not exist"):
        list(oc.OllamaClient().pull("no-such-model"))


def test_invalid_model_name_is_refused_before_any_request(ollama_stub):
    with pytest.raises(oc.OllamaError, match="not a valid model name"):
        list(oc.OllamaClient().pull("--insecure"))
    assert ollama_stub.paths("/api/pull") == []


def test_chat_sends_schema_options_and_returns_the_content(ollama_stub):
    ollama_stub.chat_reply = lambda payload: '{"ok": true}'
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    content = oc.OllamaClient().chat("llama3.2", [{"role": "user", "content": "hi"}],
                                     response_format=schema, options={"temperature": 0})
    assert content == '{"ok": true}'
    payload = ollama_stub.paths("/api/chat")[0]["payload"]
    assert payload == {"model": "llama3.2", "messages": [{"role": "user", "content": "hi"}], "stream": False,
                       "options": {"temperature": 0}, "format": schema}


def test_chat_falls_back_to_json_mode_on_servers_without_schema_support(ollama_stub):
    ollama_stub.reject_schema_format = True
    ollama_stub.chat_reply = lambda payload: "{}"
    client = oc.OllamaClient()
    assert client.chat("m", [], response_format={"type": "object"}) == "{}"
    assert client.chat("m", [], response_format={"type": "object"}) == "{}"
    formats = [request["payload"]["format"] for request in ollama_stub.paths("/api/chat")]
    assert formats == [{"type": "object"}, "json", "json"]  # the schema is tried once, then remembered as unsupported


# ----------------------------------------------------------------------------- failures and timeouts
def test_unreachable_server_is_reported_quickly_and_clearly():
    client = oc.OllamaClient("127.0.0.1:9")
    assert client.version() is None and not client.is_available()
    with pytest.raises(oc.OllamaUnavailableError, match="Could not reach Ollama") as raised:
        client.list_chat_models()
    assert "127.0.0.1" not in str(raised.value)  # the message is shown to users, who have no use for the address
    with pytest.raises(oc.OllamaUnavailableError):
        client.chat("m", [])


class ScriptedSession:
    """Records calls and plays back a scripted outcome."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class ScriptedResponse:
    def __init__(self, status_code=200, body=None, text=""):
        self.status_code, self._body, self.text = status_code, body, text

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def test_every_request_carries_a_timeout():
    """Regression: the original ``requests.get`` had no timeout and could hang the page forever."""
    session = ScriptedSession(ScriptedResponse(body={"models": []}))
    oc.OllamaClient("host:1", connect_timeout=2.5, session=session).list_models()
    _, url, kwargs = session.calls[0]
    assert url == "http://host:1/api/tags" and kwargs["timeout"] == (2.5, 10)


def test_read_timeout_becomes_an_ollama_error():
    client = oc.OllamaClient("host:1", session=ScriptedSession(requests.ReadTimeout("slow")))
    with pytest.raises(oc.OllamaError, match="did not answer") as caught:
        client.chat("m", [])
    assert not isinstance(caught.value, oc.OllamaUnavailableError)


@pytest.mark.parametrize("response, fragment", [
    (ScriptedResponse(500, {"error": "model requires more system memory"}), "more system memory"),
    (ScriptedResponse(502, None, "Bad Gateway"), "Bad Gateway"),
    (ScriptedResponse(503, None, ""), "HTTP 503"),
])
def test_http_errors_carry_the_server_message(response, fragment):
    client = oc.OllamaClient("host:1", session=ScriptedSession(response))
    with pytest.raises(oc.OllamaError, match=fragment):
        client.list_models()


def test_non_json_chat_answer_is_an_error():
    client = oc.OllamaClient("host:1", session=ScriptedSession(ScriptedResponse(200, None, "<html>")))
    with pytest.raises(oc.OllamaError, match="not valid JSON"):
        client.chat("m", [])


def test_get_ollama_models_never_raises(ollama_stub, monkeypatch):
    from scheme.ollama_models import get_model_info, get_ollama_models
    assert get_ollama_models() == ["llama3.2:latest"]
    assert "Parameters: 3.2B" in get_model_info("llama3.2")
    assert "Model Information Unavailable" in get_model_info("missing-model")
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:9")
    assert get_ollama_models() == []


def test_other_transport_failures_become_ollama_errors():
    client = oc.OllamaClient("host:1", session=ScriptedSession(requests.exceptions.InvalidURL("bad url")))
    with pytest.raises(oc.OllamaError, match="Request to Ollama failed: bad url") as caught:
        client.list_models()
    assert not isinstance(caught.value, oc.OllamaUnavailableError)


class StreamedResponse(ScriptedResponse):
    """A streaming answer whose lines are scripted; an exception in the list is raised mid-stream."""

    def __init__(self, lines):
        super().__init__(200, {})
        self._lines, self.closed = lines, False

    def iter_lines(self):
        for line in self._lines:
            if isinstance(line, Exception):
                raise line
            yield line

    def close(self):
        self.closed = True


def test_pull_ignores_blank_and_malformed_lines_of_the_stream():
    response = StreamedResponse([b'{"status": "pulling manifest"}', b"", b"not json at all", b'{"status": "success"}'])
    client = oc.OllamaClient("host:1", session=ScriptedSession(response))
    assert [event["status"] for event in client.pull("mistral")] == ["pulling manifest", "success"]
    assert response.closed


def test_interrupted_download_is_reported_and_the_connection_closed():
    response = StreamedResponse([b'{"status": "pulling manifest"}',
                                 requests.exceptions.ChunkedEncodingError("connection broken")])
    client = oc.OllamaClient("host:1", session=ScriptedSession(response))
    with pytest.raises(oc.OllamaError, match="The download was interrupted: connection broken"):
        list(client.pull("mistral"))
    assert response.closed
