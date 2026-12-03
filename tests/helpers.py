"""Test doubles and small utilities shared by the tests."""
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from streamlit.testing.v1 import AppTest

SPORTS_SENTENCE = "The striker scored a late goal and the referee ended the match at the stadium."
MUSIC_SENTENCE = "The singer recorded a new album with a guitar melody in the studio."
FINANCE_SENTENCE = "The bank raised the interest rate and investors sold their shares on the market."

_VOCABULARY = {
    "music": "album guitar concert singer melody chorus record label studio tour band lyrics vinyl producer".split(),
    "sports": "match goal league striker referee stadium season coach penalty transfer championship defender training".split(),
    "finance": "market shares investor dividend inflation bank interest portfolio earnings bond currency profit quarterly".split(),
}


def make_topic_corpus(per_label: int = 40, seed: int = 7) -> pd.DataFrame:
    """Deterministic synthetic corpus with three separable topics (text, label)."""
    rng = random.Random(seed)
    rows = []
    for label, words in _VOCABULARY.items():
        for _ in range(per_label):
            k = rng.sample(words, 8)
            rows.append({
                "text": (f"The {k[0]} and the {k[1]} were discussed because the {k[2]} changed the {k[3]} "
                         f"while every {k[4]} needed another {k[5]} before the {k[6]} reached the {k[7]}."),
                "label": label,
            })
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


class FakeUpload:
    """Stand-in for ``streamlit.runtime.uploaded_file_manager.UploadedFile``."""

    def __init__(self, name: str, content, encoding: str = "utf-8"):
        self.name = name
        self._data = content if isinstance(content, bytes) else content.encode(encoding)

    def getvalue(self) -> bytes:
        return self._data


def txt(name: str, content, encoding: str = "utf-8"):
    """An upload tuple for ``AppTest`` file uploaders."""
    data = content if isinstance(content, bytes) else content.encode(encoding)
    return (name, data, "text/plain")


# ----------------------------------------------------------------------------- Streamlit pages
def _run_page(func_path):
    import importlib
    module, function = func_path.rsplit(".", 1)
    getattr(importlib.import_module(module), function)()


def open_page(func_path: str, timeout: float = 180) -> AppTest:
    """Run one page function (for example ``home.run``) inside Streamlit's test harness."""
    return AppTest.from_function(_run_page, kwargs={"func_path": func_path}, default_timeout=timeout).run()


def button(at: AppTest, label: str):
    for candidate in at.button:
        if candidate.label == label:
            return candidate
    raise AssertionError(f"No button labelled {label!r}; found {[b.label for b in at.button]}")


def has_button(at: AppTest, label: str) -> bool:
    return any(candidate.label == label for candidate in at.button)


def widget(collection, key: str):
    for candidate in collection:
        if candidate.key == key:
            return candidate
    raise AssertionError(f"No widget with key {key!r}; found {[c.key for c in collection]}")


def images(at: AppTest) -> list:
    """Images shown on the page (the element is called "imgs" or "image" depending on the Streamlit version)."""
    return list(at.get("image")) + list(at.get("imgs"))


def messages(at: AppTest) -> Dict[str, List[str]]:
    """Everything the page told the user, by severity."""
    return {
        "exception": [e.value for e in at.exception],
        "error": [e.value for e in at.error],
        "warning": [e.value for e in at.warning],
        "info": [e.value for e in at.info],
        "success": [e.value for e in at.success],
    }


def ollama_setup_card(at: AppTest) -> str:
    """Text of the "Ollama connection required" card, or "" when the page does not show it."""
    return "\n".join(block.value for block in at.markdown if "ollama-setup" in block.value)


def assert_no_failures(at: AppTest) -> None:
    found = messages(at)
    assert not found["exception"], found["exception"]
    assert not found["error"], found["error"]


# ----------------------------------------------------------------------------- zero-shot double
class FakeZeroShotPipeline:
    """Mimics the Hugging Face zero-shot pipeline: scores a label by keyword overlap."""

    entailment_id = 1

    def __init__(self, keywords: Optional[Dict[str, Sequence[str]]] = None):
        self.keywords = keywords or {}
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, texts, labels, hypothesis_template="{}", multi_label=False):
        self.calls.append({"texts": list(texts), "labels": list(labels), "hypothesis_template": hypothesis_template})
        outputs = []
        for text in texts:
            raw = [1 + sum(text.lower().count(word) for word in self.keywords.get(label, [label.lower()]))
                   for label in labels]
            total = float(sum(raw))
            ranked = sorted(zip(labels, [value / total for value in raw], strict=True), key=lambda pair: -pair[1])
            outputs.append({"sequence": text, "labels": [label for label, _ in ranked],
                            "scores": [score for _, score in ranked]})
        return outputs


# ----------------------------------------------------------------------------- Ollama double
class OllamaStub:
    """Minimal Ollama server: /api/version, /api/tags, /api/show, /api/pull and /api/chat."""

    def __init__(self):
        self.models: List[Dict[str, Any]] = [
            {"name": "llama3.2:latest", "details": {"family": "llama", "parameter_size": "3.2B", "quantization_level": "Q4_K_M"}},
            {"name": "nomic-embed-text:latest", "details": {"family": "nomic-bert"}},
        ]
        self.requests: List[Dict[str, Any]] = []
        self.chat_reply = None          # callable(payload) -> str, or None for the keyword classifier
        self.reject_schema_format = False
        self.pull_error: Optional[str] = None
        self.tags_error: Optional[str] = None   # makes /api/tags answer with HTTP 500 and this message
        self._server: Optional[ThreadingHTTPServer] = None

    # -- behaviour -----------------------------------------------------------
    def default_chat_reply(self, payload: Dict[str, Any]) -> str:
        user = payload["messages"][-1]["content"]
        labels = json.loads(user.split("Allowed labels: ", 1)[1].split("\n", 1)[0])
        document = user.split("<document>", 1)[1].split("</document>", 1)[0].lower()
        scores = {label: 1 + document.count(label.lower()) for label in labels}
        total = sum(scores.values())
        best = max(scores, key=scores.get)
        return json.dumps({"reasoning": f"The text mentions {best}.", "classification": best,
                           "probabilities": {label: score / total for label, score in scores.items()}})

    def paths(self, path: str) -> List[Dict[str, Any]]:
        return [request for request in self.requests if request["path"] == path]

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output clean
                pass

            def _send(self, status: int, body: Any) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                stub.requests.append({"method": "GET", "path": self.path, "payload": None})
                if self.path == "/api/version":
                    self._send(200, {"version": "0.0.0-stub"})
                elif self.path == "/api/tags" and stub.tags_error:
                    self._send(500, {"error": stub.tags_error})
                elif self.path == "/api/tags":
                    self._send(200, {"models": stub.models})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                stub.requests.append({"method": "POST", "path": self.path, "payload": payload})
                if self.path == "/api/show":
                    known = {model["name"]: model for model in stub.models}
                    name = payload.get("model", "")
                    model = known.get(name) or known.get(f"{name}:latest")
                    if model is None:
                        self._send(404, {"error": f"model '{name}' not found"})
                    else:
                        self._send(200, {"details": model["details"], "model_info": {
                            "general.architecture": "llama", "llama.context_length": 131072,
                            "llama.embedding_length": 3072}})
                elif self.path == "/api/pull":
                    events = [{"status": "pulling manifest"},
                              {"status": "pulling abc", "digest": "sha256:abc", "total": 100, "completed": 40},
                              {"status": "pulling abc", "digest": "sha256:abc", "total": 100, "completed": 100}]
                    events.append({"error": stub.pull_error} if stub.pull_error else {"status": "success"})
                    if not stub.pull_error:
                        stub.models.append({"name": payload["model"], "details": {"family": "llama"}})
                    data = "".join(json.dumps(event) + "\n" for event in events).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                elif self.path == "/api/chat":
                    if stub.reject_schema_format and isinstance(payload.get("format"), dict):
                        self._send(400, {"error": "invalid format: expected \"json\""})
                        return
                    reply = (stub.chat_reply or stub.default_chat_reply)(payload)
                    self._send(200, {"model": payload.get("model"), "done": True,
                                     "message": {"role": "assistant", "content": reply}})
                else:
                    self._send(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    @property
    def host(self) -> str:
        return f"127.0.0.1:{self._server.server_address[1]}"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}"
