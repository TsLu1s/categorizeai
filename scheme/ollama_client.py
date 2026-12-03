"""Small client for the local Ollama REST API.

Only the endpoints the app needs are covered: listing, inspecting and pulling
models, and chat completions with structured (JSON) output. Talking to the API
directly keeps the dependency footprint small and removes the need for the
``ollama`` command-line tool to be on the PATH of the Streamlit process.

API reference: https://github.com/ollama/ollama/blob/main/docs/api.md
"""
import json
import os
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import requests

DEFAULT_BASE_URL = "http://localhost:11434"
HOST_ENV_VAR = "OLLAMA_HOST"
DOWNLOAD_URL = "https://ollama.com/download"

# Models that cannot chat (embedding models) or that failed to install.
_EXCLUDED_NAME_KEYWORDS = ('failed', 'embed', 'bge')
_EMBEDDING_FAMILIES = {'bert', 'nomic-bert'}

_MODEL_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}$')


class OllamaError(RuntimeError):
    """The Ollama server answered with an error (or with something unexpected)."""


class OllamaUnavailableError(OllamaError):
    """The Ollama server could not be reached at all."""


def resolve_base_url(value: Optional[str] = None) -> str:
    """Return the Ollama base URL, honouring the ``OLLAMA_HOST`` variable.

    Accepts the same forms as Ollama itself: a full URL, ``host``,
    ``host:port`` or ``:port``. A wildcard bind address (``0.0.0.0``) is
    replaced by the loopback address, which is what a client must connect to.
    """
    raw = (value if value is not None else os.environ.get(HOST_ENV_VAR, "")).strip().rstrip("/")
    if not raw:
        return DEFAULT_BASE_URL
    if "://" not in raw:
        host, _, port = raw.partition(":")
        raw = f"http://{host or '127.0.0.1'}:{port or '11434'}"
    return raw.replace("://0.0.0.0", "://127.0.0.1")


def is_valid_model_name(name: str) -> bool:
    """Check that a model reference looks like ``name``, ``name:tag`` or ``namespace/name:tag``."""
    return bool(name) and bool(_MODEL_NAME.match(name))


def is_chat_model(entry: Dict[str, Any]) -> bool:
    """Tell whether an entry of ``/api/tags`` is usable for chat-based classification."""
    name = str(entry.get('name', '')).lower()
    if not name or any(keyword in name for keyword in _EXCLUDED_NAME_KEYWORDS):
        return False
    family = str((entry.get('details') or {}).get('family', '')).lower()
    return family not in _EMBEDDING_FAMILIES


class PullProgress:
    """Aggregates the streamed status lines of a model download into one fraction."""

    def __init__(self) -> None:
        self._layers: Dict[str, Tuple[int, int]] = {}
        self.status = ""

    def update(self, event: Dict[str, Any]) -> float:
        """Record a status line and return the overall progress in [0, 1]."""
        self.status = str(event.get('status', self.status))
        digest, total = event.get('digest'), event.get('total')
        if digest and total:
            self._layers[digest] = (int(event.get('completed') or 0), int(total))
        if self.status == 'success':
            return 1.0
        total_bytes = sum(total for _, total in self._layers.values())
        if not total_bytes:
            return 0.0
        done_bytes = sum(min(done, total) for done, total in self._layers.values())
        return min(done_bytes / total_bytes, 1.0)


class OllamaClient:
    """Thin wrapper around the Ollama HTTP API with timeouts and clear errors."""

    def __init__(self, base_url: Optional[str] = None, connect_timeout: float = 3.0,
                 read_timeout: float = 600.0, session: Optional[requests.Session] = None) -> None:
        self.base_url = resolve_base_url(base_url)
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self._session = session or requests.Session()
        self._schema_format_supported = True

    # ------------------------------------------------------------------ transport
    def _request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None,
                 stream: bool = False, read_timeout: Optional[float] = None) -> requests.Response:
        try:
            response = self._session.request(
                method, f"{self.base_url}{path}", json=payload, stream=stream,
                timeout=(self.connect_timeout, read_timeout or self.read_timeout),
            )
        except (requests.ConnectionError, requests.ConnectTimeout) as error:
            raise OllamaUnavailableError(
                f"Could not reach Ollama at {self.base_url}. Make sure Ollama is installed and running."
            ) from error
        except requests.Timeout as error:
            raise OllamaError(f"Ollama did not answer within {read_timeout or self.read_timeout:.0f} seconds.") from error
        except requests.RequestException as error:
            raise OllamaError(f"Request to Ollama failed: {error}") from error
        if response.status_code >= 400:
            raise OllamaError(self._error_message(response))
        return response

    @staticmethod
    def _error_message(response: requests.Response) -> str:
        try:
            detail = response.json().get('error')
        except ValueError:
            detail = None
        return str(detail or response.text.strip() or f"HTTP {response.status_code}")

    # ------------------------------------------------------------------ models
    def version(self) -> Optional[str]:
        """Server version, or ``None`` when Ollama is not reachable."""
        try:
            return self._request('GET', '/api/version', read_timeout=5).json().get('version')
        except (OllamaError, ValueError):
            return None

    def is_available(self) -> bool:
        return self.version() is not None

    def list_models(self) -> List[Dict[str, Any]]:
        """Installed models as returned by ``/api/tags``."""
        data = self._request('GET', '/api/tags', read_timeout=10).json()
        return list(data.get('models') or [])

    def list_chat_models(self) -> List[str]:
        """Names of the installed models that can be used for classification."""
        return [entry['name'] for entry in self.list_models() if is_chat_model(entry)]

    def show(self, model: str) -> Dict[str, Any]:
        """Details of an installed model (``/api/show``)."""
        return self._request('POST', '/api/show', {'model': model}, read_timeout=30).json()

    def pull(self, model: str) -> Iterator[Dict[str, Any]]:
        """Download a model, yielding the status events streamed by Ollama."""
        if not is_valid_model_name(model):
            raise OllamaError(f"'{model}' is not a valid model name.")
        response = self._request('POST', '/api/pull', {'model': model, 'stream': True},
                                 stream=True, read_timeout=300)
        try:
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get('error'):
                    raise OllamaError(str(event['error']))
                yield event
        except requests.RequestException as error:
            raise OllamaError(f"The download was interrupted: {error}") from error
        finally:
            response.close()

    # ------------------------------------------------------------------ inference
    def chat(self, model: str, messages: List[Dict[str, str]],
             response_format: Optional[Union[str, Dict[str, Any]]] = None,
             options: Optional[Dict[str, Any]] = None) -> str:
        """Run a non-streaming chat completion and return the assistant's text.

        ``response_format`` may be ``"json"`` or a JSON schema. Servers older
        than Ollama 0.5 reject schemas; in that case the request is retried
        once with plain JSON mode.
        """
        payload: Dict[str, Any] = {'model': model, 'messages': messages, 'stream': False}
        if options:
            payload['options'] = options
        if isinstance(response_format, dict) and not self._schema_format_supported:
            payload['format'] = 'json'
        elif response_format is not None:
            payload['format'] = response_format
        try:
            response = self._request('POST', '/api/chat', payload)
        except OllamaUnavailableError:
            raise
        except OllamaError as error:
            if isinstance(payload.get('format'), dict) and 'format' in str(error).lower():
                self._schema_format_supported = False
                payload['format'] = 'json'
                response = self._request('POST', '/api/chat', payload)
            else:
                raise
        try:
            message = response.json().get('message') or {}
        except ValueError as error:
            raise OllamaError("Ollama returned a response that is not valid JSON.") from error
        return str(message.get('content') or '')


def describe_model(details: Dict[str, Any]) -> str:
    """Format the answer of ``/api/show`` as the summary shown in the UI."""
    info = details.get('model_info') or {}
    meta = details.get('details') or {}
    architecture = info.get('general.architecture') or meta.get('family') or 'N/A'

    def from_info(suffix: str) -> Any:
        value = info.get(f'{architecture}.{suffix}')
        if value is None:
            value = next((v for k, v in info.items() if k.endswith(f'.{suffix}')), None)
        return 'N/A' if value is None else value

    parameters = meta.get('parameter_size') or info.get('general.parameter_count') or 'N/A'
    return "\n".join([
        "",
        "📱 Model Architecture",
        "-------------------",
        f"• Architecture: {architecture}",
        f"• Parameters: {parameters}",
        f"• Quantization: {meta.get('quantization_level') or 'N/A'}",
        "",
        "🔄 Context Settings",
        "----------------",
        f"• Context Length: {from_info('context_length')}",
        f"• Embedding Length: {from_info('embedding_length')}",
        "",
    ])
