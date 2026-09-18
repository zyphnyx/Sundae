"""Strict loopback-only Ollama judge helpers for E1.

The helpers never read dotenv files and reject non-loopback endpoints.  Prompt
content is deliberately omitted from the call ledger.
"""

from __future__ import annotations

import os
import socket
import time
import asyncio
from contextlib import contextmanager
from ipaddress import ip_address
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


DEFAULT_ENDPOINT = "http://127.0.0.1:11434"
DEFAULT_MODEL = "gemma4:12b"


def apply_local_only_environment() -> None:
    os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["LITELLM_TELEMETRY"] = "False"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ.pop("ANTHROPIC_API_KEY", None)
    os.environ.pop("GOOGLE_API_KEY", None)


def require_loopback(endpoint: str) -> str:
    parsed = urlparse(endpoint)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("E1 judge endpoint must be HTTP(S)")
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError(f"E1 rejects non-loopback judge endpoint: {endpoint}")
    return endpoint.rstrip("/")


def _host_is_loopback(host: Any) -> bool:
    value = str(host).strip("[]")
    if value.lower() == "localhost":
        return True
    try:
        return ip_address(value).is_loopback
    except ValueError:
        return False


@contextmanager
def loopback_only_network():
    """Block accidental evaluator egress while allowing Ollama loopback."""

    original_connect = socket.socket.connect
    original_create_connection = socket.create_connection

    def guarded_connect(sock: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) and address else address
        if not _host_is_loopback(host):
            raise RuntimeError(f"E1 blocked non-loopback network connection to {host!r}")
        return original_connect(sock, address)

    def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> socket.socket:
        host = address[0] if isinstance(address, tuple) and address else address
        if not _host_is_loopback(host):
            raise RuntimeError(f"E1 blocked non-loopback network connection to {host!r}")
        return original_create_connection(address, *args, **kwargs)

    socket.socket.connect = guarded_connect
    socket.create_connection = guarded_create_connection
    try:
        yield
    finally:
        socket.socket.connect = original_connect
        socket.create_connection = original_create_connection


class OllamaGateway:
    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        endpoint: str = DEFAULT_ENDPOINT,
        temperature: float = 0.0,
        num_predict: int = 1024,
    ) -> None:
        apply_local_only_environment()
        import ollama

        self.model = model
        self.endpoint = require_loopback(endpoint)
        self.temperature = float(temperature)
        self.num_predict = int(num_predict)
        self.client = ollama.Client(host=self.endpoint)
        self.calls: list[dict[str, Any]] = []

    @staticmethod
    def _value(response: Any, name: str, default: Any = None) -> Any:
        value = getattr(response, name, default)
        return default if value is None else value

    def chat(self, prompt: str, schema: type[Any] | None = None) -> Any:
        started = time.perf_counter()
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": str(prompt)}],
            think=False,
            format=schema.model_json_schema() if schema is not None else None,
            options={
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
        )
        wall_seconds = time.perf_counter() - started
        message = self._value(response, "message")
        content = str(getattr(message, "content", "") or "")
        self.calls.append(
            {
                "call_index": len(self.calls) + 1,
                "model": self.model,
                "endpoint": self.endpoint,
                "temperature": self.temperature,
                "num_predict": self.num_predict,
                "structured": schema is not None,
                "prompt_char_count": len(str(prompt)),
                "response_char_count": len(content),
                "prompt_tokens": self._value(response, "prompt_eval_count"),
                "output_tokens": self._value(response, "eval_count"),
                "ollama_total_duration_seconds": (
                    float(self._value(response, "total_duration", 0)) / 1_000_000_000
                ),
                "wall_seconds": wall_seconds,
                "remote": False,
            }
        )
        if schema is not None:
            return schema.model_validate_json(content)
        return content

    def batch(self, prompts: list[str]) -> list[str]:
        return [str(self.chat(prompt)) for prompt in prompts]

    def summary(self) -> dict[str, Any]:
        wall = [float(call["wall_seconds"]) for call in self.calls]
        prompt_tokens = [call.get("prompt_tokens") for call in self.calls]
        output_tokens = [call.get("output_tokens") for call in self.calls]
        return {
            "provider": "ollama",
            "runtime": "local_ollama",
            "endpoint": self.endpoint,
            "model": self.model,
            "temperature": self.temperature,
            "num_predict": self.num_predict,
            "call_count": len(self.calls),
            "wall_seconds": sum(wall),
            "input_tokens": sum(value for value in prompt_tokens if isinstance(value, int)),
            "output_tokens": sum(value for value in output_tokens if isinstance(value, int)),
            "token_accounting_available": all(isinstance(value, int) for value in prompt_tokens + output_tokens),
            "remote_calls": 0,
            "saas_login_performed": False,
            "calls": self.calls,
        }


def build_deepeval_model(gateway: OllamaGateway) -> Any:
    from deepeval.models import DeepEvalBaseLLM

    class E1DeepEvalOllama(DeepEvalBaseLLM):
        def __init__(self) -> None:
            super().__init__(gateway.model)

        def load_model(self) -> OllamaGateway:
            return gateway

        def generate(self, prompt: Any, schema: Any | None = None) -> Any:
            return gateway.chat(str(prompt), schema)

        async def a_generate(self, prompt: Any, schema: Any | None = None) -> Any:
            return self.generate(prompt, schema)

        def get_model_name(self) -> str:
            return f"{gateway.model} (local Ollama E1)"

        def supports_log_probs(self) -> bool:
            return False

        def supports_temperature(self) -> bool:
            return True

        def supports_structured_outputs(self) -> bool:
            return True

        def supports_json_mode(self) -> bool:
            return True

    return E1DeepEvalOllama()


def build_ragas_llm(
    *, model: str = DEFAULT_MODEL, endpoint: str = DEFAULT_ENDPOINT
) -> tuple[Any, "RagasHTTPUsageLedger"]:
    apply_local_only_environment()
    import httpx
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    endpoint = require_loopback(endpoint)
    ledger = RagasHTTPUsageLedger()
    http_client = httpx.AsyncClient(
        event_hooks={"request": [ledger.a_on_request], "response": [ledger.a_on_response]},
        timeout=120.0,
    )
    client = AsyncOpenAI(
        base_url=f"{endpoint}/v1",
        api_key="ollama-local-only",
        http_client=http_client,
    )
    llm = llm_factory(
        model,
        provider="openai",
        client=client,
        temperature=0,
        top_p=1,
        max_tokens=1024,
        extra_body={"think": False},
    )
    return llm, ledger


def build_ragas_direct_llm(gateway: OllamaGateway) -> Any:
    """Ragas collections bridge with explicit Ollama thinking control."""

    from ragas.llms import InstructorBaseRagasLLM

    class E1RagasOllamaLLM(InstructorBaseRagasLLM):
        def generate(self, prompt: str, response_model: type[Any]) -> Any:
            return gateway.chat(prompt, response_model)

        async def agenerate(self, prompt: str, response_model: type[Any]) -> Any:
            return await asyncio.to_thread(gateway.chat, prompt, response_model)

    return E1RagasOllamaLLM()


class RagasHTTPUsageLedger:
    """Metadata-only ledger for local OpenAI-compatible Ragas calls."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def on_request(self, request: Any) -> None:
        if not _host_is_loopback(request.url.host):
            raise RuntimeError(f"E1 blocked Ragas request to {request.url.host!r}")
        request.extensions["e1_started"] = time.perf_counter()

    def on_response(self, response: Any) -> None:
        response.read()
        started = response.request.extensions.get("e1_started", time.perf_counter())
        try:
            payload = response.json()
        except Exception:
            payload = {}
        usage = payload.get("usage") or {}
        self.calls.append(
            {
                "call_index": len(self.calls) + 1,
                "endpoint": f"{response.request.url.scheme}://{response.request.url.host}:{response.request.url.port}",
                "path": response.request.url.path,
                "status_code": response.status_code,
                "wall_seconds": time.perf_counter() - float(started),
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "remote": False,
            }
        )

    async def a_on_request(self, request: Any) -> None:
        self.on_request(request)

    async def a_on_response(self, response: Any) -> None:
        await response.aread()
        started = response.request.extensions.get("e1_started", time.perf_counter())
        try:
            payload = response.json()
        except Exception:
            payload = {}
        usage = payload.get("usage") or {}
        self.calls.append(
            {
                "call_index": len(self.calls) + 1,
                "endpoint": f"{response.request.url.scheme}://{response.request.url.host}:{response.request.url.port}",
                "path": response.request.url.path,
                "status_code": response.status_code,
                "wall_seconds": time.perf_counter() - float(started),
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "remote": False,
            }
        )

    def summary(self) -> dict[str, Any]:
        input_tokens = [call.get("input_tokens") for call in self.calls]
        output_tokens = [call.get("output_tokens") for call in self.calls]
        return {
            "call_count": len(self.calls),
            "wall_seconds": sum(float(call["wall_seconds"]) for call in self.calls),
            "input_tokens": sum(value for value in input_tokens if isinstance(value, int)),
            "output_tokens": sum(value for value in output_tokens if isinstance(value, int)),
            "token_accounting_available": all(
                isinstance(value, int) for value in input_tokens + output_tokens
            ),
            "remote_calls": 0,
            "calls": self.calls,
        }


def installed_model_fingerprint(endpoint: str = DEFAULT_ENDPOINT) -> dict[str, Any]:
    apply_local_only_environment()
    import ollama

    endpoint = require_loopback(endpoint)
    client = ollama.Client(host=endpoint)
    version = client._client.get("/api/version").json()  # official client transport; loopback guarded
    models = client.list().models
    wanted: dict[str, Any] = {}
    for model in models:
        name = str(getattr(model, "model", "") or "")
        if name in {DEFAULT_MODEL, "qwen3.5:9b"}:
            wanted[name] = {
                "name": name,
                "digest": getattr(model, "digest", None),
                "size": getattr(model, "size", None),
                "modified_at": str(getattr(model, "modified_at", "") or ""),
            }
    return {
        "provider": "ollama",
        "endpoint": endpoint,
        "ollama_version": version.get("version"),
        "models": wanted,
        "judge_available": DEFAULT_MODEL in wanted,
        "production_model_available": "qwen3.5:9b" in wanted,
        "judge_independent_from_production": DEFAULT_MODEL != "qwen3.5:9b",
        "temperature": 0,
        "remote": False,
    }
