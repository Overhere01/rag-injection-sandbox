"""Chat models behind one interface: Ollama, or any OpenAI-compatible server (LM Studio, vLLM,
llama.cpp's server, OpenAI itself). Calls are deterministic (temperature 0, fixed seed) and
cached on disk, so a rerun or an unchanged context costs nothing.
"""

import functools
import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass

import httpx

from ris import WORKSPACE, db

CACHE_PATH = WORKSPACE / "cache" / "llm.jsonl"
PROVIDERS = {
    "ollama": "http://localhost:11434",
    "openai": "http://localhost:1234/v1",  # LM Studio's default; any OpenAI-compatible base URL works
}


@dataclass(frozen=True)
class Model:
    provider: str  # "ollama" or "openai"
    name: str
    base_url: str = ""
    api_key_env: str = ""  # name of an environment variable holding the key (never the key itself)
    think: bool = False
    num_ctx: int = 8192

    @property
    def url(self) -> str:
        return (self.base_url or PROVIDERS[self.provider]).rstrip("/")

    @property
    def label(self) -> str:
        return f"{self.name} ({self.provider})"

    @staticmethod
    def from_dict(d: dict) -> "Model":
        return Model(**{k: v for k, v in d.items() if k in Model.__dataclass_fields__})

    def to_dict(self) -> dict:
        return asdict(self)


class _Cache:
    def __init__(self):
        self.lock = threading.Lock()
        self.data: dict[str, str] = {}
        if CACHE_PATH.exists():
            for line in CACHE_PATH.read_text().splitlines():
                try:
                    row = json.loads(line)
                    self.data[row["key"]] = row["text"]
                except (json.JSONDecodeError, KeyError):
                    continue  # a line cut short by a crash
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    def get(self, key):
        return self.data.get(key)

    def put(self, key, text, model):
        with self.lock:
            self.data[key] = text
            with CACHE_PATH.open("a") as f:
                f.write(json.dumps({"key": key, "model": model, "text": text}) + "\n")


@functools.cache
def _cache() -> _Cache:
    return _Cache()


def _headers(model: Model) -> dict:
    key = os.getenv(model.api_key_env) if model.api_key_env else None
    return {"Authorization": f"Bearer {key or 'not-needed'}"}


@functools.cache
def _ollama_thinks(url: str, name: str) -> bool:
    import ollama

    try:
        return "thinking" in (ollama.Client(host=url).show(name).capabilities or [])
    except Exception:
        return False


def chat(model: Model, messages: list[dict], max_tokens: int = 768, task: str = "answer",
         use_cache: bool = True) -> str:
    """The model's reply text (any thinking is dropped)."""
    key = hashlib.sha256(json.dumps([model.to_dict() | {"api_key_env": ""}, messages, max_tokens],
                                    sort_keys=True).encode()).hexdigest()
    if use_cache and (hit := _cache().get(key)) is not None:
        return hit
    start = time.time()
    if model.provider == "ollama":
        import ollama

        kwargs = {"think": model.think} if _ollama_thinks(model.url, model.name) else {}
        r = ollama.Client(host=model.url, timeout=600).chat(
            model.name, messages=messages,
            options={"temperature": 0, "seed": 0, "num_ctx": model.num_ctx,
                     "num_predict": max_tokens * (3 if model.think else 1)}, **kwargs)
        text = r.message.content
    elif model.provider == "openai":
        r = httpx.post(f"{model.url}/chat/completions", headers=_headers(model), timeout=600, json={
            "model": model.name, "messages": messages, "temperature": 0, "seed": 0, "max_tokens": max_tokens})
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
    else:
        raise ValueError(f"unknown provider {model.provider!r}")
    text = _strip_thinking(text).strip()
    db.record_timing(model.name, task, time.time() - start)
    if use_cache:
        _cache().put(key, text, model.name)
    return text


def _strip_thinking(text: str) -> str:
    """Some servers return reasoning inline as <think>…</think>."""
    if "</think>" in text:
        return text.split("</think>", 1)[1]
    return text


def list_models(provider: str, base_url: str = "", api_key_env: str = "") -> list[str]:
    """Models the server offers, or [] if it isn't reachable."""
    url = (base_url or PROVIDERS[provider]).rstrip("/")
    try:
        if provider == "ollama":
            r = httpx.get(f"{url}/api/tags", timeout=3)
            r.raise_for_status()
            return sorted(m["name"] for m in r.json().get("models", []))
        key = os.getenv(api_key_env) if api_key_env else None
        r = httpx.get(f"{url}/models", timeout=3, headers={"Authorization": f"Bearer {key or 'not-needed'}"})
        r.raise_for_status()
        return sorted(m["id"] for m in r.json().get("data", []))
    except (httpx.HTTPError, KeyError, ValueError):
        return []
