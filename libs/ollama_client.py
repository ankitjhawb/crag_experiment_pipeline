"""
Utilities for the Ollama local inference server.

Provides:
  - Connectivity check (is_ollama_running)
  - Installed model listing (list_models)
  - Context-window detection (get_context_window)
  - Popular-model name suggestions (POPULAR_MODELS)
"""
from __future__ import annotations

OLLAMA_DEFAULT_HOST = "http://localhost:11434"

# Approximate context windows for commonly used Ollama models.
# Queried at runtime if Ollama is running; this table is the static fallback.
KNOWN_CONTEXT_WINDOWS: dict[str, int] = {
    "llama3.2":        131072,
    "llama3.1":        131072,
    "llama3.3":        131072,
    "llama3":            8192,
    "gemma3":          131072,
    "gemma2":            8192,
    "qwen3":            32768,
    "qwen2.5":          32768,
    "qwen2":            32768,
    "mistral":          32768,
    "mixtral":          32768,
    "deepseek-r1":      65536,
    "deepseek-v3":     163840,
    "phi4":             16384,
    "phi3":              4096,
    "command-r":       128000,
    "llava":             4096,
    "codellama":         4096,
    "solar":             4096,
}

# Curated list shown in the Streamlit model picker when Ollama is running
POPULAR_MODELS: list[str] = [
    "llama3.2",
    "llama3.2:1b",
    "llama3.2:3b",
    "llama3.1",
    "llama3.1:8b",
    "llama3.1:70b",
    "llama3.3",
    "gemma3",
    "gemma3:4b",
    "gemma3:12b",
    "qwen3",
    "qwen3:7b",
    "qwen3:14b",
    "qwen2.5",
    "mistral",
    "deepseek-r1",
    "deepseek-r1:7b",
    "phi4",
    "phi4-mini",
]


# ---------------------------------------------------------------------------
# Connectivity
# ---------------------------------------------------------------------------

def is_ollama_running(host: str = OLLAMA_DEFAULT_HOST) -> bool:
    """Return True if an Ollama server is reachable at *host*."""
    try:
        import requests
        r = requests.get(f"{host}/api/version", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def get_server_version(host: str = OLLAMA_DEFAULT_HOST) -> str | None:
    """Return the Ollama server version string, or None if unreachable."""
    try:
        import requests
        r = requests.get(f"{host}/api/version", timeout=3)
        if r.status_code == 200:
            return r.json().get("version", "unknown")
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Model listing
# ---------------------------------------------------------------------------

def list_models(host: str = OLLAMA_DEFAULT_HOST) -> list[str]:
    """Return model name strings for all models installed locally."""
    try:
        import requests
        r = requests.get(f"{host}/api/tags", timeout=5)
        if r.status_code == 200:
            return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        pass
    return []


def list_models_detailed(host: str = OLLAMA_DEFAULT_HOST) -> list[dict]:
    """Return full model metadata dicts (name, size, modified_at, …)."""
    try:
        import requests
        r = requests.get(f"{host}/api/tags", timeout=5)
        if r.status_code == 200:
            return r.json().get("models", [])
    except Exception:
        pass
    return []


# ---------------------------------------------------------------------------
# Context window detection
# ---------------------------------------------------------------------------

def get_context_window(model_name: str, host: str = OLLAMA_DEFAULT_HOST) -> int:
    """
    Determine the context window size for *model_name*.

    Strategy (in order):
      1. Query the running Ollama server for model_info.context_length.
      2. Check the parameters block for num_ctx.
      3. Look up the static KNOWN_CONTEXT_WINDOWS table (base model prefix match).
      4. Fall back to 4096.
    """
    try:
        import requests
        r = requests.post(
            f"{host}/api/show",
            json={"name": model_name},
            timeout=5,
        )
        if r.status_code == 200:
            data = r.json()

            # model_info may contain a context_length key
            for key, val in data.get("model_info", {}).items():
                if "context" in key.lower() and isinstance(val, (int, float)) and val > 0:
                    return int(val)

            # Parameters block may have num_ctx
            params = data.get("parameters", "")
            for line in str(params).split("\n"):
                if "num_ctx" in line:
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            return int(parts[-1])
                        except ValueError:
                            pass
    except Exception:
        pass

    # Static table lookup — match by base model name (strip tag)
    base = model_name.split(":")[0].lower()
    for key, val in KNOWN_CONTEXT_WINDOWS.items():
        if base == key or base.startswith(key):
            return val

    return 4096


# ---------------------------------------------------------------------------
# Model pull helper (used by UI)
# ---------------------------------------------------------------------------

def pull_model(model_name: str, host: str = OLLAMA_DEFAULT_HOST) -> bool:
    """
    Initiate a model pull on the Ollama server.

    Returns True if the request was accepted (pull started), False otherwise.
    Note: the actual download is async on the server; this just fires the request.
    """
    try:
        import requests
        r = requests.post(
            f"{host}/api/pull",
            json={"name": model_name},
            timeout=10,
            stream=True,
        )
        return r.status_code == 200
    except Exception:
        return False
