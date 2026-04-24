"""
Static registry of Fireworks AI models with pricing and metadata.

Pricing source: https://fireworks.ai/pricing (per 1M tokens, converted to per 1K below).
Model IDs use the Fireworks format: accounts/fireworks/models/<name>

Paper note (arXiv 2502.14137): outputs must follow the #### separator convention:
  - Retrieval reflection : movie_name####judgment  (0 or 1)
  - Reflect-and-rerank   : movie_name####rating    (-2..+2)
  - Recommendations      : one movie title per line (20 lines)
All models below reliably follow structured-output instructions needed for this format.
"""

# ---------------------------------------------------------------------------
# Model registry
# Each entry: {label, input_per_1m, output_per_1m, context_window, description}
# ---------------------------------------------------------------------------
MODELS: dict[str, dict] = {
    # ---- Llama 3.x family ----
    "accounts/fireworks/models/llama-v3p3-70b-instruct": {
        "label":          "Llama 3.3 70B Instruct",
        "provider":       "Meta",
        "input_per_1m":   0.90,
        "output_per_1m":  0.90,
        "context_window": 131_072,
        "description":    "Latest Llama 70B — strong instruction following, recommended for CRAG",
        "free":           False,
    },
    "accounts/fireworks/models/llama-v3p1-70b-instruct": {
        "label":          "Llama 3.1 70B Instruct",
        "provider":       "Meta",
        "input_per_1m":   0.90,
        "output_per_1m":  0.90,
        "context_window": 131_072,
        "description":    "Llama 3.1 70B with 128K context",
        "free":           False,
    },
    "accounts/fireworks/models/llama-v3p1-8b-instruct": {
        "label":          "Llama 3.1 8B Instruct",
        "provider":       "Meta",
        "input_per_1m":   0.10,
        "output_per_1m":  0.10,
        "context_window": 131_072,
        "description":    "Compact Llama 3.1 — fast and very cheap",
        "free":           False,
    },
    "accounts/fireworks/models/llama-v3p1-405b-instruct": {
        "label":          "Llama 3.1 405B Instruct",
        "provider":       "Meta",
        "input_per_1m":   3.00,
        "output_per_1m":  3.00,
        "context_window": 131_072,
        "description":    "Largest open Llama — maximum quality",
        "free":           False,
    },
    "accounts/fireworks/models/llama-v3p2-3b-instruct": {
        "label":          "Llama 3.2 3B Instruct",
        "provider":       "Meta",
        "input_per_1m":   0.10,
        "output_per_1m":  0.10,
        "context_window": 131_072,
        "description":    "Smallest Llama 3.2 — ultra-cheap prototyping",
        "free":           False,
    },
    # ---- DeepSeek family ----
    "accounts/fireworks/models/deepseek-v3p1": {
        "label":          "DeepSeek V3.1",
        "provider":       "DeepSeek",
        "input_per_1m":   0.22,
        "output_per_1m":  0.88,
        "context_window": 65_536,
        "description":    "DeepSeek V3.1 — best value for quality/cost on Fireworks",
        "free":           False,
    },
    "accounts/fireworks/models/deepseek-v3": {
        "label":          "DeepSeek V3",
        "provider":       "DeepSeek",
        "input_per_1m":   0.22,
        "output_per_1m":  0.88,
        "context_window": 65_536,
        "description":    "DeepSeek V3 — excellent instruction following",
        "free":           False,
    },
    "accounts/fireworks/models/deepseek-r1": {
        "label":          "DeepSeek R1",
        "provider":       "DeepSeek",
        "input_per_1m":   8.00,
        "output_per_1m":  8.00,
        "context_window": 65_536,
        "description":    "DeepSeek R1 reasoning model — high quality, slower",
        "free":           False,
    },
    # ---- Mistral / Mixtral family ----
    "accounts/fireworks/models/mixtral-8x22b-instruct": {
        "label":          "Mixtral 8x22B Instruct",
        "provider":       "Mistral",
        "input_per_1m":   0.90,
        "output_per_1m":  0.90,
        "context_window": 65_536,
        "description":    "Large MoE model from Mistral — strong reasoning",
        "free":           False,
    },
    "accounts/fireworks/models/mixtral-8x7b-instruct": {
        "label":          "Mixtral 8x7B Instruct",
        "provider":       "Mistral",
        "input_per_1m":   0.50,
        "output_per_1m":  0.50,
        "context_window": 32_768,
        "description":    "Classic Mixtral MoE — good quality at low cost",
        "free":           False,
    },
    "accounts/fireworks/models/mistral-7b-instruct-v0p2": {
        "label":          "Mistral 7B Instruct v0.2",
        "provider":       "Mistral",
        "input_per_1m":   0.10,
        "output_per_1m":  0.10,
        "context_window": 32_768,
        "description":    "Compact Mistral 7B — cheapest option",
        "free":           False,
    },
    # ---- Qwen family ----
    "accounts/fireworks/models/qwen2p5-72b-instruct": {
        "label":          "Qwen 2.5 72B Instruct",
        "provider":       "Alibaba",
        "input_per_1m":   0.90,
        "output_per_1m":  0.90,
        "context_window": 131_072,
        "description":    "Alibaba Qwen 2.5 72B — excellent multilingual quality",
        "free":           False,
    },
    "accounts/fireworks/models/qwen2p5-7b-instruct": {
        "label":          "Qwen 2.5 7B Instruct",
        "provider":       "Alibaba",
        "input_per_1m":   0.10,
        "output_per_1m":  0.10,
        "context_window": 131_072,
        "description":    "Compact Qwen 2.5 — cheap and fast",
        "free":           False,
    },
    # ---- Google Gemma ----
    "accounts/fireworks/models/gemma2-9b-it": {
        "label":          "Gemma 2 9B IT",
        "provider":       "Google",
        "input_per_1m":   0.20,
        "output_per_1m":  0.20,
        "context_window": 8_192,
        "description":    "Google Gemma 2 9B instruction-tuned",
        "free":           False,
    },
}

# Default model for CRAG evaluation (good balance of quality / cost)
DEFAULT_MODEL = "accounts/fireworks/models/llama-v3p3-70b-instruct"

# Hardcoded API key (override via FIREWORKS_API_KEY env var or app.py input)
HARDCODED_API_KEY = "fw_ECTt7BBXSXBxX39mKurNXm"


# ---------------------------------------------------------------------------
# Helper functions (mirror the openrouter_models.py interface)
# ---------------------------------------------------------------------------
def pricing_per_1k(model_id: str) -> dict:
    """Return {"input": $/1K, "output": $/1K} for a model."""
    m = MODELS.get(model_id, {})
    return {
        "input":  m.get("input_per_1m",  0.90) / 1000.0,
        "output": m.get("output_per_1m", 0.90) / 1000.0,
    }


def cost_for_tokens(model_id: str, input_tokens: int, output_tokens: int) -> float:
    """Return estimated USD cost for the given token counts."""
    p = pricing_per_1k(model_id)
    return (input_tokens * p["input"] + output_tokens * p["output"]) / 1000.0


def label(model_id: str) -> str:
    return MODELS.get(model_id, {}).get("label", model_id)


def context_window(model_id: str) -> int:
    return MODELS.get(model_id, {}).get("context_window", 32_768)


def providers() -> list[str]:
    """Return sorted list of unique provider names."""
    return sorted({m["provider"] for m in MODELS.values()})


def models_by_provider() -> dict[str, list[str]]:
    """Return {provider: [model_id, ...]} sorted by provider then model label."""
    result: dict[str, list] = {}
    for mid, meta in MODELS.items():
        p = meta["provider"]
        result.setdefault(p, []).append(mid)
    for p in result:
        result[p].sort(key=lambda m: MODELS[m]["label"])
    return dict(sorted(result.items()))
