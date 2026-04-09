"""
OpenRouter model registry with pricing and context-window metadata.

Prices are sourced from https://openrouter.ai/models (April 2026) and stored
in $/1 M tokens (input / output).  Helper functions convert to $/1 K tokens
for compatibility with the existing CostTracker pricing table.

Add new models or update prices here — the Streamlit UI and cost estimates
pull from this single source of truth.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Model registry
# Format per entry:
#   "provider/model-id": {
#       "label":    human-readable display name,
#       "input":    $/1 M input  tokens,
#       "output":   $/1 M output tokens,
#       "context":  context window in tokens,
#       "free":     True if the model is on the free tier,
#   }
# ---------------------------------------------------------------------------

MODELS: dict[str, dict] = {

    # ── OpenAI ────────────────────────────────────────────────────────────────
    "openai/gpt-4.1":           {"label": "GPT-4.1",           "input": 2.00,  "output": 8.00,  "context": 1_047_576, "free": False},
    "openai/gpt-4.1-mini":      {"label": "GPT-4.1 Mini",      "input": 0.40,  "output": 1.60,  "context": 1_047_576, "free": False},
    "openai/gpt-4.1-nano":      {"label": "GPT-4.1 Nano",      "input": 0.10,  "output": 0.40,  "context": 1_047_576, "free": False},
    "openai/gpt-4o":            {"label": "GPT-4o",            "input": 2.50,  "output": 10.00, "context": 128_000,   "free": False},
    "openai/gpt-4o-mini":       {"label": "GPT-4o Mini",       "input": 0.15,  "output": 0.60,  "context": 128_000,   "free": False},
    "openai/o3":                {"label": "o3",                "input": 10.00, "output": 40.00, "context": 200_000,   "free": False},
    "openai/o4-mini":           {"label": "o4-mini",           "input": 1.10,  "output": 4.40,  "context": 200_000,   "free": False},
    "openai/o3-mini":           {"label": "o3-mini",           "input": 1.10,  "output": 4.40,  "context": 200_000,   "free": False},
    "openai/gpt-3.5-turbo":     {"label": "GPT-3.5 Turbo",     "input": 0.50,  "output": 1.50,  "context":  16_385,   "free": False},

    # ── Anthropic ─────────────────────────────────────────────────────────────
    "anthropic/claude-opus-4":          {"label": "Claude Opus 4",          "input": 15.00, "output": 75.00, "context": 200_000, "free": False},
    "anthropic/claude-sonnet-4":        {"label": "Claude Sonnet 4",        "input": 3.00,  "output": 15.00, "context": 200_000, "free": False},
    "anthropic/claude-3.7-sonnet":      {"label": "Claude 3.7 Sonnet",      "input": 3.00,  "output": 15.00, "context": 200_000, "free": False},
    "anthropic/claude-3.5-sonnet":      {"label": "Claude 3.5 Sonnet",      "input": 3.00,  "output": 15.00, "context": 200_000, "free": False},
    "anthropic/claude-3.5-haiku":       {"label": "Claude 3.5 Haiku",       "input": 0.80,  "output": 4.00,  "context": 200_000, "free": False},
    "anthropic/claude-3-haiku":         {"label": "Claude 3 Haiku",         "input": 0.25,  "output": 1.25,  "context": 200_000, "free": False},

    # ── Google ────────────────────────────────────────────────────────────────
    "google/gemini-2.5-pro":            {"label": "Gemini 2.5 Pro",         "input": 1.25,  "output": 10.00, "context": 1_048_576, "free": False},
    "google/gemini-2.5-flash":          {"label": "Gemini 2.5 Flash",       "input": 0.15,  "output": 0.60,  "context": 1_048_576, "free": False},
    "google/gemini-2.5-flash-lite":     {"label": "Gemini 2.5 Flash Lite",  "input": 0.075, "output": 0.30,  "context": 1_048_576, "free": False},
    "google/gemini-2.0-flash":          {"label": "Gemini 2.0 Flash",       "input": 0.10,  "output": 0.40,  "context": 1_048_576, "free": False},
    "google/gemini-2.0-flash-lite":     {"label": "Gemini 2.0 Flash Lite",  "input": 0.075, "output": 0.30,  "context": 1_048_576, "free": False},
    "google/gemini-2.0-flash-exp:free": {"label": "Gemini 2.0 Flash (Free)","input": 0.0,   "output": 0.0,   "context": 1_048_576, "free": True},

    # ── Meta Llama ────────────────────────────────────────────────────────────
    "meta-llama/llama-4-scout":                  {"label": "Llama 4 Scout",          "input": 0.17,  "output": 0.17,  "context": 10_000_000, "free": False},
    "meta-llama/llama-4-maverick":               {"label": "Llama 4 Maverick",       "input": 0.22,  "output": 0.88,  "context":    131_072, "free": False},
    "meta-llama/llama-3.3-70b-instruct":         {"label": "Llama 3.3 70B",          "input": 0.12,  "output": 0.30,  "context":    131_072, "free": False},
    "meta-llama/llama-3.1-405b-instruct":        {"label": "Llama 3.1 405B",         "input": 2.70,  "output": 2.70,  "context":    131_072, "free": False},
    "meta-llama/llama-3.1-70b-instruct":         {"label": "Llama 3.1 70B",          "input": 0.40,  "output": 0.40,  "context":    131_072, "free": False},
    "meta-llama/llama-3.1-8b-instruct":          {"label": "Llama 3.1 8B",           "input": 0.06,  "output": 0.06,  "context":    131_072, "free": False},
    "meta-llama/llama-3.1-8b-instruct:free":     {"label": "Llama 3.1 8B (Free)",    "input": 0.0,   "output": 0.0,   "context":    131_072, "free": True},

    # ── Mistral ───────────────────────────────────────────────────────────────
    "mistralai/mistral-large-2411":              {"label": "Mistral Large 24.11",    "input": 2.00,  "output": 6.00,  "context": 131_072, "free": False},
    "mistralai/mistral-small-3.2-24b-instruct":  {"label": "Mistral Small 3.2 24B",  "input": 0.05,  "output": 0.10,  "context": 128_000, "free": False},
    "mistralai/mistral-small-3.1-24b-instruct":  {"label": "Mistral Small 3.1 24B",  "input": 0.10,  "output": 0.30,  "context": 128_000, "free": False},
    "mistralai/mixtral-8x22b-instruct":          {"label": "Mixtral 8x22B",          "input": 0.90,  "output": 0.90,  "context":  65_536, "free": False},
    "mistralai/mistral-7b-instruct":             {"label": "Mistral 7B",             "input": 0.06,  "output": 0.06,  "context":  32_768, "free": False},
    "mistralai/mistral-7b-instruct:free":        {"label": "Mistral 7B (Free)",      "input": 0.0,   "output": 0.0,   "context":  32_768, "free": True},

    # ── DeepSeek ──────────────────────────────────────────────────────────────
    "deepseek/deepseek-chat-v3-5":               {"label": "DeepSeek Chat V3.5",     "input": 0.27,  "output": 1.10,  "context":  65_536, "free": False},
    "deepseek/deepseek-r1":                      {"label": "DeepSeek R1",            "input": 0.50,  "output": 2.18,  "context": 163_840, "free": False},
    "deepseek/deepseek-r1-distill-llama-70b":    {"label": "DeepSeek R1 Llama 70B",  "input": 0.23,  "output": 0.69,  "context": 131_072, "free": False},
    "deepseek/deepseek-r1:free":                 {"label": "DeepSeek R1 (Free)",     "input": 0.0,   "output": 0.0,   "context": 163_840, "free": True},
    "deepseek/deepseek-prover-v2":               {"label": "DeepSeek Prover V2",     "input": 0.50,  "output": 2.18,  "context": 163_840, "free": False},

    # ── Qwen ──────────────────────────────────────────────────────────────────
    "qwen/qwen3-235b-a22b":                      {"label": "Qwen3 235B-A22B",        "input": 0.13,  "output": 0.60,  "context":  40_960, "free": False},
    "qwen/qwen3-30b-a3b":                        {"label": "Qwen3 30B-A3B",          "input": 0.05,  "output": 0.25,  "context":  40_960, "free": False},
    "qwen/qwen3-14b":                            {"label": "Qwen3 14B",              "input": 0.08,  "output": 0.30,  "context":  40_960, "free": False},
    "qwen/qwen3-8b":                             {"label": "Qwen3 8B",               "input": 0.03,  "output": 0.10,  "context":  40_960, "free": False},
    "qwen/qwen2.5-72b-instruct":                 {"label": "Qwen2.5 72B",            "input": 0.35,  "output": 0.40,  "context": 131_072, "free": False},
    "qwen/qwen2.5-7b-instruct":                  {"label": "Qwen2.5 7B",             "input": 0.10,  "output": 0.20,  "context": 131_072, "free": False},

    # ── Cohere ────────────────────────────────────────────────────────────────
    "cohere/command-r-plus-08-2024":             {"label": "Command R+ (Aug 2024)",  "input": 2.50,  "output": 10.00, "context": 128_000, "free": False},
    "cohere/command-r7b-12-2024":                {"label": "Command R7B (Dec 2024)", "input": 0.04,  "output": 0.15,  "context": 128_000, "free": False},

    # ── NVIDIA ────────────────────────────────────────────────────────────────
    "nvidia/llama-3.1-nemotron-ultra-253b-v1":   {"label": "Nemotron Ultra 253B",    "input": 0.50,  "output": 1.50,  "context": 131_072, "free": False},
    "nvidia/llama-3.1-nemotron-70b-instruct":    {"label": "Nemotron 70B",           "input": 0.35,  "output": 0.40,  "context": 131_072, "free": False},

    # ── Microsoft / Phi ───────────────────────────────────────────────────────
    "microsoft/phi-4":                           {"label": "Phi-4",                  "input": 0.07,  "output": 0.14,  "context":  16_384, "free": False},
    "microsoft/phi-4-multimodal-instruct":       {"label": "Phi-4 Multimodal",       "input": 0.05,  "output": 0.10,  "context": 131_072, "free": False},

    # ── 01.AI / Yi ────────────────────────────────────────────────────────────
    "01-ai/yi-large":                            {"label": "Yi Large",               "input": 3.00,  "output": 3.00,  "context": 32_768, "free": False},

    # ── Perplexity ────────────────────────────────────────────────────────────
    "perplexity/sonar-pro":                      {"label": "Sonar Pro",              "input": 3.00,  "output": 15.00, "context": 200_000, "free": False},
    "perplexity/sonar":                          {"label": "Sonar",                  "input": 1.00,  "output": 1.00,  "context": 200_000, "free": False},
}

# Provider grouping — used by the Streamlit model picker
PROVIDERS: dict[str, list[str]] = {
    "OpenAI":       [k for k in MODELS if k.startswith("openai/")],
    "Anthropic":    [k for k in MODELS if k.startswith("anthropic/")],
    "Google":       [k for k in MODELS if k.startswith("google/")],
    "Meta Llama":   [k for k in MODELS if k.startswith("meta-llama/")],
    "Mistral":      [k for k in MODELS if k.startswith("mistralai/")],
    "DeepSeek":     [k for k in MODELS if k.startswith("deepseek/")],
    "Qwen":         [k for k in MODELS if k.startswith("qwen/")],
    "Cohere":       [k for k in MODELS if k.startswith("cohere/")],
    "NVIDIA":       [k for k in MODELS if k.startswith("nvidia/")],
    "Microsoft":    [k for k in MODELS if k.startswith("microsoft/")],
    "Perplexity":   [k for k in MODELS if k.startswith("perplexity/")],
    "Others":       [k for k in MODELS if not any(
        k.startswith(p) for p in (
            "openai/", "anthropic/", "google/", "meta-llama/",
            "mistralai/", "deepseek/", "qwen/", "cohere/",
            "nvidia/", "microsoft/", "perplexity/",
        )
    )],
}

# Free models for quick access
FREE_MODELS: list[str] = [k for k, v in MODELS.items() if v["free"]]

# Default recommended model for CRAG evaluation (fast + cheap)
DEFAULT_MODEL = "meta-llama/llama-3.3-70b-instruct"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def pricing_per_1k(model_id: str) -> dict[str, float]:
    """Return {input: $/1K, output: $/1K} — compatible with CostTracker."""
    m = MODELS.get(model_id, {"input": 0.0, "output": 0.0})
    return {
        "input":  m["input"]  / 1000.0,
        "output": m["output"] / 1000.0,
    }


def cost_for_tokens(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Compute total cost in USD for the given token counts."""
    rates = pricing_per_1k(model_id)
    return (
        input_tokens  * rates["input"]
        + output_tokens * rates["output"]
    )


def label(model_id: str) -> str:
    """Return the human-readable label for a model ID."""
    m = MODELS.get(model_id)
    if m:
        return m["label"]
    # Fallback: strip provider prefix
    return model_id.split("/", 1)[-1] if "/" in model_id else model_id


def context_window(model_id: str) -> int:
    return MODELS.get(model_id, {}).get("context", 4096)


def all_model_ids() -> list[str]:
    return list(MODELS.keys())


def models_for_provider(provider: str) -> list[str]:
    return PROVIDERS.get(provider, [])


def price_tag(model_id: str) -> str:
    """Return a short string like '$0.15 / $0.60 per 1M' for display."""
    m = MODELS.get(model_id, {})
    inp  = m.get("input",  0.0)
    out  = m.get("output", 0.0)
    if inp == 0.0 and out == 0.0:
        return "FREE"
    return f"${inp:.3g} / ${out:.3g} per 1M"


def as_cost_tracker_pricing(model_id: str) -> dict:
    """Return a custom_pricing dict ready for CostTracker({model: ...})."""
    return {model_id: pricing_per_1k(model_id)}
