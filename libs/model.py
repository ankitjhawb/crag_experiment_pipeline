"""
LLM routing, collaborative filtering retrieval, and cost tracking.

Supported backends:
  openai        — OpenAI Chat Completions API
  openrouter    — OpenRouter unified API (hundreds of models, OpenAI-compatible)
  fireworks     — Fireworks AI (100+ open-source models, OpenAI-compatible)
  bedrock       — AWS Bedrock Converse API
  local         — Any OpenAI-compatible local server (LM Studio, Ollama /v1)
  ollama        — Native Ollama Python client (ollama.chat)
  vllm          — vLLM inference server (OpenAI-compatible, self-hosted / AWS)
  nflx_copilot  — Netflix internal proxy (legacy)
"""

import os
import json
import time
import threading
import datetime
from copy import deepcopy

import numpy as np


# ---------------------------------------------------------------------------
# Per-1K-token pricing table for cost estimation
# ---------------------------------------------------------------------------
COST_PER_1K_TOKENS = {
    # OpenAI
    "gpt-4o":                                    {"input": 0.0025,  "output": 0.010},
    "gpt-4o-mini":                               {"input": 0.00015, "output": 0.0006},
    "gpt-4-turbo":                               {"input": 0.010,   "output": 0.030},
    "gpt-3.5-turbo":                             {"input": 0.0005,  "output": 0.0015},
    # AWS Bedrock — Anthropic Claude
    "anthropic.claude-3-5-sonnet-20241022-v2:0": {"input": 0.003,   "output": 0.015},
    "anthropic.claude-3-haiku-20240307-v1:0":    {"input": 0.00025, "output": 0.00125},
    "anthropic.claude-3-opus-20240229-v1:0":     {"input": 0.015,   "output": 0.075},
    # AWS Bedrock — Meta Llama 3
    "meta.llama3-70b-instruct-v1:0":             {"input": 0.00099, "output": 0.00099},
    "meta.llama3-8b-instruct-v1:0":              {"input": 0.0003,  "output": 0.0006},
    # AWS Bedrock — Mistral
    "mistral.mistral-large-2402-v1:0":           {"input": 0.004,   "output": 0.012},
    # Fireworks AI — pricing per 1K tokens (converted from $/1M on fireworks.ai/pricing)
    "accounts/fireworks/models/llama-v3p3-70b-instruct":   {"input": 0.0009,  "output": 0.0009},
    "accounts/fireworks/models/llama-v3p1-70b-instruct":   {"input": 0.0009,  "output": 0.0009},
    "accounts/fireworks/models/llama-v3p1-8b-instruct":    {"input": 0.0001,  "output": 0.0001},
    "accounts/fireworks/models/llama-v3p1-405b-instruct":  {"input": 0.003,   "output": 0.003},
    "accounts/fireworks/models/deepseek-v3":               {"input": 0.00022, "output": 0.00088},
    "accounts/fireworks/models/deepseek-v3p1":             {"input": 0.00022, "output": 0.00088},
    "accounts/fireworks/models/deepseek-r1":               {"input": 0.008,   "output": 0.008},
    "accounts/fireworks/models/mixtral-8x7b-instruct":     {"input": 0.0005,  "output": 0.0005},
    "accounts/fireworks/models/mixtral-8x22b-instruct":    {"input": 0.0009,  "output": 0.0009},
    "accounts/fireworks/models/qwen2p5-72b-instruct":      {"input": 0.0009,  "output": 0.0009},
    "accounts/fireworks/models/mistral-7b-instruct-v0p2":  {"input": 0.0001,  "output": 0.0001},
    "accounts/fireworks/models/gemma2-9b-it":              {"input": 0.0002,  "output": 0.0002},
    # Ollama / local — zero by default; user overrides via custom_pricing in config
    "__local__":                                           {"input": 0.0,     "output": 0.0},
}


# ---------------------------------------------------------------------------
# CostTracker
# ---------------------------------------------------------------------------
class CostTracker:
    """Thread-safe accumulator for per-stage LLM API cost and token usage."""

    def __init__(self, custom_pricing: dict | None = None):
        """
        Args:
            custom_pricing: Optional override pricing table.
                Format: {model_name: {"input": $/1K, "output": $/1K}}
                Takes precedence over COST_PER_1K_TOKENS.
        """
        self._lock = threading.Lock()
        self._stages: dict = {}
        self._log: list = []
        self._custom_pricing: dict = custom_pricing or {}

    def record(self, stage: str, model: str, prompt_tokens: int, completion_tokens: int):
        # Custom pricing takes precedence; fall back to global table; then zero
        rates = (
            self._custom_pricing.get(model)
            or COST_PER_1K_TOKENS.get(model)
            or COST_PER_1K_TOKENS.get("__local__")
            or {"input": 0.0, "output": 0.0}
        )
        cost = (prompt_tokens * rates["input"] + completion_tokens * rates["output"]) / 1000.0
        with self._lock:
            if stage not in self._stages:
                self._stages[stage] = {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost": 0.0,
                }
            s = self._stages[stage]
            s["calls"] += 1
            s["prompt_tokens"] += prompt_tokens
            s["completion_tokens"] += completion_tokens
            s["cost"] += cost
            self._log.append({
                "stage": stage,
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost": round(cost, 6),
            })

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            for record in self._log:
                f.write(json.dumps(record) + "\n")

    def summary(self):
        total_cost = sum(s["cost"] for s in self._stages.values())
        all_p = sum(s["prompt_tokens"] for s in self._stages.values())
        all_c = sum(s["completion_tokens"] for s in self._stages.values())
        print("\n=== Cost Summary ===")
        print(f"{'Stage':<38} {'Calls':>6} {'Prompt':>10} {'Completion':>12} {'Cost':>10}")
        print("-" * 82)
        for stage, s in self._stages.items():
            print(
                f"{stage:<38} {s['calls']:>6} {s['prompt_tokens']:>10} "
                f"{s['completion_tokens']:>12} ${s['cost']:>9.4f}"
            )
        print("-" * 82)
        print(f"{'TOTAL':<38} {'':>6} {all_p:>10} {all_c:>12} ${total_cost:>9.4f}")


# ---------------------------------------------------------------------------
# LLMRouter
# ---------------------------------------------------------------------------
class LLMRouter:
    """
    Unified interface for multiple LLM backends.

    Supported backends:
      openai        — OpenAI API (requires OPENAI_API_KEY env var)
      bedrock       — AWS Bedrock Converse API (requires boto3 + AWS credentials)
      local         — Any OpenAI-compatible local server (vLLM, Ollama, LM Studio)
      nflx_copilot  — Netflix internal proxy (legacy)

    All backends return a normalised dict with the OpenAI response schema so
    that the rest of the pipeline (utils.py parsing) requires no changes:
        {'choices': [{'message': {'content': '...'}}], 'usage': {...}}
    """

    def __init__(self, backend: str, model: str, temperature: float, max_tokens: int, **kwargs):
        self.backend = backend
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        if backend == "openai":
            import openai as _openai
            self._client = _openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            if os.environ.get("OPENAI_ORG"):
                self._client.organization = os.environ["OPENAI_ORG"]

        elif backend == "bedrock":
            import boto3
            self._client = boto3.client(
                "bedrock-runtime",
                region_name=kwargs.get("bedrock_region", "us-east-1"),
            )

        elif backend == "openrouter":
            import openai as _openai
            api_key = (
                kwargs.get("openrouter_api_key")
                or os.environ.get("OPENROUTER_API_KEY", "")
            )
            self._client = _openai.OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=api_key,
                default_headers={
                    # Optional — allows app to appear on OpenRouter leaderboards
                    "HTTP-Referer": kwargs.get("http_referer", "https://github.com/crag-pipeline"),
                    "X-Title":      kwargs.get("app_title",   "CRAG Pipeline"),
                },
            )

        elif backend == "fireworks":
            # Fireworks AI — OpenAI-compatible endpoint.
            # Model IDs use the format: accounts/fireworks/models/<name>
            # Docs: https://docs.fireworks.ai/guides/querying-text-models
            import openai as _openai
            api_key = (
                kwargs.get("fireworks_api_key")
                or os.environ.get("FIREWORKS_API_KEY", "fw_ECTt7BBXSXBxX39mKurNXm")
            )
            self._client = _openai.OpenAI(
                base_url="https://api.fireworks.ai/inference/v1",
                api_key=api_key,
            )

        elif backend == "local":
            import openai as _openai
            self._client = _openai.OpenAI(
                base_url=kwargs.get("local_base_url", "http://localhost:11434/v1"),
                api_key=kwargs.get("local_api_key", "ollama"),
            )

        elif backend == "vllm":
            # vLLM exposes an OpenAI-compatible API.
            # For AWS-hosted vLLM use the public endpoint, e.g.
            #   http://ec2-1-2-3-4.compute-1.amazonaws.com:8000/v1
            import openai as _openai
            self._client = _openai.OpenAI(
                base_url=kwargs.get("vllm_base_url", "http://localhost:8000/v1"),
                api_key=kwargs.get("vllm_api_key", "EMPTY"),
            )

        elif backend == "ollama":
            try:
                import ollama as _ollama_lib
            except ImportError as exc:
                raise ImportError(
                    "The 'ollama' package is required for the ollama backend. "
                    "Run: pip install ollama"
                ) from exc
            host = kwargs.get("ollama_host", "http://localhost:11434")
            self._ollama_client = _ollama_lib.Client(host=host)

        elif backend == "nflx_copilot":
            import nflx_copilot as ncp
            ncp.project_id = kwargs.get("project_id", "reddit")
            self._client = ncp

        else:
            raise ValueError(
                f"Unknown backend: {backend!r}. "
                "Choose from: openai, openrouter, fireworks, bedrock, local, vllm, ollama, nflx_copilot"
            )

    # ------------------------------------------------------------------
    @property
    def has_batch_support(self) -> bool:
        """True for backends that support OpenAI-style batch file submission."""
        return self.backend in ("openai", "openrouter", "fireworks")

    # ------------------------------------------------------------------
    def call(self, messages: list) -> dict:
        """Send messages and return a normalised response dict."""
        if self.backend in ("openai", "openrouter", "fireworks", "local", "vllm"):
            return self._call_openai_sdk(messages)
        elif self.backend == "bedrock":
            return self._call_bedrock(messages)
        elif self.backend == "ollama":
            return self._call_ollama(messages)
        elif self.backend == "nflx_copilot":
            return self._call_nflx(messages)

    # ------------------------------------------------------------------
    def _call_openai_sdk(self, messages: list) -> dict:
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=messages,
        )
        return {
            "id": resp.id,
            "model": resp.model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": resp.choices[0].message.content,
                },
                "finish_reason": resp.choices[0].finish_reason,
            }],
            "usage": {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            },
        }

    def _call_bedrock(self, messages: list) -> dict:
        bedrock_messages, system_content = [], []
        for msg in messages:
            if msg["role"] == "system":
                system_content.append({"text": msg["content"]})
            else:
                bedrock_messages.append({
                    "role": msg["role"],
                    "content": [{"text": msg["content"]}],
                })

        kwargs = {
            "modelId": self.model,
            "messages": bedrock_messages,
            "inferenceConfig": {
                "temperature": self.temperature,
                "maxTokens": self.max_tokens,
            },
        }
        if system_content:
            kwargs["system"] = system_content

        resp = self._client.converse(**kwargs)
        content = resp["output"]["message"]["content"][0]["text"]
        usage = resp.get("usage", {})
        return {
            "model": self.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": usage.get("inputTokens", 0),
                "completion_tokens": usage.get("outputTokens", 0),
                "total_tokens": usage.get("totalTokens", 0),
            },
        }

    def _call_ollama(self, messages: list) -> dict:
        """Native Ollama client call.  Returns prompt_eval_count / eval_count token usage."""
        resp = self._ollama_client.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        )
        prompt_tokens     = getattr(resp, "prompt_eval_count", 0) or 0
        completion_tokens = getattr(resp, "eval_count", 0) or 0
        return {
            "model": self.model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": resp.message.content,
                },
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens":     prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens":      prompt_tokens + completion_tokens,
            },
        }

    def _call_nflx(self, messages: list) -> dict:
        resp = self._client.ChatCompletion.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=messages,
        )
        # nflx_copilot returns a dict-like OpenAIObject; normalise to plain dict
        if hasattr(resp, "to_dict"):
            return resp.to_dict()
        if hasattr(resp, "model_dump"):
            return resp.model_dump()
        return dict(resp) if not isinstance(resp, dict) else resp


# ---------------------------------------------------------------------------
# Collaborative filtering retrieval
# ---------------------------------------------------------------------------
def cf_retrieve(
    imdb_ids,
    sim_mat,
    imdb_id2row,
    imdb_id2col,
    col2imdb_id,
    id2name,
    K,
    id2year=None,
    recency_weight=0.0,
    current_year=None,
):
    """
    Retrieve top-K candidates via collaborative filtering.

    Args:
        imdb_ids:       Context movie IMDB IDs to query with.
        sim_mat:        Item-item similarity matrix (rows=context, cols=candidates).
        imdb_id2row:    IMDB ID → row index.
        imdb_id2col:    IMDB ID → col index.
        col2imdb_id:    Col index → IMDB ID.
        id2name:        IMDB ID → canonical title string.
        K:              Number of candidates to return.
        id2year:        Optional IMDB ID → release year for recency weighting.
        recency_weight: Exponential decay rate on item age (years). 0 = disabled.
        current_year:   Reference year for age calculation (default: current year).
    """
    total_sim = np.zeros(sim_mat.shape[1])

    for imdb_id in imdb_ids:
        if imdb_id in imdb_id2row:
            total_sim += sim_mat[imdb_id2row[imdb_id]]

    # Prevent self-recommendation
    for imdb_id in imdb_ids:
        if imdb_id in imdb_id2col:
            total_sim[imdb_id2col[imdb_id]] = 0

    # Recency decay: boost newer items by exponentially down-weighting older ones
    if recency_weight > 0.0 and id2year is not None:
        if current_year is None:
            current_year = datetime.datetime.now().year
        for col, imdb_id in col2imdb_id.items():
            year = id2year.get(imdb_id)
            if year is not None:
                age = max(0, current_year - int(year))
                total_sim[col] *= np.exp(-recency_weight * age)

    sorted_indices = np.argsort(-total_sim)
    top_k_names, top_k_scores = [], []
    for idx in sorted_indices:
        if total_sim[idx] > 0:
            imdb_id = col2imdb_id[idx]
            top_k_names.append(id2name[imdb_id])
            top_k_scores.append(float(total_sim[idx]))
        if len(top_k_names) >= K:
            break

    return top_k_names, top_k_scores


# ---------------------------------------------------------------------------
# LLM call wrapper
# ---------------------------------------------------------------------------
def get_response(
    index,
    text,
    prompt_text,
    router,
    results,
    EXSTING,
    cost_tracker=None,
    stage=None,
):
    """
    Format prompt_text with text, call router, cache result in EXSTING.

    Appends {'index', 'prompt', 'resp'} to results.
    Thread-safe: EXSTING and results rely on CPython's GIL for dict/list ops.

    Args:
        index:        Position of this item in the dataset (for result ordering).
        text:         Dict of format-string arguments for prompt_text.
        prompt_text:  Prompt template string with {placeholders}.
        router:       LLMRouter instance.
        results:      Shared list to append result dicts to.
        EXSTING:      Shared cache dict {prompt_content -> result} to avoid duplicate calls.
        cost_tracker: Optional CostTracker instance.
        stage:        Stage name string for cost tracking (e.g. 'reflect_retrieval_K5').
    """
    content = prompt_text.format(**text)
    try:
        if content in EXSTING:
            result = deepcopy(EXSTING[content])
            result["index"] = index
        else:
            resp = router.call([{"role": "user", "content": content}])
            result = {"index": index, "prompt": content, "resp": resp}
            EXSTING[content] = result

            if cost_tracker is not None and stage is not None:
                usage = resp.get("usage", {})
                cost_tracker.record(
                    stage=stage,
                    model=router.model,
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                )

        results.append(result)

    except Exception as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        print(f"[get_response] Error at index {index}: {e}")
        time.sleep(2)
        results.append({"index": index, "prompt": content, "resp": "API Failed"})
