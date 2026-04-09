"""
Token estimation utilities for the CRAG pipeline.

Uses tiktoken for client-side token counting before executing LLM calls.
Falls back to character-based estimation when tiktoken is not installed.
"""
from __future__ import annotations

import re
import statistics
from typing import Optional

try:
    import tiktoken
    _HAS_TIKTOKEN = True
except ImportError:
    _HAS_TIKTOKEN = False

# Conservative fallback: ~4 characters per token (BPE average)
_CHARS_PER_TOKEN = 4

_ENCODER_CACHE: dict = {}


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def get_encoder(model: str = "gpt-4o"):
    """Return tiktoken encoder; falls back to cl100k_base for unknown models."""
    if not _HAS_TIKTOKEN:
        return None
    if model in _ENCODER_CACHE:
        return _ENCODER_CACHE[model]
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    _ENCODER_CACHE[model] = enc
    return enc


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count tokens in *text*.  Uses tiktoken when available, else char estimate."""
    if not text:
        return 0
    enc = get_encoder(model)
    if enc is not None:
        return len(enc.encode(text))
    return max(1, len(text) // _CHARS_PER_TOKEN)


def _build_context(item: dict) -> str:
    """Reconstruct the raw conversation string from an item dict."""
    return "\n".join([": ".join(rnd) for rnd in item["context_raw"]])


def _base_tokens(prompt_template: str, model: str) -> int:
    """Count tokens in a prompt template after stripping {placeholders}."""
    stripped = re.sub(r"\{[^}]+\}", "", prompt_template)
    return count_tokens(stripped, model)


# ---------------------------------------------------------------------------
# Pipeline-level estimation
# ---------------------------------------------------------------------------

def estimate_pipeline_tokens(
    test_data: list,
    active_prompts: dict,
    K_list: list,
    model: str = "gpt-4o",
    n_recs: int = 20,
    avg_title_tokens: int = 5,
    avg_rec_tokens: int = 6,
) -> tuple[dict, list]:
    """
    Estimate LLM input and output token counts for every pipeline stage.

    Args:
        test_data:        Preprocessed list of test items.
        active_prompts:   {slot: prompt_text} for each stage slot:
                            reflect_retrieval, recommend_zero_shot,
                            recommend_with_retrieval, reflect_rerank.
        K_list:           Retrieval candidate counts to evaluate.
        model:            Model name used for tiktoken encoding selection.
        n_recs:           Number of recommendations per LLM call.
        avg_title_tokens: Estimated tokens per movie title (retrieved candidates).
        avg_rec_tokens:   Estimated tokens per recommended movie title.

    Returns:
        estimates:                 {stage → {n_calls, input_tokens,
                                             output_tokens_est, total_tokens_est}}
        context_tokens_per_item:   List of context token counts (one per item).
    """
    context_tokens_per_item = [
        count_tokens(_build_context(item), model) for item in test_data
    ]
    N = len(test_data)
    estimates: dict = {}

    # ── Stage 1: reflect_retrieval (one call-set per K) ──────────────────────
    rt_prompt = active_prompts.get("reflect_retrieval", "")
    rt_base = _base_tokens(rt_prompt, model)
    for K in K_list:
        stage = f"reflect_retrieval_K{K}"
        retrieved_tok = K * avg_title_tokens
        total_in  = sum(rt_base + ctx + retrieved_tok for ctx in context_tokens_per_item)
        # Output: K lines of "title####score\n"
        total_out = N * K * (avg_title_tokens + 4)
        estimates[stage] = {
            "n_calls":           N,
            "input_tokens":      int(total_in),
            "output_tokens_est": int(total_out),
            "total_tokens_est":  int(total_in + total_out),
        }

    # ── Stage 2: recommend_zero_shot ─────────────────────────────────────────
    zs_prompt = active_prompts.get("recommend_zero_shot", "")
    zs_base   = _base_tokens(zs_prompt, model)
    zs_in     = sum(zs_base + ctx for ctx in context_tokens_per_item)
    zs_out    = N * n_recs * avg_rec_tokens
    estimates["recommend_zero_shot"] = {
        "n_calls":           N,
        "input_tokens":      int(zs_in),
        "output_tokens_est": int(zs_out),
        "total_tokens_est":  int(zs_in + zs_out),
    }

    # ── Stage 3: recommend_with_retrieval (one call-set per K) ───────────────
    rr_prompt = active_prompts.get("recommend_with_retrieval", "")
    rr_base   = _base_tokens(rr_prompt, model)
    for K in K_list:
        stage        = f"recommend_K{K}"
        retrieved_tok = K * avg_title_tokens
        total_in     = sum(rr_base + ctx + retrieved_tok for ctx in context_tokens_per_item)
        total_out    = N * n_recs * avg_rec_tokens
        estimates[stage] = {
            "n_calls":           N,
            "input_tokens":      int(total_in),
            "output_tokens_est": int(total_out),
            "total_tokens_est":  int(total_in + total_out),
        }

    # ── Stage 4: reflect_rerank (K=0 + every K in K_list) ────────────────────
    rrk_prompt = active_prompts.get("reflect_rerank", "")
    rrk_base   = _base_tokens(rrk_prompt, model)
    rec_tok    = n_recs * avg_rec_tokens
    for K in [0] + list(K_list):
        stage     = f"reflect_rerank_K{K}"
        total_in  = sum(rrk_base + ctx + rec_tok for ctx in context_tokens_per_item)
        # Output: n_recs lines of "title####rating\n"
        total_out = N * n_recs * (avg_rec_tokens + 4)
        estimates[stage] = {
            "n_calls":           N,
            "input_tokens":      int(total_in),
            "output_tokens_est": int(total_out),
            "total_tokens_est":  int(total_in + total_out),
        }

    return estimates, context_tokens_per_item


# ---------------------------------------------------------------------------
# Sorting helpers
# ---------------------------------------------------------------------------

def sort_items_by_tokens(
    test_data: list,
    context_tokens_per_item: list,
    descending: bool = True,
) -> tuple[list, list]:
    """
    Reorder *test_data* by context token count (largest-first by default).

    Returns:
        sorted_data:       Reordered list of items.
        original_indices:  Mapping sorted_pos → original_pos (for result alignment).
    """
    paired = sorted(
        enumerate(context_tokens_per_item),
        key=lambda x: x[1],
        reverse=descending,
    )
    original_indices = [i for i, _ in paired]
    sorted_data      = [test_data[i] for i in original_indices]
    return sorted_data, original_indices


# ---------------------------------------------------------------------------
# Summary / display helpers
# ---------------------------------------------------------------------------

def summarise_token_estimates(estimates: dict) -> dict:
    """
    Aggregate per-stage estimates into four pipeline-stage groups.

    Returns:
        {group_name → {n_calls, input_tokens, output_tokens_est, total_tokens_est}}
    """
    groups: dict[str, list] = {
        "1. Retrieval Reflection": [],
        "2. Zero-Shot Rec":        [],
        "3. CF-Augmented Rec":     [],
        "4. Reflect & Rerank":     [],
    }
    for stage, vals in estimates.items():
        if stage.startswith("reflect_retrieval"):
            groups["1. Retrieval Reflection"].append(vals)
        elif stage == "recommend_zero_shot":
            groups["2. Zero-Shot Rec"].append(vals)
        elif stage.startswith("recommend_K"):
            groups["3. CF-Augmented Rec"].append(vals)
        elif stage.startswith("reflect_rerank"):
            groups["4. Reflect & Rerank"].append(vals)

    summary: dict = {}
    for grp, rows in groups.items():
        if not rows:
            continue
        summary[grp] = {
            "n_calls":           sum(r["n_calls"]           for r in rows),
            "input_tokens":      sum(r["input_tokens"]      for r in rows),
            "output_tokens_est": sum(r["output_tokens_est"] for r in rows),
            "total_tokens_est":  sum(r["total_tokens_est"]  for r in rows),
        }
    return summary


def compute_cost_estimate(
    estimates: dict,
    pricing: dict,
    model: str,
) -> dict:
    """
    Compute estimated dollar cost for each stage group.

    Args:
        estimates: Output of summarise_token_estimates().
        pricing:   {model: {"input": $/1K, "output": $/1K}}
        model:     Model name to look up in *pricing*.

    Returns:
        {group → {"input_cost": float, "output_cost": float, "total_cost": float}}
    """
    from libs.model import COST_PER_1K_TOKENS
    rates = (
        pricing.get(model)
        or COST_PER_1K_TOKENS.get(model)
        or {"input": 0.0, "output": 0.0}
    )
    cost_breakdown: dict = {}
    for grp, vals in estimates.items():
        in_cost  = vals["input_tokens"]      * rates["input"]  / 1000.0
        out_cost = vals["output_tokens_est"] * rates["output"] / 1000.0
        cost_breakdown[grp] = {
            "input_cost":  round(in_cost,  4),
            "output_cost": round(out_cost, 4),
            "total_cost":  round(in_cost + out_cost, 4),
        }
    return cost_breakdown


def context_token_stats(context_tokens_per_item: list) -> dict:
    """Return descriptive statistics for per-item context token counts."""
    if not context_tokens_per_item:
        return {}
    return {
        "count":  len(context_tokens_per_item),
        "mean":   round(statistics.mean(context_tokens_per_item), 1),
        "median": statistics.median(context_tokens_per_item),
        "min":    min(context_tokens_per_item),
        "max":    max(context_tokens_per_item),
        "p90":    sorted(context_tokens_per_item)[int(0.9 * len(context_tokens_per_item))],
        "p99":    sorted(context_tokens_per_item)[int(0.99 * len(context_tokens_per_item))],
    }
