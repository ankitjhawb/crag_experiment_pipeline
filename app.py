"""
CRAG Pipeline — Streamlit UI

Features:
  • OpenRouter (50+ models), Fireworks AI (100+ open-source models),
    OpenAI, Ollama, vLLM (AWS-hosted), Bedrock, Local
  • Token estimation runs automatically on first page load (cached — tokens
    are constant for a fixed dataset, only cost changes per model)
  • Instant cost recalculation — change models → cost updates with no re-scan
  • Stage-by-stage live progress tracking with timing and item counts
  • Per-stage cost breakdown and downloadable results
  • Outputs in CRAG paper format: movie_name####score (#### separator)

Launch:
    streamlit run app.py
"""
from __future__ import annotations

import os
import re
import sys
import json
import queue
import time
import pickle
import threading
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
import yaml

# ── project root on path ──────────────────────────────────────────────────────
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline_runner import CRAGPipelineRunner, _get_prompt, _load_yaml
from libs.model import COST_PER_1K_TOKENS
from libs.token_counter import summarise_token_estimates, compute_cost_estimate
from libs.openrouter_models import (
    MODELS as OR_MODELS,
    PROVIDERS as OR_PROVIDERS,
    FREE_MODELS as OR_FREE,
    DEFAULT_MODEL as OR_DEFAULT,
    cost_for_tokens,
    pricing_per_1k,
    price_tag,
    label as or_label,
    context_window as or_ctx,
)
from libs.fireworks_models import (
    MODELS as FW_MODELS,
    DEFAULT_MODEL as FW_DEFAULT,
    HARDCODED_API_KEY as FW_API_KEY,
    cost_for_tokens as fw_cost_for_tokens,
    pricing_per_1k as fw_pricing_per_1k,
    label as fw_label,
    context_window as fw_ctx,
    models_by_provider as fw_models_by_provider,
)

try:
    from libs.ollama_client import (
        is_ollama_running, list_models as ollama_list_models,
        get_context_window, POPULAR_MODELS, OLLAMA_DEFAULT_HOST,
    )
    _HAS_OLLAMA = True
except ImportError:
    _HAS_OLLAMA = False
    OLLAMA_DEFAULT_HOST = "http://localhost:11434"
    POPULAR_MODELS = []

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="CRAG Pipeline",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Minimal CSS for progress stages ──────────────────────────────────────────
st.markdown("""
<style>
.stage-row { display:flex; align-items:center; gap:8px; margin:4px 0; font-size:0.9rem; }
.stage-icon { width:20px; text-align:center; }
.stage-done  { color:#28a745; }
.stage-run   { color:#fd7e14; }
.stage-wait  { color:#6c757d; }
.cost-badge  { background:#1a1a2e; color:#e94560; padding:2px 8px;
               border-radius:10px; font-size:0.75rem; font-weight:600; }
.free-badge  { background:#155724; color:#d4edda; padding:2px 8px;
               border-radius:10px; font-size:0.75rem; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session-state defaults
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULTS: dict = {
    "token_info":         None,   # {n_items, per_stage, summary, cost_est, ctx_stats}
    "token_cache_key":    None,   # (dataset, version) that produced token_info
    "eval_results":       None,
    "cost_summary":       None,
    "total_cost":         0.0,
    "log_lines":          [],
    "stage_states":       {},     # {stage_name: "done"|"running"|"pending"}
    "stage_times":        {},     # {stage_name: elapsed_seconds}
    "progress_pct":       0.0,
    "progress_msg":       "",
    "running":            False,
    "error":              None,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def resolve_prompts(cfg: dict) -> dict:
    raw = _load_yaml("configs/prompts.yaml")
    return {
        "reflect_retrieval":        _get_prompt(raw, cfg["prompts"]["reflect_retrieval"]),
        "recommend_with_retrieval": _get_prompt(raw, cfg["prompts"]["recommend_with_retrieval"]),
        "recommend_zero_shot":      _get_prompt(raw, cfg["prompts"]["recommend_zero_shot"]),
        "reflect_rerank":           _get_prompt(raw, cfg["prompts"]["reflect_rerank"]),
    }


def _parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip().lstrip("-").isdigit()]


def _fmt_millions(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f} M"
    if n >= 1_000:
        return f"{n / 1_000:.1f} K"
    return str(n)


def _instant_cost(cfg: dict, token_info: dict) -> float:
    """Re-compute cost estimate for the current model using cached token counts."""
    if not token_info:
        return 0.0
    backend    = cfg["model"]["backend"]
    model_name = cfg["model"]["llm"]
    summary    = token_info["summary"]
    in_tok  = sum(v["input_tokens"]      for v in summary.values())
    out_tok = sum(v["output_tokens_est"] for v in summary.values())

    if backend == "openrouter":
        return cost_for_tokens(model_name, in_tok, out_tok)
    if backend == "fireworks":
        return fw_cost_for_tokens(model_name, in_tok, out_tok)

    # For other backends, use custom_pricing or built-in table
    pricing = cfg.get("custom_pricing", {}).get(model_name) or COST_PER_1K_TOKENS.get(model_name)
    if not pricing:
        return 0.0
    return (in_tok * pricing["input"] + out_tok * pricing["output"]) / 1000.0


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — configuration
# ─────────────────────────────────────────────────────────────────────────────

def sidebar() -> dict:
    st.sidebar.title("⚙️ Configuration")

    # ── Backend ───────────────────────────────────────────────────────────────
    st.sidebar.header("LLM Provider")
    backend = st.sidebar.selectbox(
        "Backend",
        ["fireworks", "openrouter", "ollama", "openai", "vllm", "bedrock", "local"],
        help=(
            "fireworks  → 100+ open-source models (Llama, DeepSeek, Qwen…)\n"
            "openrouter → 50+ models via a single API key\n"
            "ollama     → local Ollama server\n"
            "openai     → OpenAI API\n"
            "vllm       → self-hosted vLLM (e.g. AWS EC2)\n"
            "bedrock    → AWS Bedrock\n"
            "local      → any OpenAI-compatible server"
        ),
    )

    # ── Model + credentials per backend ──────────────────────────────────────
    model_name         = FW_DEFAULT
    openrouter_api_key = ""
    fireworks_api_key  = FW_API_KEY
    bedrock_region     = "us-east-1"
    local_base_url     = "http://localhost:11434/v1"
    local_api_key_val  = "ollama"
    ollama_host        = OLLAMA_DEFAULT_HOST
    vllm_base_url      = "http://localhost:8000/v1"
    vllm_api_key_val   = "EMPTY"

    if backend == "fireworks":
        _render_fireworks_picker()
        model_name = st.session_state.get("fw_model", FW_DEFAULT)
        fireworks_api_key = st.sidebar.text_input(
            "FIREWORKS_API_KEY",
            type="password",
            value=os.environ.get("FIREWORKS_API_KEY", FW_API_KEY),
            help="Get your key at fireworks.ai — default is pre-filled",
        )
        if fireworks_api_key:
            os.environ["FIREWORKS_API_KEY"] = fireworks_api_key
        # Show selected model info
        fw_info = FW_MODELS.get(model_name, {})
        if fw_info:
            st.sidebar.caption(
                f"Context: **{fw_info.get('context_window', '?'):,}** tokens  |  "
                f"In: **${fw_info.get('input_per_1m', 0):.2f}**/1M  "
                f"Out: **${fw_info.get('output_per_1m', 0):.2f}**/1M"
            )

    elif backend == "openrouter":
        _render_openrouter_picker()
        model_name = st.session_state.get("or_model", OR_DEFAULT)
        openrouter_api_key = st.sidebar.text_input(
            "OPENROUTER_API_KEY",
            type="password",
            value=os.environ.get("OPENROUTER_API_KEY", ""),
        )
        if openrouter_api_key:
            os.environ["OPENROUTER_API_KEY"] = openrouter_api_key

    elif backend == "ollama":
        ollama_host = st.sidebar.text_input("Ollama host", value=OLLAMA_DEFAULT_HOST)
        if _HAS_OLLAMA:
            ok = is_ollama_running(ollama_host)
            st.sidebar.success("Ollama running ✓") if ok else st.sidebar.warning("Ollama not reachable")
            installed = ollama_list_models(ollama_host) if ok else []
        else:
            installed = []
        all_m = installed + [m for m in POPULAR_MODELS if m not in installed]
        model_name = (
            st.sidebar.selectbox("Model", all_m) if all_m
            else st.sidebar.text_input("Model name", value="llama3.2")
        )
        if _HAS_OLLAMA:
            cw = get_context_window(model_name, ollama_host)
            st.sidebar.caption(f"Context window: {cw:,} tokens")

    elif backend == "openai":
        openai_models = ["gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano",
                         "gpt-4-turbo", "gpt-3.5-turbo", "o3", "o4-mini", "o3-mini"]
        model_name = st.sidebar.selectbox("Model", openai_models)
        api_key = st.sidebar.text_input(
            "OPENAI_API_KEY", type="password",
            value=os.environ.get("OPENAI_API_KEY", ""),
        )
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key

    elif backend == "vllm":
        st.sidebar.markdown("**vLLM — AWS / self-hosted**")
        vllm_base_url = st.sidebar.text_input(
            "vLLM endpoint URL",
            value="http://localhost:8000/v1",
            help="e.g. http://ec2-1-2-3-4.compute-1.amazonaws.com:8000/v1",
        )
        vllm_api_key_val = st.sidebar.text_input(
            "API key (default EMPTY)", value="EMPTY",
            help="vLLM doesn't require auth by default; set if you added --api-key",
        )
        model_name = st.sidebar.text_input(
            "Model name",
            value="meta-llama/Llama-3.1-8B-Instruct",
            help="HuggingFace model ID as passed to vllm serve",
        )
        # Show available models from vLLM endpoint
        if st.sidebar.button("List models on server"):
            try:
                import requests
                r = requests.get(f"{vllm_base_url.rstrip('/v1').rstrip('/')}/v1/models",
                                  headers={"Authorization": f"Bearer {vllm_api_key_val}"},
                                  timeout=5)
                if r.ok:
                    ids = [m["id"] for m in r.json().get("data", [])]
                    st.sidebar.json(ids)
                else:
                    st.sidebar.error(f"HTTP {r.status_code}")
            except Exception as e:
                st.sidebar.error(str(e))

    elif backend == "bedrock":
        bedrock_models = [
            "anthropic.claude-3-5-sonnet-20241022-v2:0",
            "anthropic.claude-3-haiku-20240307-v1:0",
            "anthropic.claude-3-opus-20240229-v1:0",
            "meta.llama3-70b-instruct-v1:0",
            "meta.llama3-8b-instruct-v1:0",
            "mistral.mistral-large-2402-v1:0",
        ]
        model_name    = st.sidebar.selectbox("Model", bedrock_models)
        bedrock_region = st.sidebar.text_input("AWS Region", value="us-east-1")

    else:  # local
        local_base_url   = st.sidebar.text_input("Base URL", value="http://localhost:11434/v1")
        local_api_key_val = st.sidebar.text_input("API key", value="ollama")
        model_name        = st.sidebar.text_input("Model name", value="llama3.2")

    temperature = st.sidebar.slider("Temperature", 0.0, 1.5, 0.0, 0.05)
    max_tokens  = st.sidebar.number_input("Max output tokens", 64, 4096, 512, 64)

    # ── Dataset ───────────────────────────────────────────────────────────────
    st.sidebar.header("Dataset")
    dataset = st.sidebar.selectbox("Dataset", ["reddit", "reddit_v2"])
    version = st.sidebar.text_input("Version suffix", value="_with_titles")
    cf_model_dir = st.sidebar.text_input("CF model dir", value="large_pop_adj_07sym")

    # ── Pipeline ──────────────────────────────────────────────────────────────
    st.sidebar.header("Pipeline")
    k_list_str  = st.sidebar.text_input("K list (retrieval)", value="5, 10, 15, 20, 25, 30, 35")
    eval_k_str  = st.sidebar.text_input("Eval k list",        value="5, 10, 15, 20")
    n_threads   = st.sidebar.number_input("Threads", 1, 1000, 50, 10)
    imp_tier    = st.sidebar.number_input("IMDB importance tier cap", 1, 100, 30)
    rec_weight  = st.sidebar.slider("Recency decay", 0.0, 0.5, 0.0, 0.01)
    refl_thresh = st.sidebar.number_input("Reflection threshold", 0, 2, 1)

    # ── Execution mode ────────────────────────────────────────────────────────
    st.sidebar.header("Execution Mode")
    use_batch   = False
    sort_by_tok = True
    if backend in ("openai", "openrouter", "fireworks"):
        use_batch = st.sidebar.checkbox("Use Batch API (async, 50% off)", value=False)
    if backend in ("ollama", "vllm", "local", "bedrock"):
        sort_by_tok = st.sidebar.checkbox("Process largest prompts first", value=True)

    # ── Custom pricing (not needed for openrouter/fireworks — pricing is known) ─
    custom_pricing_dict: dict = {}
    if backend not in ("openrouter", "fireworks"):
        st.sidebar.header("Custom Pricing ($/1K tokens)")
        known = COST_PER_1K_TOKENS.get(model_name, {"input": 0.0, "output": 0.0})
        c1, c2 = st.sidebar.columns(2)
        in_p  = c1.number_input("Input",  0.0, 100.0, float(known["input"]),  0.0001, format="%.4f")
        out_p = c2.number_input("Output", 0.0, 100.0, float(known["output"]), 0.0001, format="%.4f")
        custom_pricing_dict = {model_name: {"input": in_p, "output": out_p}}
        if backend in ("ollama", "vllm", "local"):
            st.sidebar.caption("Set your compute/electricity cost per 1K tokens if desired.")

    # ── Prompt versions ───────────────────────────────────────────────────────
    st.sidebar.header("Prompt Versions")
    try:
        raw_p = _load_yaml("configs/prompts.yaml")
        def _vopts(slot):
            return list(raw_p.get(slot, {}).keys())
        rv  = st.sidebar.selectbox("reflect_retrieval",        _vopts("reflect_retrieval"),       index=0)
        rrv = st.sidebar.selectbox("recommend_with_retrieval", _vopts("recommend_with_retrieval"), index=0)
        rzv = st.sidebar.selectbox("recommend_zero_shot",      _vopts("recommend_zero_shot"),      index=0)
        rkv = st.sidebar.selectbox("reflect_rerank",           _vopts("reflect_rerank"),           index=0)
    except Exception:
        rv = rrv = rzv = rkv = "v1"

    # ── Build config dict ─────────────────────────────────────────────────────
    cfg: dict = {
        "experiment": {"method": "CRAG", "dataset": dataset, "version": version, "seed": 42},
        "model": {
            "llm": model_name, "backend": backend,
            "temperature": temperature, "max_tokens": int(max_tokens),
            "openrouter_api_key": openrouter_api_key,
            "fireworks_api_key":  fireworks_api_key,
            "http_referer": "https://github.com/crag-pipeline",
            "app_title":    "CRAG Pipeline",
            "bedrock_region": bedrock_region,
            "local_base_url": local_base_url, "local_api_key": local_api_key_val,
            "vllm_base_url":  vllm_base_url,  "vllm_api_key":  vllm_api_key_val,
            "ollama_host":    ollama_host,
        },
        "paths": {"cf_model": cf_model_dir},
        "retrieval": {
            "K_list": _parse_int_list(k_list_str),
            "reflection_mode": "binary",
            "reflection_threshold": int(refl_thresh),
            "recency_weight": rec_weight,
        },
        "evaluation": {"k_list": _parse_int_list(eval_k_str), "recency_cutoff_year": None},
        "pipeline":   {"n_threads": int(n_threads), "importance_tier": int(imp_tier)},
        "prompts": {
            "reflect_retrieval":        f"reflect_retrieval_{rv}",
            "recommend_with_retrieval": f"recommend_with_retrieval_{rrv}",
            "recommend_zero_shot":      f"recommend_zero_shot_{rzv}",
            "reflect_rerank":           f"reflect_rerank_{rkv}",
        },
        "batch_mode":     {"enabled": use_batch, "sort_by_tokens": sort_by_tok},
        "custom_pricing": custom_pricing_dict,
    }
    return cfg


def _render_fireworks_picker():
    """Render the Fireworks AI model picker grouped by provider with pricing badges."""
    st.sidebar.subheader("Fireworks AI Model")

    fw_by_provider = fw_models_by_provider()
    provider_list  = list(fw_by_provider.keys())

    # Default to Meta (Llama) group
    default_prov = "Meta" if "Meta" in provider_list else provider_list[0]
    provider = st.sidebar.selectbox(
        "Provider (Fireworks)",
        provider_list,
        index=provider_list.index(default_prov),
        key="fw_provider",
    )
    model_ids = fw_by_provider.get(provider, [])

    def _fw_display(mid: str) -> str:
        m = FW_MODELS.get(mid, {})
        inp  = m.get("input_per_1m",  0)
        out  = m.get("output_per_1m", 0)
        ctx  = m.get("context_window", 0)
        return f"{fw_label(mid)}  [${inp:.2f}/${out:.2f} per 1M · {ctx//1024}K ctx]"

    # Pick default model per provider
    default_idx = 0
    if provider == "Meta":
        try:
            default_idx = model_ids.index("accounts/fireworks/models/llama-v3p3-70b-instruct")
        except ValueError:
            pass
    elif provider == "DeepSeek":
        try:
            default_idx = model_ids.index("accounts/fireworks/models/deepseek-v3p1")
        except ValueError:
            pass

    selected = st.sidebar.selectbox(
        "Model (Fireworks)",
        model_ids,
        format_func=_fw_display,
        index=default_idx,
        key="fw_model_select",
    )
    st.session_state["fw_model"] = selected


def _render_openrouter_picker():
    """Render the OpenRouter model picker with provider groups and pricing badges."""
    st.sidebar.subheader("OpenRouter Model")

    provider_list = [p for p, ids in OR_PROVIDERS.items() if ids]
    provider = st.sidebar.selectbox("Provider", provider_list, index=0)
    model_ids = OR_PROVIDERS.get(provider, [])

    def _display(mid: str) -> str:
        tag = price_tag(mid)
        return f"{or_label(mid)}  [{tag}]"

    default_idx = 0
    if provider == "Meta Llama":
        try:
            default_idx = model_ids.index("meta-llama/llama-3.3-70b-instruct")
        except ValueError:
            pass

    selected = st.sidebar.selectbox(
        "Model",
        model_ids,
        format_func=_display,
        index=default_idx,
    )
    st.session_state["or_model"] = selected

    m = OR_MODELS.get(selected, {})
    col1, col2 = st.sidebar.columns(2)
    col1.metric("Context window", f"{m.get('context', 0):,}")
    tag = price_tag(selected)
    if tag == "FREE":
        col2.markdown('<span class="free-badge">FREE</span>', unsafe_allow_html=True)
    else:
        col2.markdown(f'<span class="cost-badge">{tag}</span>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Auto token estimation (runs once when dataset is available)
# ─────────────────────────────────────────────────────────────────────────────

def _auto_estimate(cfg: dict):
    """
    Estimate tokens on first load (or when dataset/K-list changes).
    Results are cached in session_state — only cost is recalculated per model.
    """
    dataset    = cfg["experiment"]["dataset"]
    version    = cfg["experiment"]["version"]
    K_list     = cfg["retrieval"]["K_list"]
    cache_key  = (dataset, version, tuple(K_list))

    if st.session_state.token_cache_key == cache_key and st.session_state.token_info:
        return  # already computed for this dataset/K-list

    data_path = f"data/{dataset}/test_clean{version}.pkl"
    if not os.path.exists(data_path):
        return  # dataset not present yet

    with st.spinner(f"Computing token estimates for {dataset}{version} …"):
        try:
            prompts = resolve_prompts(cfg)
            runner  = CRAGPipelineRunner(cfg, prompts)
            info    = runner.estimate_tokens()
            st.session_state.token_info      = info
            st.session_state.token_cache_key = cache_key
        except Exception as exc:
            st.warning(f"Token estimation failed: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Header metrics bar
# ─────────────────────────────────────────────────────────────────────────────

def _render_header_metrics(cfg: dict):
    info = st.session_state.token_info
    if not info:
        return

    backend    = cfg["model"]["backend"]
    model_name = cfg["model"]["llm"]
    summary    = info["summary"]

    total_in  = sum(v["input_tokens"]      for v in summary.values())
    total_out = sum(v["output_tokens_est"] for v in summary.values())
    total_tok = total_in + total_out

    # Cost calculation
    if backend == "openrouter":
        total_cost = cost_for_tokens(model_name, total_in, total_out)
        rates      = pricing_per_1k(model_name)
        price_info = (
            f"${rates['input']*1000:.3g} / ${rates['output']*1000:.3g} per 1M"
            if (rates["input"] + rates["output"]) > 0 else "FREE"
        )
    elif backend == "fireworks":
        total_cost = fw_cost_for_tokens(model_name, total_in, total_out)
        rates      = fw_pricing_per_1k(model_name)
        price_info = f"${rates['input']*1000:.3g} / ${rates['output']*1000:.3g} per 1M (Fireworks)"
    else:
        total_cost = _instant_cost(cfg, info)
        pr = cfg.get("custom_pricing", {}).get(model_name, {"input": 0.0, "output": 0.0})
        price_info = f"${pr['input']:.4f} / ${pr['output']:.4f} per 1K"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Items",               f"{info['n_items']:,}")
    c2.metric("Input tokens",        _fmt_millions(total_in))
    c3.metric("Output (est.)",       _fmt_millions(total_out))
    c4.metric("Total tokens",        _fmt_millions(total_tok))
    c5.metric("Estimated cost",      f"${total_cost:.4f}")
    st.caption(f"Model: **{model_name}** · {price_info} · Cost updates instantly on model change")


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1 — Token Estimation
# ─────────────────────────────────────────────────────────────────────────────

def tab_token_estimation(cfg: dict):
    st.header("📊 Token Estimation")

    dataset   = cfg["experiment"]["dataset"]
    version   = cfg["experiment"]["version"]
    data_path = f"data/{dataset}/test_clean{version}.pkl"
    path_ok   = os.path.exists(data_path)

    col_p, col_b = st.columns([4, 1])
    with col_p:
        st.info(f"`{data_path}`  —  {'✅ found' if path_ok else '❌ not found'}")
    with col_b:
        if st.button("🔄 Re-estimate", disabled=not path_ok):
            st.session_state.token_cache_key = None
            st.session_state.token_info      = None
            st.rerun()

    info: dict = st.session_state.token_info
    if info is None:
        st.caption("Token estimation will run automatically once the dataset is found.")
        return

    # ── Context stats ─────────────────────────────────────────────────────────
    stats = info.get("ctx_stats", {})
    if stats:
        st.subheader("Context Token Distribution")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Items",   f"{stats['count']:,}")
        c2.metric("Mean",    f"{stats['mean']:,.0f}")
        c3.metric("Median",  f"{stats['median']:,.0f}")
        c4.metric("P90",     f"{stats['p90']:,}")
        c5.metric("P99",     f"{stats['p99']:,}")
        c6.metric("Max",     f"{stats['max']:,}")

    st.divider()

    # ── Per-group table ───────────────────────────────────────────────────────
    summary  = info["summary"]
    backend  = cfg["model"]["backend"]
    model_id = cfg["model"]["llm"]

    # Compute cost per group for current model
    if backend == "openrouter":
        rates = pricing_per_1k(model_id)
    elif backend == "fireworks":
        rates = fw_pricing_per_1k(model_id)
    else:
        pr = cfg.get("custom_pricing", {}).get(model_id) or COST_PER_1K_TOKENS.get(model_id) or {"input": 0.0, "output": 0.0}
        rates = {"input": pr["input"] / 1000.0, "output": pr["output"] / 1000.0}

    rows = []
    for grp, vals in summary.items():
        grp_cost = (
            vals["input_tokens"]      * rates["input"]
            + vals["output_tokens_est"] * rates["output"]
        )
        rows.append({
            "Stage Group":          grp,
            "API Calls":            f"{vals['n_calls']:,}",
            "Input Tokens":         f"{vals['input_tokens']:,}",
            "Output Tokens (est.)": f"{vals['output_tokens_est']:,}",
            "Total Tokens (est.)":  f"{vals['total_tokens_est']:,}",
            "Est. Cost (USD)":      f"${grp_cost:.4f}",
        })

    total_in  = sum(v["input_tokens"]      for v in summary.values())
    total_out = sum(v["output_tokens_est"] for v in summary.values())
    total_calls = sum(v["n_calls"]         for v in summary.values())
    total_cost  = _instant_cost(cfg, info)
    rows.append({
        "Stage Group":          "**TOTAL**",
        "API Calls":            f"**{total_calls:,}**",
        "Input Tokens":         f"**{total_in:,}**",
        "Output Tokens (est.)": f"**{total_out:,}**",
        "Total Tokens (est.)":  f"**{total_in + total_out:,}**",
        "Est. Cost (USD)":      f"**${total_cost:.4f}**",
    })

    st.subheader("Pipeline Stage Estimates")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── OpenRouter multi-model cost comparison ────────────────────────────────
    if backend == "openrouter":
        st.divider()
        st.subheader("💰 Cost Comparison — OpenRouter Models")
        compare_models = [
            "meta-llama/llama-3.3-70b-instruct",
            "meta-llama/llama-3.1-8b-instruct",
            "meta-llama/llama-4-scout",
            "google/gemini-2.5-flash",
            "google/gemini-2.0-flash",
            "anthropic/claude-3.5-haiku",
            "anthropic/claude-3.7-sonnet",
            "openai/gpt-4o-mini",
            "openai/gpt-4.1-mini",
            "mistralai/mistral-small-3.2-24b-instruct",
            "deepseek/deepseek-chat-v3-5",
            "qwen/qwen3-30b-a3b",
            "meta-llama/llama-3.1-8b-instruct:free",
            "mistralai/mistral-7b-instruct:free",
            "deepseek/deepseek-r1:free",
        ]
        comp_rows = []
        for mid in compare_models:
            if mid not in OR_MODELS:
                continue
            c = cost_for_tokens(mid, total_in, total_out)
            pt = price_tag(mid)
            comp_rows.append({
                "Model":            or_label(mid),
                "Model ID":         mid,
                "Pricing":          pt,
                "Context":          f"{or_ctx(mid):,}",
                "Est. Cost (USD)":  f"${c:.4f}",
                "vs current":       f"{c/max(total_cost,1e-9):.1f}×" if total_cost > 0 else "—",
            })
        comp_rows.sort(key=lambda r: float(r["Est. Cost (USD)"].lstrip("$")))
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
        st.caption(
            "💡 Token counts are constant for this dataset — only price/token differs. "
            "Switch the model in the sidebar to instantly see the updated cost."
        )

    # ── Fireworks multi-model cost comparison ────────────────────────────────
    if backend == "fireworks":
        st.divider()
        st.subheader("💰 Cost Comparison — Fireworks AI Models")
        fw_comp_rows = []
        for mid, meta in FW_MODELS.items():
            c = fw_cost_for_tokens(mid, total_in, total_out)
            fw_comp_rows.append({
                "Model":            fw_label(mid),
                "Provider":         meta.get("provider", ""),
                "Input $/1M":       f"${meta.get('input_per_1m', 0):.2f}",
                "Output $/1M":      f"${meta.get('output_per_1m', 0):.2f}",
                "Context":          f"{fw_ctx(mid):,}",
                "Est. Cost (USD)":  f"${c:.4f}",
                "vs current":       f"{c/max(total_cost,1e-9):.1f}×" if total_cost > 0 else "—",
            })
        fw_comp_rows.sort(key=lambda r: float(r["Est. Cost (USD)"].lstrip("$")))
        st.dataframe(pd.DataFrame(fw_comp_rows), use_container_width=True, hide_index=True)
        st.caption(
            "💡 Pricing from [fireworks.ai/pricing](https://fireworks.ai/pricing).  "
            "Token counts are fixed for this dataset — switch models to see cost change instantly."
        )

    # ── Execution strategy ────────────────────────────────────────────────────
    st.divider()
    st.subheader("Execution Strategy")
    bc = cfg.get("batch_mode", {})
    if bc.get("enabled") and backend in ("openai", "openrouter", "fireworks"):
        st.success("✅ **Batch API** enabled — async processing (≤24 h turnaround).")
    else:
        order = "largest first" if bc.get("sort_by_tokens", True) else "dataset order"
        st.info(
            f"ℹ️ Sequential execution · items processed **{order}**  "
            "— context-window failures appear early."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2 — Run Pipeline
# ─────────────────────────────────────────────────────────────────────────────

# Pipeline stage definitions for the progress tracker
_PIPELINE_STAGES = [
    ("stage0", "Load CF model"),
    ("stage1", "Preprocess data"),
    ("stage2", "CF retrieval + reflection"),
    ("stage3a","Zero-shot recommendation"),
    ("stage3b","CF-augmented recommendation"),
    ("stage4", "Reflect & rerank"),
    ("stage5", "Post-processing"),
    ("stage6", "Evaluation"),
]

# Keywords in log lines that signal stage transitions
_STAGE_TRIGGERS = {
    "Stage 0":  "stage0",
    "Stage 1":  "stage1",
    "Stage 2":  "stage2",
    "Stage 3a": "stage3a",
    "Stage 3b": "stage3b",
    "Stage 4":  "stage4",
    "Stage 5":  "stage5",
    "Stage 6":  "stage6",
}


def _render_stage_tracker():
    """Render the live stage-status panel."""
    states = st.session_state.stage_states
    times  = st.session_state.stage_times
    html_parts = []
    for key, label in _PIPELINE_STAGES:
        state = states.get(key, "pending")
        if state == "done":
            icon  = "✅"
            cls   = "stage-done"
            t_str = f"  <small>({times.get(key, 0):.1f}s)</small>" if key in times else ""
        elif state == "running":
            icon  = "🔄"
            cls   = "stage-run"
            t_str = ""
        else:
            icon  = "⏳"
            cls   = "stage-wait"
            t_str = ""
        html_parts.append(
            f'<div class="stage-row {cls}">'
            f'<span class="stage-icon">{icon}</span>{label}{t_str}</div>'
        )
    st.markdown("\n".join(html_parts), unsafe_allow_html=True)


def _pipeline_worker(cfg: dict, prompts: dict, log_q: queue.Queue, prog_q: queue.Queue):
    """Background thread: runs the pipeline and streams logs + progress."""
    stage_start: dict = {}

    def log_cb(msg: str):
        # Detect stage transitions from log messages
        for trigger, stage_key in _STAGE_TRIGGERS.items():
            if trigger in msg:
                prog_q.put(("stage_start", stage_key, time.time()))
                break
        log_q.put(msg)

    def prog_cb(pct: float, label: str):
        prog_q.put(("progress", pct, label))

    try:
        runner = CRAGPipelineRunner(cfg, prompts, prog_cb, log_cb)
        result = runner.run()
        prog_q.put(("done", result, runner.get_cost_summary(), runner.total_cost_usd()))
    except Exception:
        prog_q.put(("error", traceback.format_exc()))


def tab_run_pipeline(cfg: dict):
    st.header("🚀 Run Pipeline")

    # ── Pre-flight checks ─────────────────────────────────────────────────────
    st.subheader("Pre-flight Checks")
    dataset   = cfg["experiment"]["dataset"]
    version   = cfg["experiment"]["version"]
    data_path = f"data/{dataset}/test_clean{version}.pkl"
    cf_path   = f"models/cf/{cfg['paths']['cf_model']}/BBsim.pickle"
    backend   = cfg["model"]["backend"]

    checks = {
        f"Dataset: `{data_path}`":          os.path.exists(data_path),
        f"CF model: `{cf_path}`":           os.path.exists(cf_path),
        "IMDB title CSV":                   os.path.exists("data/imdb_data/imdb_titlenames_new.csv"),
        "IMDB importance CSV":              os.path.exists("data/imdb_data/imdb_title_importance.csv"),
        "IMDB release year CSV":            os.path.exists("data/imdb_data/imdb_releaseyear.csv"),
    }
    if backend == "openai":
        checks["OPENAI_API_KEY set"] = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    if backend == "openrouter":
        checks["OPENROUTER_API_KEY set"] = bool(
            cfg["model"].get("openrouter_api_key") or os.environ.get("OPENROUTER_API_KEY", "")
        )
    if backend == "fireworks":
        checks["FIREWORKS_API_KEY set"] = bool(
            cfg["model"].get("fireworks_api_key") or os.environ.get("FIREWORKS_API_KEY", "")
        )
    if backend == "ollama" and _HAS_OLLAMA:
        host = cfg["model"].get("ollama_host", OLLAMA_DEFAULT_HOST)
        checks[f"Ollama reachable ({host})"] = is_ollama_running(host)
    if backend == "vllm":
        vurl = cfg["model"].get("vllm_base_url", "")
        checks[f"vLLM endpoint reachable ({vurl})"] = _check_vllm(vurl, cfg["model"].get("vllm_api_key","EMPTY"))

    all_ok = True
    for label, ok in checks.items():
        st.write(f"{'✅' if ok else '❌'}  {label}")
        if not ok:
            all_ok = False

    if not all_ok:
        st.error("Resolve the issues above before running the pipeline.")

    st.divider()

    # ── Cost preview ──────────────────────────────────────────────────────────
    info = st.session_state.token_info
    if info:
        total_cost = _instant_cost(cfg, info)
        total_in   = sum(v["input_tokens"] for v in info["summary"].values())
        c1, c2, c3 = st.columns(3)
        c1.metric("Total input tokens",   _fmt_millions(total_in))
        c2.metric("Estimated cost",       f"${total_cost:.4f}")
        c3.metric("Model",                cfg["model"]["llm"])
    else:
        st.info("Token estimates not yet computed — see **Token Estimation** tab.")

    # ── Run controls ──────────────────────────────────────────────────────────
    run_col, stop_col, _ = st.columns([1, 1, 4])
    run_btn  = run_col.button("▶ Start", disabled=not all_ok or st.session_state.running,
                              type="primary")
    stop_btn = stop_col.button("⏹ Stop",  disabled=not st.session_state.running)

    # ── Progress panel ────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Progress")

    prog_bar     = st.progress(int(st.session_state.progress_pct))
    prog_label   = st.empty()
    prog_label.markdown(f"**{st.session_state.progress_pct:.0f}%** — {st.session_state.progress_msg}")

    stage_panel  = st.empty()
    with stage_panel.container():
        _render_stage_tracker()

    log_area = st.empty()
    if st.session_state.log_lines:
        log_area.code("\n".join(st.session_state.log_lines[-40:]), language="")

    # ── Run ───────────────────────────────────────────────────────────────────
    if run_btn and not st.session_state.running:
        st.session_state.running      = True
        st.session_state.log_lines    = []
        st.session_state.eval_results = None
        st.session_state.cost_summary = None
        st.session_state.error        = None
        st.session_state.stage_states = {k: "pending" for k, _ in _PIPELINE_STAGES}
        st.session_state.stage_times  = {}
        st.session_state.progress_pct = 0.0
        st.session_state.progress_msg = "Starting …"

        prompts  = resolve_prompts(cfg)
        log_q    = queue.Queue()
        prog_q   = queue.Queue()
        _worker_thread = threading.Thread(
            target=_pipeline_worker, args=(cfg, prompts, log_q, prog_q), daemon=True
        )
        _worker_thread.start()

        stage_timers: dict = {}

        while _worker_thread.is_alive() or not prog_q.empty() or not log_q.empty():
            # Drain log queue
            while not log_q.empty():
                st.session_state.log_lines.append(log_q.get_nowait())

            # Drain progress queue
            while not prog_q.empty():
                msg = prog_q.get_nowait()
                kind = msg[0]

                if kind == "done":
                    _, result, cost_sum, tot_cost = msg
                    st.session_state.eval_results = result
                    st.session_state.cost_summary = cost_sum
                    st.session_state.total_cost   = tot_cost
                    st.session_state.running      = False
                    st.session_state.progress_pct = 100.0
                    st.session_state.progress_msg = "Pipeline complete! 🎉"
                    # Mark all stages done
                    for k, _ in _PIPELINE_STAGES:
                        if st.session_state.stage_states.get(k) != "done":
                            st.session_state.stage_states[k] = "done"

                elif kind == "error":
                    st.session_state.error   = msg[1]
                    st.session_state.running = False
                    st.session_state.progress_msg = "Pipeline failed ❌"

                elif kind == "stage_start":
                    _, stage_key, t = msg
                    # Mark previous running stage as done
                    for k, _ in _PIPELINE_STAGES:
                        if st.session_state.stage_states.get(k) == "running":
                            elapsed = t - stage_timers.get(k, t)
                            st.session_state.stage_states[k] = "done"
                            st.session_state.stage_times[k]  = round(elapsed, 1)
                    st.session_state.stage_states[stage_key] = "running"
                    stage_timers[stage_key] = t

                elif kind == "progress":
                    _, pct, lbl = msg
                    st.session_state.progress_pct = float(pct)
                    st.session_state.progress_msg = lbl

            # Update UI
            prog_bar.progress(min(int(st.session_state.progress_pct), 100))
            prog_label.markdown(
                f"**{st.session_state.progress_pct:.0f}%** — {st.session_state.progress_msg}"
            )
            with stage_panel.container():
                _render_stage_tracker()
            log_area.code("\n".join(st.session_state.log_lines[-40:]), language="")

            if stop_btn or not st.session_state.running:
                break
            time.sleep(0.4)

        # Final render
        prog_bar.progress(100)
        prog_label.markdown(f"**{st.session_state.progress_pct:.0f}%** — {st.session_state.progress_msg}")
        with stage_panel.container():
            _render_stage_tracker()
        log_area.code("\n".join(st.session_state.log_lines), language="")

        if st.session_state.error:
            st.error("Pipeline failed!")
            st.code(st.session_state.error)
        elif st.session_state.eval_results:
            st.success(
                f"Done!  Total cost: **${st.session_state.total_cost:.4f}**  "
                "→ see **Results** tab."
            )


def _check_vllm(base_url: str, api_key: str) -> bool:
    try:
        import requests
        url = base_url.rstrip("/").rstrip("/v1") + "/health"
        r = requests.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=4)
        return r.status_code in (200, 404)  # 404 = endpoint exists but path wrong, server is up
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3 — Results
# ─────────────────────────────────────────────────────────────────────────────

def tab_results(cfg: dict):
    st.header("📈 Results")

    results      = st.session_state.eval_results
    cost_summary = st.session_state.cost_summary

    if results is None:
        st.caption("No results yet. Run the pipeline first.")
        return

    k_list = cfg["evaluation"]["k_list"]

    sub1, sub2 = st.tabs(["No Rerank", "With Rerank"])

    def _render_variant(variant: str, tab):
        with tab:
            data = results.get(variant, {})
            if not data:
                st.caption("No data.")
                return

            # Recall table
            st.subheader("Recall@k")
            recall_rows = []
            for K, vals in sorted(data.items()):
                row = {"K": K}
                row.update({f"@{k}": f"{vals['recall'][k]:.4f}" for k in k_list})
                recall_rows.append(row)
            st.dataframe(pd.DataFrame(recall_rows), use_container_width=True, hide_index=True)

            # NDCG table
            st.subheader("NDCG@k")
            ndcg_rows = []
            for K, vals in sorted(data.items()):
                row = {"K": K}
                row.update({f"@{k}": f"{vals['ndcg'][k]:.4f}" for k in k_list})
                ndcg_rows.append(row)
            st.dataframe(pd.DataFrame(ndcg_rows), use_container_width=True, hide_index=True)

            # Charts
            fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor="none")
            x      = np.arange(len(k_list))
            width  = 0.8 / max(len(data), 1)
            off    = np.linspace(-0.4 + width/2, 0.4 - width/2, len(data))

            for ax, mk, ylabel in [(axes[0], "recall", "Recall"), (axes[1], "ndcg", "NDCG")]:
                for idx, (K, vals) in enumerate(sorted(data.items())):
                    ax.bar(x + off[idx], [vals[mk][k] for k in k_list], width, label=f"K={K}")
                ax.set_xlabel("k")
                ax.set_ylabel(ylabel)
                ax.set_title(f"{ylabel}@k — {variant}")
                ax.set_xticks(x)
                ax.set_xticklabels(k_list)

            fig.legend(*axes[0].get_legend_handles_labels(),
                       loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.15))
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    _render_variant("no_rerank",   sub1)
    _render_variant("with_rerank", sub2)

    # ── Cost summary ──────────────────────────────────────────────────────────
    if cost_summary:
        st.divider()
        st.subheader("💰 Cost Summary")
        cost_rows = []
        for stage, vals in cost_summary.items():
            cost_rows.append({
                "Stage":             stage,
                "API Calls":         f"{vals['calls']:,}",
                "Prompt Tokens":     f"{vals['prompt_tokens']:,}",
                "Completion Tokens": f"{vals['completion_tokens']:,}",
                "Cost (USD)":        f"${vals['cost_usd']:.6f}",
            })
        total_cost = st.session_state.total_cost
        cost_rows.append({
            "Stage": "**TOTAL**", "API Calls": "", "Prompt Tokens": "",
            "Completion Tokens": "", "Cost (USD)": f"**${total_cost:.6f}**",
        })
        st.dataframe(pd.DataFrame(cost_rows), use_container_width=True, hide_index=True)

        if os.path.exists("results/cost_log.jsonl"):
            with open("results/cost_log.jsonl") as f:
                st.download_button("⬇ cost_log.jsonl", f.read(),
                                   file_name="cost_log.jsonl", mime="application/jsonlines")

    # ── Downloads ─────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("⬇ Download Results")
    c1, c2 = st.columns(2)
    for col, fname in [(c1, "test_with_retrieval.pkl"),
                       (c2, "test_with_reflect_and_rerank.pkl")]:
        p = os.path.join("results", fname)
        if os.path.exists(p):
            with open(p, "rb") as f:
                col.download_button(f"⬇ {fname}", f.read(),
                                    file_name=fname, mime="application/octet-stream")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def tab_prompts(cfg: dict):
    """Full prompt visibility and live editing — all 4 pipeline stages."""
    st.header("📝 Prompts")
    st.markdown(
        "All prompts are sourced from `configs/prompts.yaml` and match the "
        "[CRAG paper (arXiv 2502.14137)](https://arxiv.org/abs/2502.14137) Appendix D.  "
        "Edit below to experiment; changes apply to the **current session only** "
        "unless you press **Save to YAML**."
    )

    # Load raw prompts file
    try:
        raw_prompts = _load_yaml("configs/prompts.yaml")
    except Exception as exc:
        st.error(f"Could not load configs/prompts.yaml: {exc}")
        return

    # Paper reference table
    with st.expander("📖 Paper prompt reference (Appendix D)", expanded=False):
        st.markdown("""
| Stage | Paper equation | Format token |
|---|---|---|
| Context-aware retrieval reflection | Eq. (5) — T^aug + F^aug | `movie_name####judgment` (0 or 1) |
| Recommendation (RAG prompt, GPT-4o) | Eq. (6) — T^rec + F^rec + rag | `movie_name\\n…` (20 titles) |
| Recommendation (REC prompt, GPT-4) | Eq. (6) — T^rec + F^rec + rec | same |
| Reflect-and-rerank | Eq. (7) — T^r&r + F^r&r | `movie_name####rating` (-2..+2) |

The `####` separator is used consistently across all output formats (entity extraction, retrieval reflection, reranking).  
`{context}`, `{retrieved_titles}`, `{rec_titles}` are the placeholder tokens filled at runtime.
        """)

    # Prompt slot definitions
    _SLOTS = [
        ("reflect_retrieval",        "Retrieval Reflection",        "{context}, {retrieved_titles}",
         "Judges whether each CF-retrieved movie is contextually relevant (binary 0/1)."),
        ("recommend_zero_shot",      "Zero-Shot Recommendation",    "{context}",
         "Generates 20 movie recommendations from conversation context only (no CF augmentation)."),
        ("recommend_with_retrieval", "CF-Augmented Recommendation", "{context}, {retrieved_titles}",
         "Generates 20 recommendations using conversation + reflected CF candidates."),
        ("reflect_rerank",           "Reflect & Rerank",            "{context}, {rec_titles}",
         "Scores each of 20 recommended movies on −2..+2 scale; list is sorted by score."),
    ]

    edited: dict = {}

    for slot, display_name, placeholders, description in _SLOTS:
        st.subheader(f"Stage: {display_name}")
        st.caption(f"Placeholders: `{placeholders}` — {description}")

        versions = raw_prompts.get(slot, {})
        version_keys = list(versions.keys())

        # Active version from config
        active_key_raw = cfg["prompts"].get(
            slot, f"{slot}_v1"
        )
        m = re.match(r"^.+_(v\d+)$", active_key_raw)
        active_ver = m.group(1) if m else version_keys[0] if version_keys else "v1"

        col_ver, col_desc = st.columns([1, 4])
        selected_ver = col_ver.selectbox(
            "Version", version_keys,
            index=version_keys.index(active_ver) if active_ver in version_keys else 0,
            key=f"promptver_{slot}",
        )
        ver_data = versions.get(selected_ver, {})
        col_desc.caption(ver_data.get("description", ""))

        # Show current resolved text in editable area
        session_key = f"prompt_text_{slot}"
        if session_key not in st.session_state:
            st.session_state[session_key] = ver_data.get("text", "").strip()

        # Sync text area when version changes
        if st.session_state.get(f"_last_ver_{slot}") != selected_ver:
            st.session_state[session_key] = ver_data.get("text", "").strip()
            st.session_state[f"_last_ver_{slot}"] = selected_ver

        edited_text = st.text_area(
            f"Prompt text — {display_name}",
            value=st.session_state[session_key],
            height=200,
            key=f"promptarea_{slot}",
            help="Edit directly. Press Save to YAML to persist, or just run the pipeline to use the edited version this session.",
        )
        st.session_state[session_key] = edited_text
        edited[slot] = edited_text

        # Token count preview
        try:
            from libs.token_counter import count_tokens
            n = count_tokens(re.sub(r"\{[^}]+\}", "", edited_text), cfg["model"]["llm"])
            st.caption(f"Base prompt tokens (placeholders excluded): **{n:,}**")
        except Exception:
            pass

        st.divider()

    # Save to YAML button
    col_save, col_reset = st.columns([1, 1])
    if col_save.button("💾 Save all edits to configs/prompts.yaml"):
        try:
            for slot, text in edited.items():
                sel_ver = st.session_state.get(f"promptver_{slot}", "v1")
                if slot not in raw_prompts:
                    raw_prompts[slot] = {}
                if sel_ver not in raw_prompts[slot]:
                    raw_prompts[slot][sel_ver] = {}
                raw_prompts[slot][sel_ver]["text"] = text
            with open("configs/prompts.yaml", "w") as f:
                yaml.dump(raw_prompts, f, allow_unicode=True, default_flow_style=False,
                          sort_keys=False, width=120)
            st.success("Saved to configs/prompts.yaml ✓")
        except Exception as exc:
            st.error(f"Save failed: {exc}")

    if col_reset.button("↩ Reset to YAML (discard edits)"):
        for slot, _, _, _ in _SLOTS:
            sel_ver = st.session_state.get(f"promptver_{slot}", "v1")
            ver_data = raw_prompts.get(slot, {}).get(sel_ver, {})
            st.session_state[f"prompt_text_{slot}"] = ver_data.get("text", "").strip()
        st.rerun()

    st.info(
        "💡 **Tip:** Changes here override the YAML for the current pipeline run.  "
        "The pipeline runner reads `st.session_state[f'prompt_text_{slot}']` if set."
    )


def main():
    st.title("🎬 CRAG Pipeline Runner")
    st.markdown(
        "**C**onversational **R**etrieval-**A**ugmented **G**eneration · "
        "Reddit movie recommendation evaluation  |  "
        "[Paper arXiv:2502.14137](https://arxiv.org/abs/2502.14137) · "
        "[OpenRouter](https://openrouter.ai/models) · Ollama · vLLM · OpenAI · Bedrock"
    )

    cfg = sidebar()

    # Auto-estimate tokens once (cached by dataset+K-list key)
    _auto_estimate(cfg)

    # Header metrics bar (instant cost from cached tokens)
    if st.session_state.token_info:
        _render_header_metrics(cfg)
        st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Token Estimation",
        "🚀 Run Pipeline",
        "📈 Results",
        "📝 Prompts",
    ])

    with tab1:
        tab_token_estimation(cfg)
    with tab2:
        tab_run_pipeline(cfg)
    with tab3:
        tab_results(cfg)
    with tab4:
        tab_prompts(cfg)


if __name__ == "__main__":
    main()
