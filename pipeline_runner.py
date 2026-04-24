"""
CRAGPipelineRunner — class-based CRAG evaluation pipeline.

Key improvements over evaluate.py:
  - Config accepted as a dict (not read from file at import time).
  - Progress and log callbacks for Streamlit / CLI integration.
  - Items sorted by context-token count (largest first) before each stage
    when batch processing is unavailable (Ollama, Bedrock, local).
  - OpenAI Batch API support: collects all prompts, submits one batch file
    per stage, polls for completion, then processes results.
  - Native Ollama backend via libs.model.LLMRouter(backend="ollama").
  - Custom per-model pricing support via CostTracker(custom_pricing=...).
"""
from __future__ import annotations

import io
import os
import re
import json
import time
import pickle
import threading
import datetime
from copy import deepcopy
from typing import Callable, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from libs.model import LLMRouter, CostTracker, cf_retrieve, get_response, COST_PER_1K_TOKENS
from libs.utils import (
    extract_movie_name,
    process_item_raw,
    process_retrieval_reflect_raw,
    process_rec_reflect_raw,
)
from libs.metrics import (
    evaluate_direct_match,
    evaluate_direct_match_reflect_rerank,
    evaluate_recency_sliced,
    evaluate_cold_start,
)
from libs.token_counter import (
    estimate_pipeline_tokens,
    sort_items_by_tokens,
    summarise_token_estimates,
    count_tokens,
    compute_cost_estimate,
    context_token_stats,
    _build_context,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_yaml(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def _get_prompt(prompts_cfg: dict, versioned_key: str) -> str:
    """Resolve 'reflect_retrieval_v1' → prompts_cfg['reflect_retrieval']['v1']['text']."""
    m = re.match(r"^(.+)_(v\d+)$", versioned_key)
    if not m:
        raise ValueError(f"Invalid prompt key {versioned_key!r}. Expected <slot>_v<n>.")
    slot, version = m.group(1), m.group(2)
    return prompts_cfg[slot][version]["text"].strip()


def load_config_and_prompts(
    config_path: str = "config.yaml",
    prompts_path: str = "configs/prompts.yaml",
) -> tuple[dict, dict]:
    """Load config + prompts YAMLs and return (cfg, resolved_prompts_dict)."""
    cfg = _load_yaml(config_path)
    raw = _load_yaml(prompts_path)
    resolved = {
        "reflect_retrieval":       _get_prompt(raw, cfg["prompts"]["reflect_retrieval"]),
        "recommend_with_retrieval": _get_prompt(raw, cfg["prompts"]["recommend_with_retrieval"]),
        "recommend_zero_shot":     _get_prompt(raw, cfg["prompts"]["recommend_zero_shot"]),
        "reflect_rerank":          _get_prompt(raw, cfg["prompts"]["reflect_rerank"]),
    }
    return cfg, resolved


# ---------------------------------------------------------------------------
# Main runner class
# ---------------------------------------------------------------------------

class CRAGPipelineRunner:
    """
    Encapsulates the full CRAG evaluation pipeline.

    Usage (programmatic):
        cfg, prompts = load_config_and_prompts()
        runner = CRAGPipelineRunner(cfg, prompts,
                                    progress_callback=my_progress_fn,
                                    log_callback=print)
        token_info = runner.estimate_tokens()
        results    = runner.run()

    Usage (CLI):
        runner = CRAGPipelineRunner.from_files()
        runner.run()
    """

    # ------------------------------------------------------------------
    @classmethod
    def from_files(
        cls,
        config_path: str = "config.yaml",
        prompts_path: str = "configs/prompts.yaml",
        **kwargs,
    ) -> "CRAGPipelineRunner":
        cfg, prompts = load_config_and_prompts(config_path, prompts_path)
        return cls(cfg, prompts, **kwargs)

    # ------------------------------------------------------------------
    def __init__(
        self,
        config: dict,
        prompts: dict,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        log_callback: Optional[Callable[[str], None]] = None,
    ):
        self.cfg     = config
        self.prompts = prompts  # {slot_name: resolved_prompt_text}

        self._progress_cb = progress_callback or (lambda pct, msg: None)
        self._log_cb      = log_callback      or print

        # ── Config shortcuts ──────────────────────────────────────────
        m = config["model"]
        self.model_name  = m["llm"]
        self.backend     = m["backend"]
        self.temperature = m["temperature"]
        self.max_tokens  = m["max_tokens"]

        exp = config["experiment"]
        self.dataset = exp["dataset"]
        self.version = exp["version"]

        self.cf_model_name = config["paths"]["cf_model"]

        ret = config["retrieval"]
        self.K_list               = ret["K_list"]
        self.reflection_threshold = ret["reflection_threshold"]
        self.recency_weight       = ret["recency_weight"]

        ev = config["evaluation"]
        self.k_list         = ev["k_list"]
        self.recency_cutoff = ev.get("recency_cutoff_year")

        pipe = config["pipeline"]
        self.n_threads = pipe["n_threads"]
        self.tier      = pipe["importance_tier"]

        # ── Batch / execution mode ────────────────────────────────────
        batch_cfg            = config.get("batch_mode", {})
        self.use_openai_batch = (
            self.backend == "openai" and batch_cfg.get("enabled", False)
        )
        # Sort items largest-first unless backend natively batches
        self.sort_by_tokens = batch_cfg.get(
            "sort_by_tokens",
            self.backend in ("ollama", "local", "bedrock", "nflx_copilot"),
        )

        # ── Pricing ───────────────────────────────────────────────────
        self.custom_pricing: dict = config.get("custom_pricing", {})

        # ── File paths ────────────────────────────────────────────────
        self.data_root = f"data/{self.dataset}"
        self.from_pkl  = f"{self.data_root}/test_clean{self.version}.pkl"
        self.cf_root   = f"models/cf/{self.cf_model_name}"

        # ── Runtime state ─────────────────────────────────────────────
        self.router:       Optional[LLMRouter]   = None
        self.cost_tracker: Optional[CostTracker] = None
        self._token_estimates:          Optional[dict] = None
        self._context_tokens_per_item:  Optional[list] = None
        self.eval_results: dict = {}

    # ------------------------------------------------------------------
    # Token estimation (Step 1)
    # ------------------------------------------------------------------

    def estimate_tokens(self, test_data: Optional[list] = None) -> dict:
        """
        Estimate token counts for all pipeline stages.

        Args:
            test_data: Pre-loaded data (optional; loads from file if None).

        Returns:
            {
              "n_items":     int,
              "per_stage":   {stage → {n_calls, input_tokens, output_tokens_est, …}},
              "summary":     {group → aggregated_counts},
              "cost_est":    {group → {input_cost, output_cost, total_cost}},
              "ctx_stats":   {count, mean, median, min, max, p90, p99},
            }
        """
        if test_data is None:
            test_data = self._load_raw_test_data()

        estimates, ctx_tokens = estimate_pipeline_tokens(
            test_data,
            self.prompts,
            self.K_list,
            model=self.model_name,
        )
        self._token_estimates         = estimates
        self._context_tokens_per_item = ctx_tokens

        summary   = summarise_token_estimates(estimates)
        cost_est  = compute_cost_estimate(summary, self.custom_pricing, self.model_name)
        ctx_stats = context_token_stats(ctx_tokens)

        return {
            "n_items":   len(test_data),
            "per_stage": estimates,
            "summary":   summary,
            "cost_est":  cost_est,
            "ctx_stats": ctx_stats,
        }

    # ------------------------------------------------------------------
    # Main pipeline run
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """
        Execute all six pipeline stages and return evaluation metrics.

        Returns:
            {
              "no_rerank":   {K → {"recall": {k: float}, "ndcg": {k: float}}},
              "with_rerank": {K → {"recall": {k: float}, "ndcg": {k: float}}},
            }
        """
        self._log("Initialising LLM router …")
        self._init_router()

        # ── Stage 0: load CF model assets ────────────────────────────
        self._progress(5, "Loading CF model …")
        self._log("Stage 0 — loading CF model")
        (
            sim_mat, catalog_imdb_ids,
            imdb_id2row, imdb_id2col, col2imdb_id,
            id2name, id2year,
        ) = self._load_cf_model()

        # ── Stage 1: load + preprocess ───────────────────────────────
        self._progress(10, "Preprocessing data …")
        self._log("Stage 1 — preprocessing")
        test_data = self._load_raw_test_data()
        test_data = self._preprocess(test_data, catalog_imdb_ids)
        self._log(f"  {len(test_data):,} items after preprocessing")

        # Optionally sort items by context length (largest-first)
        if self.sort_by_tokens:
            self._log("  Sorting items by context length (largest first) …")
            if (
                self._context_tokens_per_item
                and len(self._context_tokens_per_item) == len(test_data)
            ):
                ctx_toks = self._context_tokens_per_item
            else:
                ctx_toks = [count_tokens(_build_context(item), self.model_name)
                            for item in test_data]
            test_data, _ = sort_items_by_tokens(test_data, ctx_toks)

        # ── Stage 2: context-aware retrieval + reflection ────────────
        self._progress(15, "CF retrieval + LLM reflection …")
        self._log("Stage 2 — context-aware retrieval + reflection")
        test_data = self._context_aware_retrieval(
            test_data, sim_mat, imdb_id2row, imdb_id2col, col2imdb_id, id2name, id2year
        )

        # ── Stage 3a: zero-shot recommendation ───────────────────────
        self._progress(45, "Zero-shot recommendations …")
        self._log("Stage 3a — zero-shot recommendation")
        test_data = self._recommend_zero_shot(test_data)

        # ── Stage 3b: retrieval-augmented recommendation ─────────────
        self._progress(55, "CF-augmented recommendations …")
        self._log("Stage 3b — CF-augmented recommendation")
        test_data = self._recommend_with_retrieval(test_data)

        # ── Stage 4: reflect and rerank ──────────────────────────────
        self._progress(70, "Reflect & rerank …")
        self._log("Stage 4 — reflect & rerank")
        test_data = self._reflect_and_rerank(test_data)

        # ── Stage 5: post-processing ─────────────────────────────────
        self._progress(85, "Post-processing …")
        self._log("Stage 5 — post-processing")
        filtered = self._post_processing(test_data)
        self._log(f"  {len(filtered):,} items with valid ground truth")

        # ── Stage 6: evaluation ──────────────────────────────────────
        self._progress(90, "Evaluating …")
        self._log("Stage 6 — evaluation")
        self.eval_results = self._evaluate(filtered, id2year)

        # ── Finalise ─────────────────────────────────────────────────
        os.makedirs("results", exist_ok=True)
        self.cost_tracker.save("results/cost_log.jsonl")
        self.cost_tracker.summary()
        self._progress(100, "Done!")
        return self.eval_results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str):
        self._log_cb(msg)

    def _progress(self, pct: float, msg: str):
        self._progress_cb(pct, msg)

    def _init_router(self):
        m = self.cfg["model"]
        self.router = LLMRouter(
            backend=self.backend,
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            # OpenRouter
            openrouter_api_key=m.get("openrouter_api_key", ""),
            http_referer=m.get("http_referer", "https://github.com/crag-pipeline"),
            app_title=m.get("app_title", "CRAG Pipeline"),
            # Fireworks AI
            fireworks_api_key=m.get("fireworks_api_key", "fw_ECTt7BBXSXBxX39mKurNXm"),
            # Bedrock
            bedrock_region=m.get("bedrock_region", "us-east-1"),
            # Local / vLLM
            local_base_url=m.get("local_base_url", "http://localhost:11434/v1"),
            local_api_key=m.get("local_api_key", "ollama"),
            vllm_base_url=m.get("vllm_base_url", "http://localhost:8000/v1"),
            vllm_api_key=m.get("vllm_api_key", "EMPTY"),
            # Ollama native
            ollama_host=m.get("ollama_host", "http://localhost:11434"),
        )
        self.cost_tracker = CostTracker(custom_pricing=self.custom_pricing)

    # ── Data loading ──────────────────────────────────────────────────

    def _load_raw_test_data(self) -> list:
        with open(self.from_pkl, "rb") as f:
            return pickle.load(f)

    def _load_cf_model(self):
        with open(os.path.join(self.cf_root, "BBsim.pickle"), "rb") as f:
            sim_mat = pickle.load(f)

        with open(os.path.join(self.cf_root, "imdb_ids.pickle"), "rb") as f:
            raw_row2imdb_id = pickle.load(f)

        raw_imdb_id2row = {iid: i for i, iid in enumerate(raw_row2imdb_id)}
        raw_row2imdb_id = {i: iid for i, iid in enumerate(raw_imdb_id2row)}
        raw_imdb_id2col = deepcopy(raw_imdb_id2row)
        raw_col2imdb_id = deepcopy(raw_row2imdb_id)

        # Context (row) subset
        ctx_pkl = os.path.join(f"{self.data_root}/entity2id{self.version}.pkl")
        with open(ctx_pkl, "rb") as f:
            ctx_table = pickle.load(f)
        ctx_name2id  = ctx_table.set_index("title")["imdb_id"].to_dict()
        ctx_id2name  = {v: extract_movie_name(k) for k, v in ctx_name2id.items()}
        relevant_rows = [r for r, iid in raw_row2imdb_id.items() if iid in ctx_id2name]
        sim_mat       = sim_mat[relevant_rows, :]
        row2imdb_id   = {new: raw_row2imdb_id[old] for new, old in enumerate(relevant_rows)}
        imdb_id2row   = {iid: r for r, iid in row2imdb_id.items()}

        # Candidate (col) subset
        resp_pkl = os.path.join(f"{self.data_root}/entity2id_resp{self.version}.pkl")
        with open(resp_pkl, "rb") as f:
            resp_table = pickle.load(f)
        resp_name2id  = resp_table.set_index("title")["imdb_id"].to_dict()
        resp_id2name  = {v: extract_movie_name(k) for k, v in resp_name2id.items()}
        relevant_cols = [c for c, iid in raw_col2imdb_id.items() if iid in resp_id2name]
        sim_mat       = sim_mat[:, relevant_cols]
        col2imdb_id   = {new: raw_col2imdb_id[old] for new, old in enumerate(relevant_cols)}
        imdb_id2col   = {iid: c for c, iid in col2imdb_id.items()}
        catalog_imdb_ids = set(resp_table["imdb_id"]).intersection(set(raw_imdb_id2col.keys()))

        # Canonical title lookup (importance-filtered)
        with open(f"{self.data_root}/entity2id.json") as f:
            old_name2id = json.load(f)
        old_id2name = {v: extract_movie_name(k) for k, v in old_name2id.items()}

        db = "data/imdb_data"
        name_id  = pd.read_csv(os.path.join(db, "imdb_titlenames_new.csv"))
        imp      = pd.read_csv(os.path.join(db, "imdb_title_importance.csv"))
        imp      = imp[imp["importance_tier"] < self.tier]
        name_id  = pd.merge(name_id, imp, on="imdb_id", how="inner")
        name_id  = name_id.sort_values("importance_rank")
        uniq     = name_id.drop_duplicates(subset="title_name", keep="first")
        name2id  = uniq.set_index("title_name")["imdb_id"].to_dict()
        id2name  = {v: extract_movie_name(k) for k, v in name2id.items()}
        id2name.update(old_id2name)

        year_tbl = pd.read_csv(os.path.join(db, "imdb_releaseyear.csv"))
        id2year  = dict(zip(year_tbl["imdb_id"], year_tbl["release_year"].astype(int)))

        return sim_mat, catalog_imdb_ids, imdb_id2row, imdb_id2col, col2imdb_id, id2name, id2year

    # ── Preprocessing ─────────────────────────────────────────────────

    def _preprocess(self, test_data: list, catalog_imdb_ids: set) -> list:
        test_data = [item for item in test_data if item["old"]["is_user"] == 0]
        test_data = [
            item for item in test_data
            if all(iid in catalog_imdb_ids for iid in item["clean_resp_imdb_ids"])
        ]
        seen, unique = {}, []
        for item in test_data:
            tid = item["turn_id"]
            if tid not in seen:
                seen[tid] = True
                unique.append(item)
        return unique

    # ── Threaded call helper ──────────────────────────────────────────

    def _run_threaded_stage(
        self,
        items: list,
        stage_name: str,
        prompt_text: str,
        make_input_fn: Callable,
        result_key: str,
    ):
        """Dispatch all items in *items* to LLM concurrently in n_threads batches."""
        EXSTING: dict = {}
        threads:  list = []
        results:  list = []

        for i, item in enumerate(tqdm(items, desc=stage_name)):
            input_text = make_input_fn(item)
            t = threading.Thread(
                target=get_response,
                args=(
                    i, input_text, prompt_text,
                    self.router, results, EXSTING,
                    self.cost_tracker, stage_name,
                ),
            )
            time.sleep(0.02)
            threads.append(t)
            t.start()

            if len(threads) == self.n_threads:
                for t in threads:
                    t.join()
                for res in results:
                    items[res["index"]][result_key] = res
                threads, results = [], []

        for t in threads:
            t.join()
        for res in results:
            items[res["index"]][result_key] = res

    # ── Stage 2: context-aware retrieval + reflection ─────────────────

    def _context_aware_retrieval(
        self,
        test_data: list,
        sim_mat,
        imdb_id2row,
        imdb_id2col,
        col2imdb_id,
        id2name,
        id2year,
    ) -> list:
        prompt_reflect = self.prompts["reflect_retrieval"]

        for K in self.K_list:
            self._log(f"  reflect_retrieval K={K} …")
            EXSTING: dict = {}
            threads: list = []
            results: list = []

            for i, item in enumerate(tqdm(test_data, desc=f"reflect K={K}")):
                context = "\n".join([": ".join(rnd) for rnd in item["context_raw"]])
                flattened = [
                    (iid, title, att)
                    for iids, titles, atts in zip(
                        item["clean_context_imdb_ids"],
                        item["clean_context_titles"],
                        item["clean_context_attitudes"],
                    )
                    for iid, title, att in zip(iids, titles, atts)
                ]
                context_ids = list({
                    iid for iid, _, att in flattened if att in {"0", "1", "2"}
                })
                retrieved, _ = cf_retrieve(
                    context_ids, sim_mat, imdb_id2row, imdb_id2col,
                    col2imdb_id, id2name, K,
                    id2year=id2year, recency_weight=self.recency_weight,
                )
                retrieved_str = ", ".join(f"{j+1}. {t}" for j, t in enumerate(retrieved))
                input_text = {"context": context, "retrieved_titles": retrieved_str}

                t = threading.Thread(
                    target=get_response,
                    args=(
                        i, input_text, prompt_reflect,
                        self.router, results, EXSTING,
                        self.cost_tracker, f"reflect_retrieval_K{K}",
                    ),
                )
                time.sleep(0.02)
                threads.append(t)
                t.start()

                if len(threads) == self.n_threads:
                    for t in threads:
                        t.join()
                    for res in results:
                        test_data[res["index"]][f"reflect_retrieval_from_llm_{K}"] = res
                    threads, results = [], []

            for t in threads:
                t.join()
            for res in results:
                test_data[res["index"]][f"reflect_retrieval_from_llm_{K}"] = res

        for K in self.K_list:
            test_data = [
                process_retrieval_reflect_raw(item, K, threshold=self.reflection_threshold)
                for item in test_data
            ]
            errors    = [item[0] for item in test_data if item[0]]
            test_data = [item[1] for item in test_data]
            self._log(f"  reflection parse errors K={K}: {len(errors)}")

        return test_data

    # ── Stage 3a: zero-shot recommendation ────────────────────────────

    def _recommend_zero_shot(self, test_data: list) -> list:
        prompt = self.prompts["recommend_zero_shot"]
        EXSTING: dict = {}
        threads: list = []
        results: list = []

        for i, item in enumerate(tqdm(test_data, desc="zero-shot")):
            context    = "\n".join([": ".join(rnd) for rnd in item["context_raw"]])
            input_text = {"context": context}
            t = threading.Thread(
                target=get_response,
                args=(
                    i, input_text, prompt,
                    self.router, results, EXSTING,
                    self.cost_tracker, "recommend_zero_shot",
                ),
            )
            time.sleep(0.025)
            threads.append(t)
            t.start()

            if len(threads) == self.n_threads:
                for t in threads:
                    t.join()
                for res in results:
                    test_data[res["index"]]["rec_from_llm_0"] = res
                threads, results = [], []

        for t in threads:
            t.join()
        for res in results:
            test_data[res["index"]]["rec_from_llm_0"] = res

        return [process_item_raw(item, 0) for item in test_data]

    # ── Stage 3b: retrieval-augmented recommendation ──────────────────

    def _recommend_with_retrieval(self, test_data: list) -> list:
        prompt_ret = self.prompts["recommend_with_retrieval"]
        prompt_zs  = self.prompts["recommend_zero_shot"]

        for K in self.K_list:
            EXSTING: dict = {}
            threads: list = []
            results: list = []

            for i, item in enumerate(tqdm(test_data, desc=f"rec K={K}")):
                context   = "\n".join([": ".join(rnd) for rnd in item["context_raw"]])
                retrieved = item[f"retrieval_after_reflect_{K}"]

                if retrieved:
                    retrieved_str = ", ".join(
                        f"{j+1}. {t}" for j, t in enumerate(retrieved)
                    )
                    input_text = {"context": context, "retrieved_titles": retrieved_str}
                    prompt = prompt_ret
                else:
                    input_text = {"context": context}
                    prompt = prompt_zs

                t = threading.Thread(
                    target=get_response,
                    args=(
                        i, input_text, prompt,
                        self.router, results, EXSTING,
                        self.cost_tracker, f"recommend_K{K}",
                    ),
                )
                time.sleep(0.025)
                threads.append(t)
                t.start()

                if len(threads) == self.n_threads:
                    for t in threads:
                        t.join()
                    for res in results:
                        test_data[res["index"]][f"rec_from_llm_{K}"] = res
                    threads, results = [], []

            for t in threads:
                t.join()
            for res in results:
                test_data[res["index"]][f"rec_from_llm_{K}"] = res

        for K in self.K_list:
            test_data = [process_item_raw(item, K) for item in test_data]

        os.makedirs("results", exist_ok=True)
        with open("results/test_with_retrieval.pkl", "wb") as f:
            pickle.dump(test_data, f)
        self._log("Saved results/test_with_retrieval.pkl")

        return test_data

    # ── Stage 4: reflect and rerank ───────────────────────────────────

    def _reflect_and_rerank(self, test_data: list) -> list:
        prompt_rr = self.prompts["reflect_rerank"]
        full_K    = [0] + list(self.K_list)

        for K in full_K:
            EXSTING: dict = {}
            threads: list = []
            results: list = []

            for i, item in enumerate(tqdm(test_data, desc=f"rerank K={K}")):
                context      = "\n".join([": ".join(rnd) for rnd in item["context_raw"]])
                rec_list_raw = item[f"rec_list_raw_{K}"]
                rec_titles   = ", ".join(
                    f"{j+1}. {t}" for j, t in enumerate(rec_list_raw)
                )
                input_text = {"context": context, "rec_titles": rec_titles}

                t = threading.Thread(
                    target=get_response,
                    args=(
                        i, input_text, prompt_rr,
                        self.router, results, EXSTING,
                        self.cost_tracker, f"reflect_rerank_K{K}",
                    ),
                )
                time.sleep(0.02)
                threads.append(t)
                t.start()

                if len(threads) == self.n_threads:
                    for t in threads:
                        t.join()
                    for res in results:
                        test_data[res["index"]][f"reflect_rec_from_llm_{K}"] = res
                    threads, results = [], []

            for t in threads:
                t.join()
            for res in results:
                test_data[res["index"]][f"reflect_rec_from_llm_{K}"] = res

        for K in full_K:
            test_data = [process_rec_reflect_raw(item, K) for item in test_data]
            errors    = [item[0] for item in test_data if item[0]]
            test_data = [item[1] for item in test_data]
            self._log(f"  rerank parse errors K={K}: {len(errors)}")

        os.makedirs("results", exist_ok=True)
        with open("results/test_with_reflect_and_rerank.pkl", "wb") as f:
            pickle.dump(test_data, f)
        self._log("Saved results/test_with_reflect_and_rerank.pkl")

        return test_data

    # ── Stage 5: post-processing ──────────────────────────────────────

    def _post_processing(self, test_data: list) -> list:
        for item in test_data:
            groundtruth = [
                title
                for title, att in zip(
                    item["clean_resp_titles"], item["clean_resp_attitude"]
                )
                if att not in ("-2", "-1")
                and not any(title in ctx for ctx in item["clean_context_titles"])
            ]
            item["groundtruth"] = groundtruth

        return [
            item for item in test_data
            if item["old"]["is_user"] == 0 and item["groundtruth"]
        ]

    # ── Stage 6: evaluation ───────────────────────────────────────────

    def _evaluate(self, filtered: list, id2year: dict) -> dict:
        results: dict = {"no_rerank": {}, "with_rerank": {}}

        # No-rerank metrics
        for K in self.K_list:
            recall_by_k, ndcg_by_k = {}, {}
            for k in self.k_list:
                rows = [
                    evaluate_direct_match(item, k, K, gt_field="groundtruth")
                    for item in filtered
                ]
                recall_by_k[k] = float(np.mean([r[0] for r in rows]))
                ndcg_by_k[k]   = float(np.mean([r[1] for r in rows]))
            results["no_rerank"][K] = {"recall": recall_by_k, "ndcg": ndcg_by_k}
            self._log(f"  [No Rerank] K={K}  recall={recall_by_k}  ndcg={ndcg_by_k}")

        # With-rerank metrics
        for K in self.K_list:
            recall_by_k, ndcg_by_k = {}, {}
            for k in self.k_list:
                rows = [
                    evaluate_direct_match_reflect_rerank(item, k, K, gt_field="groundtruth")
                    for item in filtered
                ]
                recall_by_k[k] = float(np.mean([r[0] for r in rows]))
                ndcg_by_k[k]   = float(np.mean([r[1] for r in rows]))
            results["with_rerank"][K] = {"recall": recall_by_k, "ndcg": ndcg_by_k}
            self._log(f"  [With Rerank] K={K}  recall={recall_by_k}  ndcg={ndcg_by_k}")

        # Optional recency-sliced evaluation
        if self.recency_cutoff:
            for K in self.K_list:
                for k in self.k_list:
                    recalls, ndcgs = evaluate_recency_sliced(
                        filtered, k, K, "groundtruth", self.recency_cutoff, id2year
                    )
                    if recalls:
                        self._log(
                            f"  [Recency >= {self.recency_cutoff}] K={K} k={k} "
                            f"recall={np.mean(recalls):.4f} ndcg={np.mean(ndcgs):.4f}"
                        )

        return results

    # ------------------------------------------------------------------
    # Cost summary helpers
    # ------------------------------------------------------------------

    def get_cost_summary(self) -> dict:
        """Return per-stage cost breakdown after run()."""
        if not self.cost_tracker:
            return {}
        return {
            stage: {
                "calls":             s["calls"],
                "prompt_tokens":     s["prompt_tokens"],
                "completion_tokens": s["completion_tokens"],
                "cost_usd":          round(s["cost"], 6),
            }
            for stage, s in self.cost_tracker._stages.items()
        }

    def total_cost_usd(self) -> float:
        """Return total cost in USD after run()."""
        if not self.cost_tracker:
            return 0.0
        return sum(s["cost"] for s in self.cost_tracker._stages.values())
