import os
import re
import time
import json
import pickle
import threading
import multiprocessing

import yaml
from tqdm import tqdm
from copy import deepcopy
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from editdistance import eval as distance

from libs.utils import extract_movie_name, process_item_raw
from libs.utils import process_retrieval_reflect_raw
from libs.utils import process_rec_reflect_raw
from libs.model import cf_retrieve, get_response, LLMRouter, CostTracker
from libs.metrics import evaluate_direct_match
from libs.metrics import evaluate_direct_match_reflect_rerank
from libs.metrics import evaluate_recency_sliced, evaluate_cold_start


# ---------------------------------------------------------------------------
# Config + prompt loading
# ---------------------------------------------------------------------------
def _load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def _load_prompts(path="configs/prompts.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def _get_prompt(prompts_cfg, versioned_key):
    """Resolve 'reflect_retrieval_v1' -> prompts_cfg['reflect_retrieval']['v1']['text']."""
    m = re.match(r'^(.+)_(v\d+)$', versioned_key)
    if not m:
        raise ValueError(f"Invalid prompt key {versioned_key!r}. Expected format: <slot>_v<n>")
    slot, version = m.group(1), m.group(2)
    return prompts_cfg[slot][version]['text'].strip()


cfg = _load_config()
prompts_cfg = _load_prompts()

# ---------------------------------------------------------------------------
# Shortcuts from config
# ---------------------------------------------------------------------------
model_name   = cfg['model']['llm']
backend      = cfg['model']['backend']
temperature  = cfg['model']['temperature']
max_tokens   = cfg['model']['max_tokens']

dataset      = cfg['experiment']['dataset']
version      = cfg['experiment']['version']
method       = cfg['experiment']['method']

cf_model_name     = cfg['paths']['cf_model']
K_list            = cfg['retrieval']['K_list']
k_list            = cfg['evaluation']['k_list']
n_threads         = cfg['pipeline']['n_threads']
tier              = cfg['pipeline']['importance_tier']
recency_weight    = cfg['retrieval']['recency_weight']
reflection_threshold = cfg['retrieval']['reflection_threshold']
recency_cutoff_year  = cfg['evaluation']['recency_cutoff_year']

data_root = f"data/{dataset}"
from_pkl  = f"{data_root}/test_clean{version}.pkl"
cf_root   = f"models/cf/{cf_model_name}"

# Active prompt strings (resolved from registry)
prompt_reflect_titles        = _get_prompt(prompts_cfg, cfg['prompts']['reflect_retrieval'])
prompt_with_retrieved_titles = _get_prompt(prompts_cfg, cfg['prompts']['recommend_with_retrieval'])
prompt_no_title              = _get_prompt(prompts_cfg, cfg['prompts']['recommend_zero_shot'])
prompt_reflect_rec_titles    = _get_prompt(prompts_cfg, cfg['prompts']['reflect_rerank'])

# Metric accumulators (populated by evaluate_* functions)
metrics     = {}
avg_metrics = {}

# Module-level router and cost tracker (initialised in main())
router:       LLMRouter   = None
cost_tracker: CostTracker = None


# ---------------------------------------------------------------------------
# Stage 0 — Load and process CF model
# ---------------------------------------------------------------------------
def load_and_process_cf_model():
    """
    Load the EASE similarity matrix, IMDB mappings, title metadata, and
    release-year lookup.  Slices the matrix to the context- and
    catalog-item subsets relevant to the test set.
    """
    sim_mat_pkl = os.path.join(cf_root, "BBsim.pickle")
    with open(sim_mat_pkl, "rb") as f:
        sim_mat = pickle.load(f)

    row2imdb_id_pkl = os.path.join(cf_root, "imdb_ids.pickle")
    with open(row2imdb_id_pkl, "rb") as f:
        raw_row2imdb_id = pickle.load(f)

    raw_imdb_id2row = {iid: i for i, iid in enumerate(raw_row2imdb_id)}
    raw_row2imdb_id = {i: iid for i, iid in enumerate(raw_imdb_id2row)}
    raw_imdb_id2col = deepcopy(raw_imdb_id2row)
    raw_col2imdb_id = deepcopy(raw_row2imdb_id)

    # --- Context-item (row) subset ---
    reddit_test_meta_pkl = os.path.join(f'{data_root}/entity2id{version}.pkl')
    with open(reddit_test_meta_pkl, "rb") as f:
        reddit_test_id_name_table = pickle.load(f)

    reddit_test_name2id = reddit_test_id_name_table.set_index('title')['imdb_id'].to_dict()
    reddit_test_id2name = {v: extract_movie_name(k) for k, v in reddit_test_name2id.items()}
    relevant_rows = [r for r, iid in raw_row2imdb_id.items() if iid in reddit_test_id2name]
    sim_mat = sim_mat[relevant_rows, :]
    row2imdb_id = {new: raw_row2imdb_id[old] for new, old in enumerate(relevant_rows)}
    imdb_id2row = {iid: r for r, iid in row2imdb_id.items()}

    # --- Candidate-item (col) subset ---
    reddit_test_resp_meta_pkl = os.path.join(f'{data_root}/entity2id_resp{version}.pkl')
    with open(reddit_test_resp_meta_pkl, "rb") as f:
        reddit_test_resp_id_name_table = pickle.load(f)

    reddit_test_resp_name2id = reddit_test_resp_id_name_table.set_index('title')['imdb_id'].to_dict()
    reddit_test_resp_id2name = {v: extract_movie_name(k) for k, v in reddit_test_resp_name2id.items()}
    relevant_cols = [c for c, iid in raw_col2imdb_id.items() if iid in reddit_test_resp_id2name]
    sim_mat = sim_mat[:, relevant_cols]
    col2imdb_id = {new: raw_col2imdb_id[old] for new, old in enumerate(relevant_cols)}
    imdb_id2col = {iid: c for c, iid in col2imdb_id.items()}

    catalog_imdb_ids = set(reddit_test_resp_id_name_table["imdb_id"]).intersection(
        set(raw_imdb_id2col.keys())
    )

    # --- Canonical title lookup (importance-filtered) ---
    old_meta_json = os.path.join(f'{data_root}/entity2id.json')
    old_name2id = json.load(open(old_meta_json))
    old_id2name = {v: extract_movie_name(k) for k, v in old_name2id.items()}

    database_root = "data/imdb_data"
    name_id_table = pd.read_csv(os.path.join(database_root, "imdb_titlenames_new.csv"))
    importance_table = pd.read_csv(os.path.join(database_root, "imdb_title_importance.csv"))
    importance_table = importance_table[importance_table["importance_tier"] < tier]
    name_id_table = pd.merge(name_id_table, importance_table, on='imdb_id', how='inner')
    name_id_table = name_id_table.sort_values(by='importance_rank')
    unique_titles = name_id_table.drop_duplicates(subset='title_name', keep='first')
    name2id = unique_titles.set_index('title_name')['imdb_id'].to_dict()
    id2name = {v: extract_movie_name(k) for k, v in name2id.items()}
    id2name.update(old_id2name)

    # --- Release-year lookup (used for recency weighting and sliced eval) ---
    year_table = pd.read_csv(os.path.join(database_root, "imdb_releaseyear.csv"))
    id2year = dict(zip(year_table["imdb_id"], year_table["release_year"].astype(int)))

    return sim_mat, catalog_imdb_ids, imdb_id2row, imdb_id2col, col2imdb_id, id2name, id2year


# ---------------------------------------------------------------------------
# Stage 1 — Pre-process
# ---------------------------------------------------------------------------
def pre_process(test_data, catalog_imdb_ids):
    """Keep system turns whose ground-truth items are all in the catalog; deduplicate."""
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


# ---------------------------------------------------------------------------
# Stage 2 — Context-aware retrieval + LLM reflection
# ---------------------------------------------------------------------------
def context_aware_retrieval(
    test_data_with_rec,
    sim_mat,
    imdb_id2row,
    imdb_id2col,
    col2imdb_id,
    id2name,
    id2year,
):
    """CF retrieval followed by LLM relevance reflection for each K in K_list."""
    print("-----Context-aware Reflection-----")
    for K in K_list:
        EXSTING, threads, results = {}, [], []

        for i, item in enumerate(tqdm(
            test_data_with_rec,
            total=len(test_data_with_rec),
            desc=f"reflecting on retrieved titles — K={K}",
        )):
            context = "\n".join([": ".join(rnd) for rnd in item['context_raw']])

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

            retrieved_titles, _ = cf_retrieve(
                context_ids, sim_mat, imdb_id2row, imdb_id2col, col2imdb_id, id2name, K,
                id2year=id2year, recency_weight=recency_weight,
            )
            retrieved_titles_str = ", ".join(
                f"{j+1}. {t}" for j, t in enumerate(retrieved_titles)
            )

            input_text = {"context": context, "retrieved_titles": retrieved_titles_str}

            t = threading.Thread(
                target=get_response,
                args=(
                    i, input_text, prompt_reflect_titles,
                    router, results, EXSTING,
                    cost_tracker, f"reflect_retrieval_K{K}",
                ),
            )
            time.sleep(0.02)
            threads.append(t)
            t.start()

            if len(threads) == n_threads:
                for t in threads:
                    t.join()
                for res in results:
                    test_data_with_rec[res["index"]][f"reflect_retrieval_from_llm_{K}"] = res
                threads, results = [], []
                time.sleep(0)

        for t in threads:
            t.join()
        for res in results:
            test_data_with_rec[res["index"]][f"reflect_retrieval_from_llm_{K}"] = res

    for K in K_list:
        test_data_with_rec = [
            process_retrieval_reflect_raw(item, K, threshold=reflection_threshold)
            for item in test_data_with_rec
        ]
        errors = [item[0] for item in test_data_with_rec if item[0]]
        test_data_with_rec = [item[1] for item in test_data_with_rec]
        print(f"  reflection parse errors for K={K}: {len(errors)}")


# ---------------------------------------------------------------------------
# Stage 3a — Zero-shot baseline recommendation
# ---------------------------------------------------------------------------
def recommend_zero_shot(test_data_with_rec):
    """LLM recommendation with no retrieval augmentation (K=0 baseline)."""
    print("-----Zero-shot Recommendation-----")
    EXSTING, threads, results = {}, [], []

    for i, item in enumerate(tqdm(
        test_data_with_rec,
        total=len(test_data_with_rec),
        desc="zero-shot recommendations",
    )):
        context = "\n".join([": ".join(rnd) for rnd in item['context_raw']])
        input_text = {"context": context}

        t = threading.Thread(
            target=get_response,
            args=(
                i, input_text, prompt_no_title,
                router, results, EXSTING,
                cost_tracker, "recommend_zero_shot",
            ),
        )
        time.sleep(0.025)
        threads.append(t)
        t.start()

        if len(threads) == n_threads:
            for t in threads:
                t.join()
            for res in results:
                test_data_with_rec[res["index"]]["rec_from_llm_0"] = res
            threads, results = [], []
            time.sleep(0)

    for t in threads:
        t.join()
    for res in results:
        test_data_with_rec[res["index"]]["rec_from_llm_0"] = res

    test_data_with_rec = [process_item_raw(item, 0) for item in test_data_with_rec]
    return test_data_with_rec


# ---------------------------------------------------------------------------
# Stage 3b — CRAG recommendation (retrieval-augmented)
# ---------------------------------------------------------------------------
def recommend_with_retrieval(test_data_with_rec):
    """LLM recommendation augmented with reflected CF candidates for each K."""
    for K in K_list:
        print(f"-----CF-Augmented Recommendation (K={K})-----")
        EXSTING, threads, results = {}, [], []

        for i, item in enumerate(tqdm(
            test_data_with_rec,
            total=len(test_data_with_rec),
            desc=f"recommendations — K={K}",
        )):
            context = "\n".join([": ".join(rnd) for rnd in item['context_raw']])
            retrieved = item[f"retrieval_after_reflect_{K}"]

            if retrieved:
                retrieved_str = ", ".join(f"{j+1}. {t}" for j, t in enumerate(retrieved))
                input_text = {"context": context, "retrieved_titles": retrieved_str}
                prompt = prompt_with_retrieved_titles
            else:
                # Degenerate to zero-shot when reflection removes all candidates
                input_text = {"context": context}
                prompt = prompt_no_title

            t = threading.Thread(
                target=get_response,
                args=(
                    i, input_text, prompt,
                    router, results, EXSTING,
                    cost_tracker, f"recommend_K{K}",
                ),
            )
            time.sleep(0.025)
            threads.append(t)
            t.start()

            if len(threads) == n_threads:
                for t in threads:
                    t.join()
                for res in results:
                    test_data_with_rec[res["index"]][f"rec_from_llm_{K}"] = res
                threads, results = [], []
                time.sleep(0)

        for t in threads:
            t.join()
        for res in results:
            test_data_with_rec[res["index"]][f"rec_from_llm_{K}"] = res

    for K in K_list:
        test_data_with_rec = [process_item_raw(item, K) for item in test_data_with_rec]

    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)
    save_file = os.path.join(save_dir, "test_with_retrieval.pkl")
    with open(save_file, "wb") as f:
        pickle.dump(test_data_with_rec, f)
    print(f"Saved: {save_file}")

    return test_data_with_rec


# ---------------------------------------------------------------------------
# Stage 4 — Reflect and rerank
# ---------------------------------------------------------------------------
def reflect_and_rerank(test_data_with_rec):
    """LLM rates each recommended movie; list is re-sorted by score."""
    full_K_list = list(K_list)
    if "rec_from_llm_0" in test_data_with_rec[0] and 0 not in full_K_list:
        full_K_list = [0] + full_K_list

    for K in full_K_list:
        print(f"-----Reflect and Rerank (K={K})-----")
        EXSTING, threads, results = {}, [], []

        for i, item in enumerate(tqdm(
            test_data_with_rec,
            total=len(test_data_with_rec),
            desc=f"reflect-and-rerank — K={K}",
        )):
            context = "\n".join([": ".join(rnd) for rnd in item['context_raw']])
            rec_list_raw = item[f"rec_list_raw_{K}"]
            rec_titles = ", ".join(f"{j+1}. {t}" for j, t in enumerate(rec_list_raw))
            input_text = {"context": context, "rec_titles": rec_titles}

            t = threading.Thread(
                target=get_response,
                args=(
                    i, input_text, prompt_reflect_rec_titles,
                    router, results, EXSTING,
                    cost_tracker, f"reflect_rerank_K{K}",
                ),
            )
            time.sleep(0.02)
            threads.append(t)
            t.start()

            if len(threads) == n_threads:
                for t in threads:
                    t.join()
                for res in results:
                    test_data_with_rec[res["index"]][f"reflect_rec_from_llm_{K}"] = res
                threads, results = [], []
                time.sleep(0)

        for t in threads:
            t.join()
        for res in results:
            test_data_with_rec[res["index"]][f"reflect_rec_from_llm_{K}"] = res

    for K in full_K_list:
        test_data_with_rec = [process_rec_reflect_raw(item, K) for item in test_data_with_rec]
        errors = [item[0] for item in test_data_with_rec if item[0]]
        test_data_with_rec = [item[1] for item in test_data_with_rec]
        print(f"  rerank parse errors for K={K}: {len(errors)}")

    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)
    save_file = os.path.join(save_dir, "test_with_reflect_and_rerank.pkl")
    with open(save_file, "wb") as f:
        pickle.dump(test_data_with_rec, f)
    print(f"Saved: {save_file}")

    return test_data_with_rec


# ---------------------------------------------------------------------------
# Stage 5 — Post-processing (ground truth construction)
# ---------------------------------------------------------------------------
def post_processing(test_data_with_rec):
    """
    Build per-item ground truth: response titles with non-negative attitude
    that were not already mentioned in the conversation context.
    """
    for item in test_data_with_rec:
        clean_resp_titles    = item["clean_resp_titles"]
        clean_resp_attitude  = item["clean_resp_attitude"]
        clean_context_titles = item["clean_context_titles"]

        groundtruth = [
            title
            for title, att in zip(clean_resp_titles, clean_resp_attitude)
            if att not in ("-2", "-1")
            and not any(title in ctx for ctx in clean_context_titles)
        ]
        item["groundtruth"] = groundtruth

    return [
        item for item in test_data_with_rec
        if item["old"]["is_user"] == 0 and item["groundtruth"]
    ]


# ---------------------------------------------------------------------------
# Stage 6 — Evaluation
# ---------------------------------------------------------------------------
def evaluate_no_rerank(test_data_with_rec_filtered, id2year):
    avg_metrics_filtered = {}
    metrics_filtered = {}

    for K in K_list:
        print(f"[No Rerank] K={K}")
        errors = set()
        results = {k: [] for k in k_list}

        for k in k_list:
            for i, item in enumerate(tqdm(
                test_data_with_rec_filtered,
                total=len(test_data_with_rec_filtered),
                desc=f"  eval top-{k}",
            )):
                try:
                    results[k].append(evaluate_direct_match(item, k, K, gt_field="groundtruth"))
                except Exception:
                    errors.add(i)

        recalls = {k: [r[0] for r in results[k]] for k in k_list}
        ndcgs   = {k: [r[1] for r in results[k]] for k in k_list}

        metrics_filtered[K] = (recalls, ndcgs)
        avg_r = {k: np.mean(recalls[k]) for k in k_list}
        avg_n = {k: np.mean(ndcgs[k]) for k in k_list}
        avg_metrics_filtered[K] = (avg_r, avg_n)

        print(f"  errors: {len(errors)}")
        print(f"  recall: {avg_r}")
        print(f"  ndcg:   {avg_n}\n")

    # Optional recency-sliced eval
    if recency_cutoff_year:
        print(f"[No Rerank — Recency >= {recency_cutoff_year}]")
        _run_recency_eval(test_data_with_rec_filtered, id2year, recency_cutoff_year,
                          tag=f"No Rerank (>={recency_cutoff_year})")

    # Optional cold-start eval
    cold_items = [
        item for item in test_data_with_rec_filtered
        if not any(
            iid
            for iids in item.get("clean_context_imdb_ids", [])
            for iid in iids
        )
    ]
    if cold_items:
        print(f"[No Rerank — Cold Start ({len(cold_items)} items)]")
        _run_cold_start_eval(cold_items, tag="No Rerank Cold Start")

    metrics["No Reflect and Rerank"] = metrics_filtered
    avg_metrics["No Reflect and Rerank"] = avg_metrics_filtered


def evaluate_with_rerank(test_data_with_rec_filtered, id2year):
    metrics_rr = {}
    avg_metrics_rr = {}

    for K in K_list:
        print(f"[With Rerank] K={K}")
        errors = set()
        results = {k: [] for k in k_list}

        for k in k_list:
            for i, item in enumerate(tqdm(
                test_data_with_rec_filtered,
                total=len(test_data_with_rec_filtered),
                desc=f"  eval top-{k}",
            )):
                try:
                    results[k].append(
                        evaluate_direct_match_reflect_rerank(item, k, K, gt_field="groundtruth")
                    )
                except Exception:
                    errors.add(i)

        recalls = {k: [r[0] for r in results[k]] for k in k_list}
        ndcgs   = {k: [r[1] for r in results[k]] for k in k_list}

        metrics_rr[K] = (recalls, ndcgs)
        avg_r = {k: np.mean(recalls[k]) for k in k_list}
        avg_n = {k: np.mean(ndcgs[k]) for k in k_list}
        avg_metrics_rr[K] = (avg_r, avg_n)

        print(f"  errors: {len(errors)}")
        print(f"  recall: {avg_r}")
        print(f"  ndcg:   {avg_n}\n")

    if recency_cutoff_year:
        print(f"[With Rerank — Recency >= {recency_cutoff_year}]")
        _run_recency_eval(test_data_with_rec_filtered, id2year, recency_cutoff_year,
                          tag=f"With Rerank (>={recency_cutoff_year})", reranked=True)

    metrics["With Reflect and Rerank"] = metrics_rr
    avg_metrics["With Reflect and Rerank"] = avg_metrics_rr


def _run_recency_eval(test_data, id2year, cutoff_year, tag, reranked=False):
    eval_fn = evaluate_direct_match_reflect_rerank if reranked else evaluate_direct_match
    for K in K_list:
        avg_r, avg_n = {}, {}
        for k in k_list:
            recalls, ndcgs = evaluate_recency_sliced(
                test_data, k, K, "groundtruth", cutoff_year, id2year
            )
            avg_r[k] = np.mean(recalls) if recalls else float("nan")
            avg_n[k] = np.mean(ndcgs) if ndcgs else float("nan")
        print(f"  K={K}  recall={avg_r}  ndcg={avg_n}")


def _run_cold_start_eval(cold_items, tag):
    for K in K_list:
        avg_r, avg_n = {}, {}
        for k in k_list:
            recalls, ndcgs = evaluate_cold_start(cold_items, k, K, "groundtruth")
            avg_r[k] = np.mean(recalls) if recalls else float("nan")
            avg_n[k] = np.mean(ndcgs) if ndcgs else float("nan")
        print(f"  K={K}  recall={avg_r}  ndcg={avg_n}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def simple_plot():
    num_methods = len(avg_metrics)
    fig, axs = plt.subplots(num_methods, 2, figsize=(10, 3 * num_methods),
                            facecolor='none', edgecolor='none')
    if num_methods == 1:
        axs = [axs]

    for method_idx, (method_name, results) in enumerate(avg_metrics.items()):
        recalls = {k: [] for k in k_list}
        ndcgs   = {k: [] for k in k_list}
        for _, (recall_dict, ndcg_dict) in results.items():
            for k in k_list:
                recalls[k].append(recall_dict[k])
                ndcgs[k].append(ndcg_dict[k])

        num_K = len(results)
        x = np.arange(len(k_list))
        width = 0.8 / num_K
        offsets = np.linspace(-0.4 + width / 2, 0.4 - width / 2, num_K)

        for ax, metric_vals, ylabel in [
            (axs[method_idx][0], recalls, "Recall"),
            (axs[method_idx][1], ndcgs,   "NDCG"),
        ]:
            for idx, k_setting in enumerate(results.keys()):
                ax.bar(x + offsets[idx], [metric_vals[k][idx] for k in k_list], width, label=k_setting)
            ax.set_xlabel("Top k")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} at different k — {method_name}")
            ax.set_xticks(x)
            ax.set_xticklabels(k_list)

    handles, labels = axs[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4,
               title="Retrieval K", bbox_to_anchor=(0.5, -0.1))
    plt.tight_layout()
    plt.subplots_adjust(bottom=0)

    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir, "result.jpg")
    fig.savefig(out, format='jpg', bbox_inches='tight', transparent=True, dpi=300)
    print(f"Plot saved: {out}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global router, cost_tracker

    # Initialise router and cost tracker
    router = LLMRouter(
        backend=backend,
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        bedrock_region=cfg['model'].get('bedrock_region', 'us-east-1'),
        local_base_url=cfg['model'].get('local_base_url', 'http://localhost:11434/v1'),
        local_api_key=cfg['model'].get('local_api_key', 'ollama'),
        ollama_host=cfg['model'].get('ollama_host', 'http://localhost:11434'),
    )
    cost_tracker = CostTracker(custom_pricing=cfg.get('custom_pricing', {}))

    # Stage 0 — load model assets
    (sim_mat, catalog_imdb_ids,
     imdb_id2row, imdb_id2col, col2imdb_id, id2name, id2year) = load_and_process_cf_model()

    # Stage 1 — load and pre-process data
    with open(from_pkl, "rb") as f:
        test_data = pickle.load(f)
    test_data_with_rec = pre_process(test_data, catalog_imdb_ids)
    print(f"Test items after pre-processing: {len(test_data_with_rec)}")

    # Stage 2 — context-aware retrieval + reflection
    context_aware_retrieval(
        test_data_with_rec, sim_mat, imdb_id2row, imdb_id2col, col2imdb_id, id2name, id2year
    )

    # Stage 3 — recommendations (zero-shot + retrieval-augmented)
    test_data_with_rec = recommend_zero_shot(test_data_with_rec)
    test_data_with_rec = recommend_with_retrieval(test_data_with_rec)

    # Stage 4 — reflect and rerank
    test_data_with_rec = reflect_and_rerank(test_data_with_rec)

    # Stage 5 — post-processing and evaluation
    test_data_with_rec_filtered = post_processing(test_data_with_rec)
    print(f"Items with valid ground truth: {len(test_data_with_rec_filtered)}")

    evaluate_no_rerank(test_data_with_rec_filtered, id2year)
    evaluate_with_rerank(test_data_with_rec_filtered, id2year)

    # Save cost log and print summary
    cost_tracker.save("results/cost_log.jsonl")
    cost_tracker.summary()

    simple_plot()


if __name__ == '__main__':
    main()
