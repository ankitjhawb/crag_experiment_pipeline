"""
Estimate total LLM input tokens for the CRAG pipeline on Reddit-v2.

Reports:
  - Before preprocessing: item count + total context tokens
  - After preprocessing:  item count + total context tokens
  - Per-stage estimated input tokens for the full pipeline
  - Grand total estimated input tokens
"""

import os
import pickle
import statistics
from copy import deepcopy

import numpy as np
import tiktoken

# ── Configuration (mirrors evaluate.py) ─────────────────────────────────────

dataset = "reddit"
version = "_with_titles"
data_root = f"data/{dataset}"
datafile = f"test_clean{version}"
from_pkl = f"{data_root}/{datafile}.pkl"

# Reddit-v2 large test set (set to None to use the default CIKM test above)
reddit_v2_large_pkl = "reddit_v2/large/test/test_clean_with_titles.pkl"

cf_model = "large_pop_adj_07sym"
cf_root = f"models/cf/{cf_model}"

K_list = list(range(5, 40, 5))          # 7 values: 5,10,...,35
AVG_TITLE_TOKENS = 4                    # typical movie title ≈ 3-5 tokens
REFLECTION_SURVIVE_RATE = 0.70          # ~70% of retrieved titles pass reflection
REC_LIST_SIZE = 20                      # LLM asked to produce 20 recs
tier = 30

# ── Prompt templates (verbatim from evaluate.py) ─────────────────────────────

prompt_reflect_titles = (
    "Pretend you are a movie recommender system.\n"
    "I will give you a conversation between a user and you (a recommender system), "
    "as well as some movies retrieved from our movie database based on the similarity with the movies mentioned by the user in the context."
    "You need to judge whether each retrieved movie is a good recommendation based on the context.\n"
    "Here is the conversation: {context}\n"
    "Here are retrieved movies: {retrieved_titles}.\n"
    "You need to reply with the judgement of each movie in a line, in the form of movie_name####judgment, "
    "where judgement is a binary number 0, 1. Judgment 0 means the movie is a bad recommendation, whereas judgment 1 means the movie is a good recommendation. "
    "System:"
)

prompt_with_retrieved_titles = (
    "Pretend you are a movie recommender system.\n"
    "I will give you a conversation between a user and you (a recommender system). "
    "Based on the conversation, you need to reply with 20 movie recommendations without extra sentences. "
    "List the standardized title of each movie on a separate line.\n"
    "Here is the conversation: {context}\n"
    "Based on movies mentioned in the conversation, here are some movies that are usually liked by other users: {retrieved_titles}.\n"
    "Use the above information at your discretion (i.e., do not confine your recommendation to the above movies). "
    "System:"
)

prompt_no_title = (
    "Pretend you are a movie recommender system.\n"
    "I will give you a conversation between a user and you (a recommender system). "
    "Based on the conversation, you need to reply with 20 recommendations without extra sentences. "
    "List the standardized title of each movie in each line.\n"
    "Here is the conversation: {context}\n"
    "System:"
)

prompt_reflect_rec_titles = (
    "Pretend you are a movie recommender system.\n"
    "I will give you a conversation between a user and you (a recommender system), "
    "as well as some movie candidates from our movie database. "
    "You need to rate each retrieved movie as recommendations into five levels based on the conversation: "
    "2 (great), 1 (good), 0 (normal), -1 (not good), -2 (bad).\n"
    "Here is the conversation: {context}\n"
    "Here are the movie candidates: {rec_titles}.\n"
    "You need to reply with the rating of each movie in a line, in the form of movie_name####rating, "
    "where rating should be an Integer, and 2 means great, 1 means good, 0 means normal, -1 means not good, and -2 means bad.\n"
    "System:"
)

# ── Helpers ──────────────────────────────────────────────────────────────────

enc = tiktoken.encoding_for_model("gpt-4o")

def count_tokens(text: str) -> int:
    return len(enc.encode(text))


def build_context_text(item) -> str:
    return "\n".join([": ".join(rnd) for rnd in item["context_raw"]])


def fake_title_list(n: int) -> str:
    """Simulate a numbered movie-title list of length n."""
    titles = [f"{i+1}. Example Movie Title" for i in range(n)]
    return ", ".join(titles)


def load_and_preprocess(pkl_path, apply_catalog_filter=True):
    """Load raw data + apply the same pre_process logic as evaluate.py."""
    print(f"  Loading {pkl_path} ...")
    with open(pkl_path, "rb") as f:
        raw_data = pickle.load(f)

    # Build catalog_imdb_ids (same logic as evaluate.py load_and_process_cf_model)
    row2imdb_id_pkl = os.path.join(cf_root, "imdb_ids.pickle")
    with open(row2imdb_id_pkl, "rb") as f:
        raw_row2imdb_id = pickle.load(f)
    raw_imdb_id_set = set(raw_row2imdb_id)

    resp_meta_pkl = os.path.join(f"{data_root}/entity2id_resp{version}.pkl")
    with open(resp_meta_pkl, "rb") as f:
        resp_table = pickle.load(f)
    catalog_imdb_ids = set(resp_table["imdb_id"]).intersection(raw_imdb_id_set)

    # pre_process filters
    filtered = [item for item in raw_data if item["old"]["is_user"] == 0]
    if apply_catalog_filter:
        filtered = [
            item for item in filtered
            if all(iid in catalog_imdb_ids for iid in item["clean_resp_imdb_ids"])
        ]
    seen = {}
    preprocessed = []
    for item in filtered:
        tid = item["turn_id"]
        if tid not in seen:
            seen[tid] = True
            preprocessed.append(item)

    return raw_data, preprocessed


# ── Main ─────────────────────────────────────────────────────────────────────

def estimate_for_dataset(label, pkl_path, apply_catalog_filter=True):
    raw_data, preprocessed = load_and_preprocess(pkl_path, apply_catalog_filter)

    # ── Before / After preprocessing token counts ────────────────────────────
    print("  Counting tokens (before preprocessing) ...")
    raw_context_tokens = [count_tokens(build_context_text(item)) for item in raw_data]
    print("  Counting tokens (after preprocessing) ...")
    pre_context_tokens = [count_tokens(build_context_text(item)) for item in preprocessed]

    total_raw_tokens = sum(raw_context_tokens)
    total_pre_tokens = sum(pre_context_tokens)

    print("\n" + "=" * 65)
    print(f"TOKEN ESTIMATION — {label}  (model: gpt-4o)")
    print("=" * 65)

    print(f"\n{'BEFORE preprocessing':>30}")
    print(f"  Items:              {len(raw_data):>10,}")
    print(f"  Total context tok:  {total_raw_tokens:>10,}")
    print(f"  Mean context tok:   {statistics.mean(raw_context_tokens):>10,.1f}")
    print(f"  Median context tok: {statistics.median(raw_context_tokens):>10,.1f}")
    print(f"  Max context tok:    {max(raw_context_tokens):>10,}")

    print(f"\n{'AFTER preprocessing':>30}")
    print(f"  Items:              {len(preprocessed):>10,}")
    print(f"  Total context tok:  {total_pre_tokens:>10,}")
    print(f"  Mean context tok:   {statistics.mean(pre_context_tokens):>10,.1f}")
    print(f"  Median context tok: {statistics.median(pre_context_tokens):>10,.1f}")
    print(f"  Max context tok:    {max(pre_context_tokens):>10,}")

    # ── Per-stage pipeline token estimation ──────────────────────────────────
    N = len(preprocessed)

    print(f"\n  Estimating pipeline tokens for {N:,} items ...")

    # --- Stage 1: context-aware retrieval reflection --------------------------
    stage1_total = 0
    for K in K_list:
        titles_placeholder = fake_title_list(K)
        for item in preprocessed:
            ctx = build_context_text(item)
            prompt = prompt_reflect_titles.format(
                context=ctx, retrieved_titles=titles_placeholder
            )
            stage1_total += count_tokens(prompt)

    # --- Stage 2: zero-shot recommendation ------------------------------------
    stage2_total = 0
    for item in preprocessed:
        ctx = build_context_text(item)
        prompt = prompt_no_title.format(context=ctx)
        stage2_total += count_tokens(prompt)

    # --- Stage 3: CF-augmented recommendation ---------------------------------
    stage3_total = 0
    for K in K_list:
        surviving = max(1, int(K * REFLECTION_SURVIVE_RATE))
        titles_placeholder = fake_title_list(surviving)
        for item in preprocessed:
            ctx = build_context_text(item)
            prompt = prompt_with_retrieved_titles.format(
                context=ctx, retrieved_titles=titles_placeholder
            )
            stage3_total += count_tokens(prompt)

    # --- Stage 4: reflect and rerank ------------------------------------------
    rerank_K_list = [0] + K_list
    rec_placeholder = fake_title_list(REC_LIST_SIZE)
    stage4_total = 0
    for _ in rerank_K_list:
        for item in preprocessed:
            ctx = build_context_text(item)
            prompt = prompt_reflect_rec_titles.format(
                context=ctx, rec_titles=rec_placeholder
            )
            stage4_total += count_tokens(prompt)

    grand_total = stage1_total + stage2_total + stage3_total + stage4_total

    # ── Report ───────────────────────────────────────────────────────────────
    print("\n" + "-" * 65)
    print("ESTIMATED INPUT TOKENS BY PIPELINE STAGE  (post-preprocess data)")
    print("-" * 65)

    api_calls_s1 = N * len(K_list)
    api_calls_s2 = N
    api_calls_s3 = N * len(K_list)
    api_calls_s4 = N * len(rerank_K_list)
    total_api_calls = api_calls_s1 + api_calls_s2 + api_calls_s3 + api_calls_s4

    rows = [
        ("1. Retrieval reflection",  api_calls_s1, stage1_total),
        ("2. Zero-shot rec",         api_calls_s2, stage2_total),
        ("3. CF-augmented rec",      api_calls_s3, stage3_total),
        ("4. Reflect & rerank",      api_calls_s4, stage4_total),
    ]

    print(f"\n  {'Stage':<28} {'API calls':>12} {'Input tokens':>14}")
    print(f"  {'-'*28} {'-'*12} {'-'*14}")
    for label_row, calls, tokens in rows:
        print(f"  {label_row:<28} {calls:>12,} {tokens:>14,}")
    print(f"  {'-'*28} {'-'*12} {'-'*14}")
    print(f"  {'TOTAL':<28} {total_api_calls:>12,} {grand_total:>14,}")

    print(f"\n  Grand total ≈ {grand_total/1e6:.2f} M input tokens")
    print("=" * 65)


def main():
    # 1) Original CIKM test set (what evaluate.py uses by default)
    estimate_for_dataset(
        label="CIKM test set",
        pkl_path=from_pkl,
        apply_catalog_filter=True,
    )

    # 2) Reddit-v2 large test set
    if reddit_v2_large_pkl and os.path.exists(reddit_v2_large_pkl):
        print("\n\n")
        estimate_for_dataset(
            label="Reddit-v2 LARGE test set",
            pkl_path=reddit_v2_large_pkl,
            apply_catalog_filter=True,
        )


if __name__ == "__main__":
    main()
