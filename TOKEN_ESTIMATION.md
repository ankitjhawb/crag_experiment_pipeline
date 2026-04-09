# CRAG Pipeline — Token Estimation Report

This document describes how input token counts were estimated for running the
full CRAG (Collaborative Retrieval for LLM-based Conversational Recommender
Systems) pipeline on the Reddit-v2 dataset, and presents the results for both
the CIKM test subset and the Reddit-v2 Large test split.

---

## 1. Tokenizer

All token counts use **tiktoken** with the `o200k_base` encoding, which is the
tokenizer for **GPT-4o** — the model used throughout the CRAG pipeline.

---

## 2. Datasets

The Reddit-v2 dataset contains conversational movie-recommendation threads
scraped from Reddit, split into three subdatasets: **large**, **small**, and
**CIKM**.

| Dataset | Source file | Raw items |
|---|---|---|
| CIKM test set | `data/reddit/test_clean_with_titles.pkl` | 5,465 |
| Reddit-v2 Large test set | `reddit_v2/large/test/test_clean_with_titles.pkl` | 33,787 |

Each item contains a multi-turn conversation (`context_raw`), movie entities
extracted from the context and response, and associated metadata (IMDB IDs,
user attitudes, etc.).

---

## 3. Preprocessing

The `pre_process()` function in `evaluate.py` applies three filters
sequentially:

1. **System-turn filter** — keep only items where `is_user == 0` (the
   recommender's turn, not the user's turn).
2. **Catalog filter** — keep only items where every ground-truth response movie
   (`clean_resp_imdb_ids`) exists in the EASE collaborative-filtering model's
   catalog. The catalog is the intersection of the response entity table
   (`entity2id_resp_with_titles.pkl`) and the EASE model's IMDB ID list
   (`imdb_ids.pickle`).
3. **Deduplication** — keep only the first occurrence of each unique `turn_id`.

### Token counts before and after preprocessing

#### CIKM Test Set

|  | Items | Total context tokens | Mean | Median | Max |
|---|---:|---:|---:|---:|---:|
| Before preprocessing | 5,465 | 604,608 | 110.6 | 84 | 2,257 |
| After preprocessing | 5,073 | 554,232 | 109.3 | 84 | 2,257 |

Preprocessing removes 392 items (7.2%) and ~50K context tokens.

#### Reddit-v2 Large Test Set

|  | Items | Total context tokens | Mean | Median | Max |
|---|---:|---:|---:|---:|---:|
| Before preprocessing | 33,787 | 3,850,863 | 114.0 | 89 | 4,250 |
| After preprocessing | 22,068 | 2,512,388 | 113.8 | 89 | 4,250 |

Preprocessing removes 11,719 items (34.7%) and ~1.34M context tokens. The
heavier drop is because the Large split contains many movies outside the EASE
model's catalog.

---

## 4. Pipeline Stages and How Tokens Were Calculated

The CRAG pipeline makes **four stages** of GPT-4o API calls. Each stage uses a
different prompt template from `evaluate.py`. For every API call, the **input
token count** is the number of tokens in the fully-rendered prompt (template +
conversation context + any movie-title lists).

### Stage 1: Context-Aware Retrieval Reflection

- **Prompt template:** `prompt_reflect_titles`
- **What it does:** For each item, the collaborative filtering model retrieves
  the top-K most similar movies. The LLM is then asked to judge each retrieved
  movie as relevant (1) or irrelevant (0) to the conversation.
- **API calls per item:** 7 (one for each K in {5, 10, 15, 20, 25, 30, 35})
- **Token calculation:** For each (item, K) pair, the prompt is constructed as:
  ```
  prompt_reflect_titles.format(
      context=<conversation text>,
      retrieved_titles="1. <title>, 2. <title>, ..., K. <title>"
  )
  ```
  The conversation text is exact (tokenized from the item's `context_raw`).
  Retrieved titles are simulated as `"1. Example Movie Title, 2. Example Movie
  Title, ..."` with K entries, since the actual CF retrieval results are not
  available without loading the 7.1 GB similarity matrix. Typical movie titles
  are 3–5 tokens, so the placeholder is representative.

### Stage 2: Zero-Shot Recommendation (Baseline)

- **Prompt template:** `prompt_no_title`
- **What it does:** The LLM receives only the conversation context and is asked
  to produce 20 movie recommendations from its own knowledge.
- **API calls per item:** 1
- **Token calculation:** This stage is **exactly computed** — no estimation is
  needed because the prompt depends only on the conversation text:
  ```
  prompt_no_title.format(context=<conversation text>)
  ```

### Stage 3: CF-Augmented Recommendation

- **Prompt template:** `prompt_with_retrieved_titles`
- **What it does:** The LLM receives the conversation context plus the
  reflection-filtered retrieved titles from Stage 1, and is asked to produce 20
  movie recommendations considering those suggestions.
- **API calls per item:** 7 (one for each K in {5, 10, 15, 20, 25, 30, 35})
- **Token calculation:** After Stage 1's binary reflection, approximately 70%
  of the K retrieved titles survive (based on the nature of the 0/1 filtering).
  For each (item, K) pair:
  ```
  surviving = floor(K * 0.70)
  prompt_with_retrieved_titles.format(
      context=<conversation text>,
      retrieved_titles="1. <title>, ..., <surviving>. <title>"
  )
  ```
  The 70% survival rate is a conservative estimate; actual rates may vary per
  conversation.

### Stage 4: Reflect and Rerank

- **Prompt template:** `prompt_reflect_rec_titles`
- **What it does:** The LLM receives the conversation context plus the final
  recommendation list (from Stage 2 or Stage 3) and rates each movie on a
  5-point scale. The list is then re-sorted by these ratings.
- **API calls per item:** 8 (K=0 for zero-shot results + one for each K in
  {5, 10, 15, 20, 25, 30, 35})
- **Token calculation:** The recommendation list is always 20 movies (the LLM
  is instructed to produce exactly 20). For each (item, K) pair:
  ```
  prompt_reflect_rec_titles.format(
      context=<conversation text>,
      rec_titles="1. <title>, 2. <title>, ..., 20. <title>"
  )
  ```

### Summary of estimation approach

| Component | Method |
|---|---|
| Prompt template text | Exact (tokenized directly) |
| Conversation context | Exact (tokenized from each item's `context_raw`) |
| Retrieved titles (Stages 1, 3) | Simulated with representative placeholder titles |
| Recommendation list (Stage 4) | Simulated with 20 placeholder titles |
| Reflection survival rate (Stage 3) | Estimated at 70% |

---

## 5. Results

### CIKM Test Set (5,073 items after preprocessing)

| Stage | API Calls | Estimated Input Tokens |
|---|---:|---:|
| 1. Retrieval reflection | 35,511 | 13,796,566 |
| 2. Zero-shot recommendation | 5,073 | 870,097 |
| 3. CF-augmented recommendation | 35,511 | 11,062,219 |
| 4. Reflect and rerank | 40,584 | 16,295,096 |
| **Total** | **116,679** | **42,023,978 (~42.0 M)** |

### Reddit-v2 Large Test Set (22,068 items after preprocessing)

| Stage | API Calls | Estimated Input Tokens |
|---|---:|---:|
| 1. Retrieval reflection | 154,476 | 60,727,597 |
| 2. Zero-shot recommendation | 22,068 | 3,886,615 |
| 3. CF-augmented recommendation | 154,476 | 48,832,945 |
| 4. Reflect and rerank | 176,544 | 71,698,040 |
| **Total** | **507,564** | **185,145,197 (~185.1 M)** |

### Comparison

| Metric | CIKM | Large | Ratio |
|---|---:|---:|---:|
| Items (post-preprocess) | 5,073 | 22,068 | 4.35x |
| Total API calls | 116,679 | 507,564 | 4.35x |
| Total input tokens | 42.0 M | 185.1 M | 4.41x |
| Tokens per API call (avg) | 360 | 365 | ~1.0x |

The per-call token cost is nearly identical across both datasets (~360–365
tokens/call), confirming that the total cost scales linearly with the number of
items.

---

## 6. Reproducing These Numbers

Run the estimation script from the repository root:

```bash
pip install tiktoken
python estimate_tokens.py
```

The script loads both datasets, applies preprocessing, constructs prompts for
each stage, tokenizes them with tiktoken, and prints the full breakdown.
