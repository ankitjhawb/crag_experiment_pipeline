"""
Convert KuaiRec to CRAG-compatible schema.

KuaiRec (https://kuairec.com/) is a fully-observed video recommendation
dataset from Kuaishou.  This script converts it into the same pickle format
that evaluate.py expects for Reddit-v2:

    List[dict] where each dict is one dialogue "turn" with the following fields
    used by the CRAG pipeline:

        old                     — legacy compat wrapper
          .is_user              — 0 = system recommendation turn
        turn_id                 — unique turn identifier
        context_raw             — [["USER", text], ["SYSTEM", text], ...]
        clean_context_imdb_ids  — per-turn list of item IDs mentioned in context
        clean_context_titles    — per-turn list of item titles
        clean_context_attitudes — per-turn list of attitude strings ("0"/"1"/"2"/"-1"/"-2")
        clean_resp_imdb_ids     — item IDs actually recommended (ground truth)
        clean_resp_titles       — titles of those recommendations
        clean_resp_attitude     — attitude per recommendation (always "1" here)

KuaiRec raw files expected at data/kuairec/:
    big_matrix.csv          — interaction matrix (user_id, video_id, watch_ratio, ...)
    small_matrix.csv        — denser subset used for test
    item_categories.csv     — video metadata (video_id, feat, ...)
    social_network.csv      — optional follow graph

Usage:
    python scripts/convert_kuairec.py \
        --raw_dir  data/kuairec/ \
        --out_dir  data/kuairec_crag/ \
        --test_ratio   0.1 \
        --cutoff_date  2021-06-01 \
        --min_interactions 5

Output (in out_dir/):
    train_clean_with_titles.pkl
    val_clean_with_titles.pkl
    test_clean_with_titles.pkl
    entity2id_with_titles.pkl        (context-item id<->title table)
    entity2id_resp_with_titles.pkl   (candidate-item id<->title table)
    entity2id.json                   (legacy name->id mapping)
    schema_validation_report.txt
"""

import os
import json
import pickle
import argparse
import hashlib
import datetime
from collections import defaultdict

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# watch_ratio threshold above which an interaction is treated as "positive"
POSITIVE_WATCH_RATIO = 0.5
# Minimum number of positive interactions a user must have to be included
MIN_USER_INTERACTIONS = 5
# Context window: how many historical interactions to include in the prompt
CONTEXT_WINDOW = 5
# Attitude mapping based on watch_ratio buckets
def _attitude(watch_ratio: float) -> str:
    if watch_ratio >= 1.0:
        return "2"
    if watch_ratio >= POSITIVE_WATCH_RATIO:
        return "1"
    if watch_ratio >= 0.2:
        return "0"
    if watch_ratio >= 0.0:
        return "-1"
    return "-2"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _stable_id(prefix: str, raw_id) -> str:
    """Produce a stable pseudo-IMDB-style ID from a KuaiRec video_id."""
    h = hashlib.md5(str(raw_id).encode()).hexdigest()[:7]
    return f"kv{h}"


def _build_title(video_id, category_map: dict) -> str:
    """Construct a human-readable title string for a video."""
    cats = category_map.get(str(video_id), [])
    if cats:
        return f"Video {video_id} [{', '.join(str(c) for c in cats[:3])}]"
    return f"Video {video_id}"


def _validate_schema(records: list, split_name: str, report_lines: list):
    """Run basic schema checks; append findings to report_lines."""
    required_fields = [
        "old", "turn_id", "context_raw",
        "clean_context_imdb_ids", "clean_context_titles", "clean_context_attitudes",
        "clean_resp_imdb_ids", "clean_resp_titles", "clean_resp_attitude",
    ]
    errors = 0
    for i, r in enumerate(records):
        for f in required_fields:
            if f not in r:
                report_lines.append(f"[{split_name}] record {i} missing field: {f}")
                errors += 1
        if r.get("old", {}).get("is_user") not in (0, 1):
            report_lines.append(f"[{split_name}] record {i}: unexpected is_user value")
            errors += 1
    report_lines.append(
        f"[{split_name}] {len(records)} records, {errors} schema errors."
    )


def _leakage_check(train_ids: set, test_ids: set, report_lines: list):
    """Check for temporal leakage between train and test user sets."""
    overlap = train_ids & test_ids
    report_lines.append(
        f"Leakage check: {len(overlap)} users appear in both train and test "
        f"({'FAIL — leakage detected' if overlap else 'PASS'})."
    )


# ---------------------------------------------------------------------------
# Core conversion
# ---------------------------------------------------------------------------
def build_records(
    interactions_df: pd.DataFrame,
    category_map: dict,
    context_window: int = CONTEXT_WINDOW,
) -> list:
    """
    For each user, sort interactions by timestamp, then slide a context window:
        context  = last `context_window` positive interactions
        response = next positive interaction (the recommendation target)

    Returns one record per (user, response_item) pair.
    """
    records = []
    interactions_df = interactions_df.sort_values(["user_id", "timestamp"])

    for user_id, group in interactions_df.groupby("user_id"):
        rows = group.to_dict("records")
        # Keep only interactions with watch_ratio data
        rows = [r for r in rows if not pd.isna(r.get("watch_ratio", float("nan")))]
        if len(rows) < 2:
            continue

        for i in range(1, len(rows)):
            resp_row = rows[i]
            ctx_rows = rows[max(0, i - context_window): i]

            resp_vid  = str(resp_row["video_id"])
            resp_id   = _stable_id("kv", resp_vid)
            resp_title = _build_title(resp_vid, category_map)
            resp_att   = _attitude(resp_row.get("watch_ratio", 1.0))

            # Build context turns
            context_raw = []
            ctx_ids, ctx_titles, ctx_atts = [], [], []
            for ctx_row in ctx_rows:
                cid    = _stable_id("kv", str(ctx_row["video_id"]))
                ctitle = _build_title(str(ctx_row["video_id"]), category_map)
                catt   = _attitude(ctx_row.get("watch_ratio", 1.0))
                ctx_ids.append(cid)
                ctx_titles.append(ctitle)
                ctx_atts.append(catt)

            # Format as a single synthetic dialogue turn
            if ctx_titles:
                user_text = (
                    "I have watched and enjoyed: "
                    + ", ".join(ctx_titles)
                    + ". What should I watch next?"
                )
            else:
                user_text = "What should I watch?"

            context_raw = [["USER", user_text]]

            turn_id = f"kuairec_{user_id}_{i}"

            record = {
                "old": {
                    "is_user": 0,
                    "context": [user_text],
                    "resp": resp_title,
                    "rec": [resp_id],
                    "entity": [resp_id],
                    "prev_entity": ctx_ids,
                    "dialog_id": f"kuairec_{user_id}",
                    "turn_id": turn_id,
                    "entity_name": [resp_title],
                    "input": f"\nUser: {user_text}\nSystem: ",
                },
                "turn_id": turn_id,
                "conv_id": f"kuairec_{user_id}",
                "utc_time": int(resp_row.get("timestamp", 0)),
                "raw": ["SYSTEM", resp_title],
                "context_raw": context_raw,
                # Context: one sub-list per turn (here, all context in one synthetic turn)
                "clean_context_imdb_ids":  [ctx_ids],
                "clean_context_titles":    [ctx_titles],
                "clean_context_attitudes": [ctx_atts],
                # Response (ground truth recommendation)
                "clean_resp_imdb_ids":   [resp_id],
                "clean_resp_titles":     [resp_title],
                "clean_resp_attitude":   [resp_att],
                # titles_in_context_from_LLM placeholder (not pre-computed)
                "titles_in_context_from_LLM": [],
            }
            records.append(record)

    return records


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Convert KuaiRec to CRAG format")
    parser.add_argument("--raw_dir",  default="data/kuairec/",
                        help="Directory containing raw KuaiRec CSV files")
    parser.add_argument("--out_dir",  default="data/kuairec_crag/",
                        help="Output directory for CRAG-compatible pickles")
    parser.add_argument("--test_ratio",   type=float, default=0.1,
                        help="Fraction of users to hold out for test")
    parser.add_argument("--val_ratio",    type=float, default=0.05,
                        help="Fraction of users to hold out for validation")
    parser.add_argument("--cutoff_date",  default=None,
                        help="Temporal cutoff ISO date (YYYY-MM-DD). "
                             "Interactions before this date go to train; "
                             "after go to test/val.  Overrides ratio splits.")
    parser.add_argument("--min_interactions", type=int, default=MIN_USER_INTERACTIONS,
                        help="Minimum positive interactions per user")
    parser.add_argument("--context_window",   type=int, default=CONTEXT_WINDOW,
                        help="Number of past interactions to include as context")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    report_lines = [f"KuaiRec → CRAG conversion report  [{datetime.datetime.now()}]", ""]

    # ------------------------------------------------------------------
    # Load raw data
    # ------------------------------------------------------------------
    print("Loading KuaiRec raw files...")

    # Prefer small_matrix (denser) for the interaction data used in evaluation;
    # big_matrix used if small is unavailable.
    small_path = os.path.join(args.raw_dir, "small_matrix.csv")
    big_path   = os.path.join(args.raw_dir, "big_matrix.csv")
    if os.path.exists(small_path):
        interactions = pd.read_csv(small_path)
        report_lines.append(f"Loaded small_matrix.csv ({len(interactions)} rows)")
    elif os.path.exists(big_path):
        interactions = pd.read_csv(big_path)
        report_lines.append(f"Loaded big_matrix.csv ({len(interactions)} rows)")
    else:
        raise FileNotFoundError(
            f"Neither small_matrix.csv nor big_matrix.csv found in {args.raw_dir}"
        )

    # Standardise column names
    interactions.columns = [c.lower().strip() for c in interactions.columns]
    required_cols = {"user_id", "video_id"}
    missing = required_cols - set(interactions.columns)
    if missing:
        raise ValueError(f"Missing required columns in interaction file: {missing}")

    # Ensure timestamp column; use row index as proxy if absent
    if "timestamp" not in interactions.columns:
        interactions["timestamp"] = np.arange(len(interactions))
        report_lines.append("WARNING: No timestamp column found; using row order as proxy.")

    # watch_ratio: fraction of video watched (0-1+); use as implicit positive signal
    if "watch_ratio" not in interactions.columns:
        interactions["watch_ratio"] = 1.0
        report_lines.append("WARNING: No watch_ratio column; treating all interactions as positive.")

    # ------------------------------------------------------------------
    # Load item category metadata
    # ------------------------------------------------------------------
    cat_path = os.path.join(args.raw_dir, "item_categories.csv")
    category_map: dict = {}
    if os.path.exists(cat_path):
        cat_df = pd.read_csv(cat_path)
        cat_df.columns = [c.lower().strip() for c in cat_df.columns]
        feat_col = next((c for c in cat_df.columns if "feat" in c or "cat" in c), None)
        if feat_col:
            for _, row in cat_df.iterrows():
                vid = str(row.get("video_id", row.iloc[0]))
                raw = row.get(feat_col, "")
                # Categories may be stored as JSON arrays or comma-separated strings
                try:
                    cats = json.loads(raw) if isinstance(raw, str) and raw.startswith("[") else [raw]
                except Exception:
                    cats = [str(raw)]
                category_map[vid] = cats
        report_lines.append(f"Loaded item_categories.csv ({len(category_map)} items)")
    else:
        report_lines.append("WARNING: item_categories.csv not found; using generic titles.")

    # ------------------------------------------------------------------
    # Filter low-activity users
    # ------------------------------------------------------------------
    positive = interactions[interactions["watch_ratio"] >= POSITIVE_WATCH_RATIO]
    user_counts = positive.groupby("user_id").size()
    active_users = set(user_counts[user_counts >= args.min_interactions].index)
    interactions = interactions[interactions["user_id"].isin(active_users)]
    report_lines.append(
        f"After filtering (min_interactions={args.min_interactions}): "
        f"{len(active_users)} users, {len(interactions)} interactions."
    )

    # ------------------------------------------------------------------
    # Temporal or random split
    # ------------------------------------------------------------------
    if args.cutoff_date:
        cutoff_ts = datetime.datetime.fromisoformat(args.cutoff_date).timestamp()
        train_df = interactions[interactions["timestamp"] <  cutoff_ts]
        test_df  = interactions[interactions["timestamp"] >= cutoff_ts]
        # Further split test into val + test by user
        test_users = list(test_df["user_id"].unique())
        rng.shuffle(test_users)
        n_val   = max(1, int(len(test_users) * args.val_ratio / (args.val_ratio + args.test_ratio)))
        val_users  = set(test_users[:n_val])
        test_users_set = set(test_users[n_val:])
        val_df  = test_df[test_df["user_id"].isin(val_users)]
        test_df = test_df[test_df["user_id"].isin(test_users_set)]
        report_lines.append(
            f"Temporal split at {args.cutoff_date}: "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)} interactions."
        )
        _leakage_check(
            set(train_df["user_id"].unique()),
            set(test_df["user_id"].unique()),
            report_lines,
        )
    else:
        all_users = list(active_users)
        rng.shuffle(all_users)
        n_test = max(1, int(len(all_users) * args.test_ratio))
        n_val  = max(1, int(len(all_users) * args.val_ratio))
        test_user_set  = set(all_users[:n_test])
        val_user_set   = set(all_users[n_test: n_test + n_val])
        train_user_set = set(all_users[n_test + n_val:])
        train_df = interactions[interactions["user_id"].isin(train_user_set)]
        val_df   = interactions[interactions["user_id"].isin(val_user_set)]
        test_df  = interactions[interactions["user_id"].isin(test_user_set)]
        report_lines.append(
            f"Random split (seed={args.seed}): "
            f"train={len(train_user_set)}, val={len(val_user_set)}, test={len(test_user_set)} users."
        )
        _leakage_check(train_user_set, test_user_set, report_lines)

    # ------------------------------------------------------------------
    # Build CRAG records for each split
    # ------------------------------------------------------------------
    splits = {"train": train_df, "val": val_df, "test": test_df}
    all_records = {}
    for split_name, split_df in splits.items():
        print(f"Building {split_name} records...")
        records = build_records(split_df, category_map, context_window=args.context_window)
        _validate_schema(records, split_name, report_lines)
        all_records[split_name] = records
        print(f"  {split_name}: {len(records)} records")

    # ------------------------------------------------------------------
    # Build entity ID tables (required by CRAG's load_and_process_cf_model)
    # ------------------------------------------------------------------
    # Collect all unique item IDs and titles from context (query side)
    ctx_items: dict = {}   # stable_id -> title
    resp_items: dict = {}  # stable_id -> title

    for records in all_records.values():
        for r in records:
            for iids, titles in zip(r["clean_context_imdb_ids"], r["clean_context_titles"]):
                for iid, title in zip(iids, titles):
                    ctx_items[iid] = title
            for iid, title in zip(r["clean_resp_imdb_ids"], r["clean_resp_titles"]):
                resp_items[iid] = title

    entity2id_ctx  = pd.DataFrame(
        [{"title": t, "imdb_id": i} for i, t in ctx_items.items()]
    )
    entity2id_resp = pd.DataFrame(
        [{"title": t, "imdb_id": i} for i, t in resp_items.items()]
    )
    entity2id_json = {t: i for i, t in {**ctx_items, **resp_items}.items()}

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    for split_name, records in all_records.items():
        out_path = os.path.join(args.out_dir, f"{split_name}_clean_with_titles.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(records, f)
        print(f"Saved: {out_path}")

    ctx_pkl  = os.path.join(args.out_dir, "entity2id_with_titles.pkl")
    resp_pkl = os.path.join(args.out_dir, "entity2id_resp_with_titles.pkl")
    json_out = os.path.join(args.out_dir, "entity2id.json")

    with open(ctx_pkl,  "wb") as f: pickle.dump(entity2id_ctx, f)
    with open(resp_pkl, "wb") as f: pickle.dump(entity2id_resp, f)
    with open(json_out, "w")  as f: json.dump(entity2id_json, f, indent=2)
    print(f"Saved entity tables: {ctx_pkl}, {resp_pkl}, {json_out}")

    # Save validation report
    report_path = os.path.join(args.out_dir, "schema_validation_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    print(f"Validation report: {report_path}")

    # Print final summary
    print("\n=== Conversion Summary ===")
    for line in report_lines:
        print(line)


if __name__ == "__main__":
    main()
