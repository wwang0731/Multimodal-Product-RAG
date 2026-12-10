"""Evaluation adapter for the 113-question QA evaluation standard.

Wraps a `MultimodalRAG` instance (from rag.py) into the evaluation contract:

    answer_question(question_dict) -> {"retrieved_ids": [...10 uniq_ids...],
                                       "answer_text": str,
                                       "returned_image_path": str | None}

Plus the required run_evaluation, compute_metrics, metrics_by_type.

Strictly observes the eval standard:
- Only reads id / type / question / input_image_path from the question dict.
- Always returns exactly 10 retrieved_ids.
- Forces a refusal answer when top-1 retrieval similarity falls below a threshold
  (defends against the LLM confidently answering about out-of-catalog products).
- LLM temperature set to 0 for reproducibility.
- DOES NOT tune anything against the eval set itself.
"""
from __future__ import annotations
import json
import os
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "app"))
from rag import MultimodalRAG  # noqa: E402  (app/rag.py)


# ====================================================================
# Standard fixed bits — copied verbatim from the evaluation standard.
# Do NOT modify these (the standard explicitly forbids it).
# ====================================================================
REFUSAL_MARKERS = [
    "not in", "don't have", "do not have", "cannot find", "can't find",
    "no information", "not available", "not include", "doesn't include",
    "not in this catalog", "not in the catalog", "not in the dataset",
    "not in our catalog", "unable to", "cannot identify", "can't identify",
    "i don't see", "i do not see"
]


def recall_at_k(retrieved_ids, gold_ids, k):
    return int(any(g in set(retrieved_ids[:k]) for g in gold_ids))


def fact_recall(answer_text, key_facts):
    if not key_facts:
        return 0.0
    a = answer_text.lower()
    return sum(1 for f in key_facts if str(f).lower() in a) / len(key_facts)


def is_refusal(answer_text):
    a = answer_text.lower()
    return any(m in a for m in REFUSAL_MARKERS)


def image_match(returned_path, gold_path):
    if returned_path is None:
        return 0
    return int(returned_path.endswith(gold_path) or gold_path.endswith(returned_path))


# ====================================================================
# ID mapping — solves the uniq_id / product_idx / embedding_row tangle.
# ====================================================================
class IDMapper:
    """Bidirectional ID mapping. Single source of truth for the adapter."""

    def __init__(self, meta_df: pd.DataFrame):
        if "uniq_id" not in meta_df.columns or "product_idx" not in meta_df.columns:
            raise ValueError("meta_df must have uniq_id and product_idx columns")
        # uniq_id  -> embedding_row (i.e. iloc index in meta)
        self.uniq_to_emb = {str(u): int(i) for i, u in enumerate(meta_df["uniq_id"].tolist())}
        # uniq_id -> product_idx (used to build image filename)
        self.uniq_to_pidx = {str(u): int(p) for u, p in zip(meta_df["uniq_id"], meta_df["product_idx"])}
        # embedding_row -> uniq_id (reverse for output)
        self.emb_to_uniq = [str(u) for u in meta_df["uniq_id"].tolist()]

    def uniq_to_image_path(self, uniq_id: str, images_dir: str) -> Optional[str]:
        if uniq_id not in self.uniq_to_pidx:
            return None
        pidx = self.uniq_to_pidx[uniq_id]
        return os.path.join(images_dir, f"{pidx:05d}.jpg")


# ====================================================================
# Allowed-field guard — defensive against accidentally reading gold fields.
# ====================================================================
ALLOWED_INPUT_FIELDS = {"id", "type", "question", "input_image_path"}


def _safe_question_view(q: dict) -> dict:
    """Return a copy of `q` containing ONLY the fields answer_question is allowed to use.
    Per Rule 4 of the eval standard."""
    return {k: q.get(k) for k in ALLOWED_INPUT_FIELDS}


# ====================================================================
# The adapter
# ====================================================================
class EvalAdapter:
    """Wraps a MultimodalRAG so it satisfies the evaluation contract."""

    # IMPORTANT: this text must contain at least one of the REFUSAL_MARKERS substrings
    # ("cannot find", "not include", "do not have", "not in the dataset", etc.)
    # otherwise the eval's is_refusal() returns False for our overrides.
    DEFAULT_REFUSAL_TEXT = (
        "I cannot find this product in our catalog. The Amazon Product Dataset 2020 "
        "does not include it, so I do not have reliable specifications to share. "
        "This item is not in the dataset; I'd recommend searching the manufacturer's "
        "website or a major retailer for current details."
    )

    def __init__(
        self,
        rag: MultimodalRAG,
        images_dir: str,
        refusal_sim_threshold: float = 0.22,
        k: int = 10,                      # retrieval depth (== output contract length)
        k_llm_context: int = 5,           # only feed top-N retrieved products to the LLM
        ctx_max_chars_each: int = 600,    # truncate each product's generation_context
        comparison_strategy: str = "few_shot",
        image_strategy: str = "few_shot",   # was "multi_shot" — switched to few_shot to save tokens
        default_strategy: str = "few_shot",
        temperature: float = 0.0,
        max_tokens: int = 300,             # was 400 — tighter cap, still enough for 2-5 sentence answers
    ):
        self.rag = rag
        self.images_dir = images_dir
        self.mapper = IDMapper(rag.meta)
        self.refusal_threshold = refusal_sim_threshold
        self.k = k
        self.k_llm_context = k_llm_context
        self.ctx_max_chars_each = ctx_max_chars_each
        self.strategy_for_type = {
            "image_identification": image_strategy,
            "image_attribute":      image_strategy,
            "image_usage":          image_strategy,
            "text_comparison":      comparison_strategy,
        }
        self.default_strategy = default_strategy
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _pad_to_ten(self, retrieved_uniq_ids):
        """Pad to length 10 with the lowest-indexed not-yet-included uniq_ids."""
        out = list(retrieved_uniq_ids)
        if len(out) >= 10:
            return out[:10]
        used = set(out)
        for uid in self.mapper.emb_to_uniq:
            if uid not in used:
                out.append(uid); used.add(uid)
                if len(out) == 10:
                    break
        return out

    def answer_question(self, question: dict) -> dict:
        """The contract function from the eval standard."""
        # Honor Rule 4 by reading only allowed fields.
        q = _safe_question_view(question)
        qtype = q["type"]
        qtext = q["question"]
        in_img_path = q.get("input_image_path")

        # ---- load input image, if any ----
        query_image = None
        if in_img_path:
            uid = os.path.basename(in_img_path).replace(".jpg", "")
            local_path = self.mapper.uniq_to_image_path(uid, self.images_dir)
            if local_path and os.path.exists(local_path):
                try:
                    query_image = Image.open(local_path).convert("RGB")
                except Exception:
                    query_image = None

        # ---- pick prompt strategy by question type ----
        strategy = self.strategy_for_type.get(qtype, self.default_strategy)

        # ---- run retrieval (k=10 for contract, then trim for LLM context) ----
        # We bypass rag.answer() so we can decouple retrieval depth (10, for the eval contract)
        # from how much context we actually feed the LLM (top-N, to fit Groq's daily token budget).
        retrieved_rows_scores = self.rag.retrieve(
            query_text=qtext,
            query_image=query_image,
            k=self.k,
        )
        top1_sim = float(retrieved_rows_scores[0][1]) if retrieved_rows_scores else 0.0

        # Top-N (k_llm_context) for the LLM, each truncated to ctx_max_chars_each
        ctx_block = self.rag.build_context_block(
            retrieved_rows_scores[: self.k_llm_context],
            max_chars_each=self.ctx_max_chars_each,
        )

        # Build the message list using prompts.build_prompt
        from prompts import build_prompt  # local import keeps adapter portable
        user_msg = qtext or "The user uploaded an image. Identify the product and briefly describe it."
        if query_image is not None and qtext:
            user_msg = f"[The user uploaded an image; the retrieved products are the closest visual matches.] {qtext}"
        messages = build_prompt(user_msg, ctx_block, strategy=strategy)

        # LLM call
        resp = self.rag.llm.chat.completions.create(
            model=self.rag.llm_model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        answer_raw = resp.choices[0].message.content.strip()

        # ---- translate retrieved embedding rows -> uniq_ids (all 10 returned) ----
        retrieved_uniq_ids = [self.mapper.emb_to_uniq[int(r)] for r, _ in retrieved_rows_scores]
        retrieved_uniq_ids = self._pad_to_ten(retrieved_uniq_ids)

        # Wrap into the format the rest of the method expects below
        result = {"answer": answer_raw, "retrieved": retrieved_rows_scores, "messages": messages}

        # ---- low-confidence refusal override ----
        # For unanswerables, we never want the LLM to confidently invent specs based on
        # whatever weakly-related products got retrieved. If top-1 similarity is below
        # the threshold, swap the answer for a clean refusal.
        # We exclude image_retrieval since "show me X" should still return *something*.
        answer_text = result["answer"]
        if qtype != "image_retrieval" and top1_sim < self.refusal_threshold:
            answer_text = self.DEFAULT_REFUSAL_TEXT

        # ---- returned_image_path (only for image_retrieval) ----
        returned_image_path = None
        if qtype == "image_retrieval" and retrieved_uniq_ids:
            returned_image_path = f"images/{retrieved_uniq_ids[0]}.jpg"

        return {
            "retrieved_ids": retrieved_uniq_ids,
            "answer_text": answer_text,
            "returned_image_path": returned_image_path,
        }


# ====================================================================
# run_evaluation / compute_metrics — verbatim per the spec
# ====================================================================
def compute_metrics(per_q, eval_set):
    gold = {q["id"]: q for q in eval_set}
    r1 = r5 = r10 = facts = refuses = images = 0
    n_ret = n_fact = n_ref = n_img = 0

    for r in per_q:
        q = gold[r["id"]]
        # Retrieval
        gold_ids = q.get("expected_product_ids") or (
            [q["expected_product_id"]] if q.get("expected_product_id") else None
        )
        if gold_ids:
            n_ret += 1
            r1  += recall_at_k(r["retrieved_ids"], gold_ids, 1)
            r5  += recall_at_k(r["retrieved_ids"], gold_ids, 5)
            r10 += recall_at_k(r["retrieved_ids"], gold_ids, 10)
        if q["type"] != "text_unanswerable":
            n_fact += 1
            facts += fact_recall(r["answer_text"], q.get("key_facts", []))
        if q["type"] == "text_unanswerable":
            n_ref += 1
            refuses += int(is_refusal(r["answer_text"]))
        if q["type"] == "image_retrieval":
            n_img += 1
            images += image_match(r.get("returned_image_path"), q["expected_image_path"])

    return {
        "recall_at_1":              100 * r1 / n_ret if n_ret else 0,
        "recall_at_5":              100 * r5 / n_ret if n_ret else 0,
        "recall_at_10":             100 * r10 / n_ret if n_ret else 0,
        "fact_recall":              100 * facts / n_fact if n_fact else 0,
        "refusal_accuracy":         100 * refuses / n_ref if n_ref else 0,
        "image_retrieval_accuracy": 100 * images / n_img if n_img else 0,
        "n_retrieval_graded":       n_ret,
        "n_fact_graded":            n_fact,
        "n_refusal_graded":         n_ref,
        "n_image_graded":           n_img,
    }


def metrics_by_type(per_q, eval_set):
    gold = {q["id"]: q for q in eval_set}
    rows = []
    for r in per_q:
        q = gold[r["id"]]
        gold_ids = q.get("expected_product_ids") or (
            [q["expected_product_id"]] if q.get("expected_product_id") else None
        )
        rows.append({
            "type": q["type"],
            "recall_at_5": recall_at_k(r["retrieved_ids"], gold_ids, 5) if gold_ids else None,
            "fact_recall": fact_recall(r["answer_text"], q.get("key_facts", []))
                           if q["type"] != "text_unanswerable" else None,
        })
    df = pd.DataFrame(rows)
    return df.groupby("type").agg({"recall_at_5": "mean", "fact_recall": "mean"}) * 100


def run_evaluation(answer_question_fn, eval_set, team_member: str, system_description: str):
    per_q = []
    for q in eval_set:
        result = answer_question_fn(q)
        # Strict contract check (catches drift if rag.py changes)
        assert isinstance(result["retrieved_ids"], list) and len(result["retrieved_ids"]) == 10, \
               f"retrieved_ids must be length 10 (got {len(result.get('retrieved_ids', []))}) for {q['id']}"
        per_q.append({
            "id": q["id"],
            "type": q["type"],
            "retrieved_ids": result["retrieved_ids"],
            "answer_text": result["answer_text"],
            "returned_image_path": result.get("returned_image_path"),
        })
    metrics = compute_metrics(per_q, eval_set)
    return {
        "team_member": team_member,
        "system_description": system_description,
        "metrics": metrics,
        "per_question": per_q,
    }
