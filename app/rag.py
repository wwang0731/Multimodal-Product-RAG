"""Phase 5 RAG pipeline — importable by the Phase 6 Streamlit UI.

Expects these files in a `data_dir`:
    embeddings_meta.csv
    text_embeddings.npy
    image_embeddings.npy
    faiss_text.index
    faiss_image.index
And images at  data_dir/images/{product_idx:05d}.jpg
"""
import os
import re
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer
from groq import Groq
from rank_bm25 import BM25Okapi
from prompts import build_prompt, DEFAULT_SYSTEM_PROMPT

try:
    import faiss
except ImportError:  # NumPy fallback is enough for the demo-sized index.
    faiss = None

CLIP_ID = "openai/clip-vit-base-patch32"
DEFAULT_LLM = "llama-3.3-70b-versatile"

# Default fusion weights for text-only queries.
# Empirically: CLIP cosine sims peak around ~0.4-0.5; BM25 normalized to [0,1].
# w_bm25=0.4 means a perfect lexical match (normalized=1.0) yields a 0.4
# contribution — enough to outrank a moderate CLIP score (~0.25), which is
# what we want for named-entity queries CLIP struggles on (e.g., "Disney Elsa").
DEFAULT_W_TEXT  = 0.5
DEFAULT_W_IMAGE = 0.5
DEFAULT_W_BM25  = 0.4
DEFAULT_MIN_IMAGE_MATCH_SCORE = 0.24
DEFAULT_STRONG_IMAGE_MATCH_SCORE = 0.55


def _bm25_tokenize(s: str):
    """Lowercase alphanumeric tokenization. Robust to punctuation in queries."""
    if not s:
        return []
    return re.findall(r'\w+', s.lower())


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _valid_product_name(name) -> bool:
    """Filter metadata placeholders that should never be shown or sent to LLM."""
    text = str(name).strip()
    return text.lower() not in {"", "-", "—", "nan", "none", "n/a", "na"}


# --- Comparison-query detection -----------------------------------------------
# CLIP encodes the whole query into ONE 512-d vector. When the user asks
# "Compare A with B", the embedding is dominated by whichever product has
# stronger word frequency / earlier position, and the other product can drop
# out of top-K entirely. We detect comparison phrasing and run the retrieval
# once per product, then merge the candidates.
_COMPARE_REGEX = [
    # "Compare X with/to/and/against/versus/vs Y"
    re.compile(
        r'compare\s+(?:the\s+)?(.+?)\s+(?:with|to|and|against|versus|vs\.?)\s+'
        r'(?:the\s+)?(.+?)(?:[.?,!]|\s+which\b|\s+but\b|$)', re.IGNORECASE),
    # "comparison/differences between X and Y"
    re.compile(
        r'(?:comparison|differences?)\s+between\s+(?:the\s+)?(.+?)\s+and\s+'
        r'(?:the\s+)?(.+?)(?:[.?,!]|\s+which\b|$)', re.IGNORECASE),
    # Sentence-start "X versus/vs Y"
    re.compile(
        r'^(?:the\s+)?(.+?)\s+(?:versus|vs\.?)\s+(?:the\s+)?(.+?)(?:[.?,!]|$)',
        re.IGNORECASE),
]


def _split_comparison_query(query: str):
    """If `query` is a comparison question, return two sub-queries; else None.

    Each sub-query must have at least 2 words — guards against accidental
    matches on short phrases like "compare it with one".
    """
    if not query:
        return None
    for pat in _COMPARE_REGEX:
        m = pat.search(query)
        if m:
            a = m.group(1).strip().rstrip('.,?!')
            b = m.group(2).strip().rstrip('.,?!')
            if len(a.split()) >= 2 and len(b.split()) >= 2:
                return [a, b]
    return None

class MultimodalRAG:
    def __init__(self, data_dir: str, llm_model: str = DEFAULT_LLM, device: str = None,
                 use_bm25: bool = True, use_faiss: bool = None):
        self.data_dir = data_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.meta = pd.read_csv(os.path.join(data_dir, "embeddings_meta.csv"))
        self.valid_rows = np.array(
            [_valid_product_name(name) for name in self.meta["product_name"]],
            dtype=bool,
        )
        self.text_emb = np.load(os.path.join(data_dir, "text_embeddings.npy"))
        self.img_emb  = np.load(os.path.join(data_dir, "image_embeddings.npy"))
        self.use_faiss = _env_flag("USE_FAISS", False) if use_faiss is None else use_faiss
        self.text_index = None
        self.image_index = None
        if self.use_faiss:
            if faiss is None:
                raise ImportError("USE_FAISS is enabled, but faiss is not installed.")
            self.text_index  = faiss.read_index(os.path.join(data_dir, "faiss_text.index"))
            self.image_index = faiss.read_index(os.path.join(data_dir, "faiss_image.index"))
        self.clip = CLIPModel.from_pretrained(CLIP_ID).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.tok  = CLIPTokenizer.from_pretrained(CLIP_ID)
        self.llm = Groq()
        self.llm_model = llm_model

        # --- Sparse retrieval (BM25) ---------------------------------------
        # CLIP-ViT-B/32 underweights named entities (brands, character names).
        # We build a parallel lexical index over product_name + brand_guess +
        # retrieval_text and fuse its score into retrieve(). Build cost is
        # ~1s for ~10k docs and adds negligible memory.
        self.use_bm25 = use_bm25
        self.bm25 = None
        if use_bm25:
            corpus = []
            for _, row in self.meta.iterrows():
                parts = [
                    str(row.get("product_name", "")),
                    str(row.get("brand_guess", "")),
                    str(row.get("retrieval_text", "")),
                ]
                corpus.append(_bm25_tokenize(" ".join(parts)))
            self.bm25 = BM25Okapi(corpus)

    def image_path(self, row: int) -> str:
        return os.path.join(self.data_dir, "images", f"{int(self.meta.iloc[row]['product_idx']):05d}.jpg")

    def _bm25_topk(self, query: str, k: int):
        """Return [(embedding_row, normalized_score)] for the top-K BM25 matches.

        Scores are min-max normalized to [0, 1] **within this query's top-K**
        so the BM25 contribution is comparable in magnitude to CLIP cosine.
        Returns [] when BM25 is disabled, query is empty, or no doc has a
        positive score.
        """
        if not self.bm25 or not query:
            return []
        qtok = _bm25_tokenize(query)
        if not qtok:
            return []
        scores = self.bm25.get_scores(qtok)
        if scores.max() <= 0:
            return []
        k = min(k, len(scores))
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        max_score = float(scores[top_idx[0]])
        if max_score <= 0:
            return []
        return [(int(i), float(scores[i]) / max_score)
                for i in top_idx if scores[i] > 0]

    def _dense_search(self, kind: str, qv: np.ndarray, k: int):
        """Search CLIP embeddings with FAISS when enabled, else NumPy dot product."""
        emb = self.text_emb if kind == "text" else self.img_emb
        index = self.text_index if kind == "text" else self.image_index
        k = min(k, len(emb))
        if k <= 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.int64)
        if self.use_faiss and index is not None:
            sims, ids = index.search(np.atleast_2d(qv), k)
            return sims[0], ids[0]
        sims = emb.astype(np.float32, copy=False) @ qv.astype(np.float32, copy=False)
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        return sims[top_idx], top_idx.astype(np.int64)

    def _rank_candidates(self, cand: dict, k: int):
        ranked = sorted(cand.items(), key=lambda x: -x[1])
        return [(row, score) for row, score in ranked if self.valid_rows[row]][:k]

    def encode_text(self, t: str) -> np.ndarray:
        with torch.no_grad():
            e = self.tok(t, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
            v = self.clip.get_text_features(**e)
            v = v / v.norm(dim=-1, keepdim=True)
            return v.cpu().numpy().astype(np.float32)[0]

    def encode_image(self, image) -> np.ndarray:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        with torch.no_grad():
            p = self.proc(images=image, return_tensors="pt").to(self.device)
            v = self.clip.get_image_features(**p)
            v = v / v.norm(dim=-1, keepdim=True)
            return v.cpu().numpy().astype(np.float32)[0]

    def image_similarity_for_row(self, image, row: int) -> float:
        """Raw CLIP image similarity between an uploaded image and one catalog row."""
        qv = self.encode_image(image)
        catalog_v = self.img_emb[int(row)].astype(np.float32, copy=False)
        return float(catalog_v @ qv.astype(np.float32, copy=False))

    def retrieve(self, query_text: str = None, query_image=None, k: int = 5,
                 w_text: float = 0.5, w_image: float = 0.5,
                 w_bm25: float = DEFAULT_W_BM25):
        # --- Comparison-query branch: split into per-product sub-queries ----
        # Only applies to text-only comparison questions. Each sub-query hits
        # the text index, the image index, AND BM25; we keep the max weighted
        # score per candidate so the strongest evidence wins.
        if query_text and query_image is None:
            sub_queries = _split_comparison_query(query_text)
            if sub_queries:
                k_each = max(k * 5, 20)
                cand = {}
                for sq in sub_queries:
                    qv = self.encode_text(sq)
                    sims_t, ids_t = self._dense_search("text", qv, k_each)
                    sims_i, ids_i = self._dense_search("image", qv, k_each)
                    for i, s in zip(ids_t, sims_t):
                        cand[int(i)] = max(cand.get(int(i), -1.0), float(s) * w_text)
                    for i, s in zip(ids_i, sims_i):
                        cand[int(i)] = max(cand.get(int(i), -1.0), float(s) * w_image)
                    if w_bm25 > 0:
                        for i, bm25_norm in self._bm25_topk(sq, k_each):
                            cand[int(i)] = max(cand.get(int(i), -1.0), bm25_norm * w_bm25)
                return self._rank_candidates(cand, k)

        cand = {}
        pool_k = max(k * 5, 20)
        if query_text and query_image is None:
            qv = self.encode_text(query_text)
            sims_t, ids_t = self._dense_search("text", qv, pool_k)
            sims_i, ids_i = self._dense_search("image", qv, pool_k)
            for ids_, sims_, w in [(ids_t, sims_t, w_text), (ids_i, sims_i, w_image)]:
                for i, s in zip(ids_, sims_):
                    cand[int(i)] = max(cand.get(int(i), -1), float(s) * w)
            # BM25 boost for named entities CLIP underweights
            if w_bm25 > 0:
                for i, bm25_norm in self._bm25_topk(query_text, pool_k):
                    cand[int(i)] = max(cand.get(int(i), -1), bm25_norm * w_bm25)
        elif query_image is not None and not query_text:
            qv = self.encode_image(query_image)
            sims_, ids_ = self._dense_search("image", qv, pool_k)
            for i, s in zip(ids_, sims_):
                cand[int(i)] = float(s)
        else:
            qt = self.encode_text(query_text); qi = self.encode_image(query_image)
            for qv, w in [(qt, w_text), (qi, w_image)]:
                sims_, ids_ = self._dense_search("image", qv, pool_k)
                for i, s in zip(ids_, sims_):
                    cand[int(i)] = cand.get(int(i), 0) + float(s) * w
            # BM25 contribution (additive, consistent with text+image sum-fusion)
            if w_bm25 > 0:
                for i, bm25_norm in self._bm25_topk(query_text, pool_k):
                    cand[int(i)] = cand.get(int(i), 0) + bm25_norm * w_bm25
        return self._rank_candidates(cand, k)

    def build_context_block(self, retrieved, max_chars_each: int = 1200,
                            image_match_confidence: str = None) -> str:
        blocks = []
        if image_match_confidence:
            blocks.append(f"IMAGE_MATCH_CONFIDENCE: {image_match_confidence.upper()}")
        for rank, (row, score) in enumerate(retrieved, 1):
            ctx = str(self.meta.iloc[row]["generation_context"])[:max_chars_each]
            blocks.append(f"--- PRODUCT {rank} (similarity {score:.3f}) ---\n{ctx}")
        return "\n\n".join(blocks)

    def answer(self, query_text: str = None, query_image=None,
               k: int = 5, strategy: str = "few_shot",
               temperature: float = 0.2, max_tokens: int = 400,
               w_text: float = 0.5, w_image: float = 0.5,
               w_bm25: float = DEFAULT_W_BM25,
               ctx_max_chars_each: int = 1200,
               min_image_match_score: float = DEFAULT_MIN_IMAGE_MATCH_SCORE,
               strong_image_match_score: float = DEFAULT_STRONG_IMAGE_MATCH_SCORE):
        """End-to-end: retrieve + build context + LLM answer.

        Retrieval weights (w_text/w_image/w_bm25) are exposed so the UI can
        toggle BM25 (pass w_bm25=0.0 for CLIP-only ablation).
        """
        retrieved = self.retrieve(
            query_text=query_text, query_image=query_image, k=k,
            w_text=w_text, w_image=w_image, w_bm25=w_bm25,
        )

        image_match_confidence = None
        image_match_score = None
        if query_image is not None:
            if retrieved:
                top_score = (
                    retrieved[0][1] if not query_text
                    else self.image_similarity_for_row(query_image, retrieved[0][0])
                )
            else:
                top_score = 0.0
            image_match_score = top_score
            if image_match_score < min_image_match_score:
                user_msg = query_text or "The user uploaded an image."
                messages = build_prompt(
                    user_msg,
                    (
                        "NO_MATCH: The uploaded image did not have a close enough "
                        f"visual match in the catalog. Top image similarity={image_match_score:.3f}; "
                        f"minimum required={min_image_match_score:.3f}."
                    ),
                    strategy=strategy,
                )
                return {
                    "answer": (
                        "I couldn't find a matching product in this catalog for the "
                        "uploaded image."
                    ),
                    "retrieved": [],
                    "messages": messages,
                    "image_match_confidence": "no_match",
                    "image_match_score": image_match_score,
                }
            image_match_confidence = (
                "strong" if image_match_score >= strong_image_match_score else "related"
            )

        ctx = self.build_context_block(
            retrieved,
            max_chars_each=ctx_max_chars_each,
            image_match_confidence=image_match_confidence,
        )
        user_msg = query_text or (
            "The user uploaded an image. The RETRIEVED PRODUCTS block contains the "
            "closest visual matches from the catalog. If IMAGE_MATCH_CONFIDENCE is "
            "STRONG, answer directly about PRODUCT 1 as the identified product. "
            "If IMAGE_MATCH_CONFIDENCE is RELATED, say you found related catalog "
            "photos/products and briefly mention the strongest candidates. Do not say "
            "you cannot see the image."
        )
        if query_image is not None and query_text:
            if image_match_confidence == "strong":
                user_msg = (
                    "[The user uploaded an image. IMAGE_MATCH_CONFIDENCE is STRONG: "
                    "PRODUCT 1 is the closest visual match and should be treated as "
                    "the product in the image. Answer the user's question "
                    "directly about PRODUCT 1 using only the retrieved context. Do "
                    "not lead with 'I found related products/photos' unless the user "
                    "asks for alternatives.] "
                    f"{query_text}"
                )
            else:
                user_msg = (
                    "[The user uploaded an image. IMAGE_MATCH_CONFIDENCE is RELATED: "
                    "the retrieved products are related catalog photos/products, but "
                    "not certain exact matches. Answer using the strongest candidates "
                    "without saying you cannot see the image.] "
                    f"{query_text}"
                )
        messages = build_prompt(user_msg, ctx, strategy=strategy)
        resp = self.llm.chat.completions.create(
            model=self.llm_model, messages=messages,
            temperature=temperature, max_tokens=max_tokens,
        )
        return {"answer": resp.choices[0].message.content.strip(),
                "retrieved": retrieved, "messages": messages,
                "image_match_confidence": image_match_confidence,
                "image_match_score": image_match_score}
