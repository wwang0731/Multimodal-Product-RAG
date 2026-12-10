"""Streamlit UI for the Multimodal E-commerce RAG (Phase 6).

Run locally:
    export GROQ_API_KEY=sk-...
    streamlit run app.py

Expects data files in ./data/ (see README.md for the download list).
"""
import os
import io
from pathlib import Path

import streamlit as st
from PIL import Image
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent
HF_CACHE_DIR = APP_DIR / ".hf_cache"

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Load .env if present (local dev). On Streamlit Cloud, use st.secrets instead.
# override=True ensures edits to phase6_app/.env win over stale shell variables.
load_dotenv(APP_DIR / ".env", override=True)

# Import RAG after env vars are loaded so Groq() picks up GROQ_API_KEY.
from rag import MultimodalRAG, DEFAULT_W_BM25  # noqa: E402

# -----------------------------------------------------------------------------
# Page setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Multimodal E-commerce RAG",
    page_icon="🛍️",
    layout="wide",
)

DATA_DIR = os.environ.get("DATA_DIR", str(APP_DIR / "data"))

# -----------------------------------------------------------------------------
# Resource loaders (cached)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading CLIP + FAISS + BM25 (first run takes ~30s)…")
def load_rag(data_dir: str, llm_model: str) -> MultimodalRAG:
    """One-time load of the RAG stack. Cached across Streamlit reruns."""
    if not Path(data_dir).exists():
        raise FileNotFoundError(
            f"Data directory '{data_dir}' not found. See README.md for download instructions."
        )
    required = ["embeddings_meta.csv", "text_embeddings.npy", "image_embeddings.npy"]
    if os.environ.get("USE_FAISS", "").strip().lower() in {"1", "true", "yes", "on"}:
        required += ["faiss_text.index", "faiss_image.index"]
    missing = [f for f in required if not (Path(data_dir) / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing files in '{data_dir}': {missing}. See README.md for download instructions."
        )
    return MultimodalRAG(data_dir=data_dir, llm_model=llm_model)


def _check_api_key():
    if not os.environ.get("GROQ_API_KEY"):
        st.error(
            "**GROQ_API_KEY not set.** Create a `.env` file in this directory with:\n\n"
            "```\nGROQ_API_KEY=your_key_here\n```\n\n"
            "Get a free key at https://console.groq.com/keys"
        )
        st.stop()


# -----------------------------------------------------------------------------
# Sidebar — settings
# -----------------------------------------------------------------------------
st.sidebar.title("⚙️ Settings")

st.sidebar.subheader("Retrieval")
use_bm25 = st.sidebar.checkbox(
    "Use BM25 hybrid",
    value=True,
    help=(
        "When ON: CLIP dense + BM25 sparse fusion. Helps with named entities "
        "(brand/character names) CLIP underweights. When OFF: pure CLIP — "
        "useful for ablation comparison."
    ),
)
top_k = st.sidebar.slider("Top K retrieved", min_value=1, max_value=10, value=4)

st.sidebar.subheader("LLM")
llm_model = st.sidebar.selectbox(
    "Model",
    ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
    help="8B is faster + free-tier friendly. 70B is higher quality but rate-limited.",
)
strategy = st.sidebar.selectbox(
    "Prompt strategy",
    ["few_shot", "zero_shot", "multi_shot"],
    help="few_shot uses 2 examples, multi_shot uses 5.",
)
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.2, 0.1)
max_tokens = st.sidebar.slider("Max output tokens", 100, 800, 400, 50)

st.sidebar.subheader("Display")
show_debug = st.sidebar.checkbox(
    "Show developer debug panels",
    value=False,
    help="Show the full LLM prompt and retrieval-score breakdown below the results.",
)

with st.sidebar.expander("Advanced (fusion weights)"):
    w_text = st.slider("w_text (CLIP text index)", 0.0, 1.0, 0.5, 0.05)
    w_image = st.slider("w_image (CLIP image index)", 0.0, 1.0, 0.5, 0.05)
    w_bm25 = st.slider(
        "w_bm25 (lexical)",
        0.0, 1.0,
        DEFAULT_W_BM25 if use_bm25 else 0.0,
        0.05,
        disabled=not use_bm25,
        help="Auto-zero when BM25 hybrid is off.",
    )

# When BM25 toggle is off, force w_bm25 to 0 regardless of slider.
effective_w_bm25 = w_bm25 if use_bm25 else 0.0

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
st.title("🛍️ Multimodal Conversational AI for E-commerce")
st.caption(
    "Ask about products in the Amazon Product Dataset 2020 using text and/or an "
    "uploaded image. **CLIP-ViT-B/32 + FAISS + BM25 hybrid retrieval → Groq Llama.**"
)

_check_api_key()

# Input row
col_q, col_img = st.columns([3, 1])
with col_q:
    query = st.text_input(
        "Your question",
        placeholder=(
            "e.g., 'Show me a picture of a Disney Frozen Elsa figurine' or "
            "'Compare the K2 Skate Alexis 84 with the Epic Skates Nitro Turbo'"
        ),
    )
with col_img:
    uploaded_img = st.file_uploader(
        "Or upload an image",
        type=["png", "jpg", "jpeg", "webp"],
        label_visibility="visible",
    )

# Show uploaded image preview
if uploaded_img is not None:
    st.image(uploaded_img, caption="Your uploaded image", width=200)

go = st.button("🔍 Search", type="primary", use_container_width=True)

# -----------------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------------
if go:
    if not query and uploaded_img is None:
        st.warning("Please enter a question or upload an image.")
        st.stop()

    try:
        rag = load_rag(DATA_DIR, llm_model)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    # Convert uploaded image to PIL
    query_image = None
    if uploaded_img is not None:
        query_image = Image.open(io.BytesIO(uploaded_img.read())).convert("RGB")

    with st.spinner("Retrieving + generating answer…"):
        try:
            result = rag.answer(
                query_text=query or None,
                query_image=query_image,
                k=top_k,
                strategy=strategy,
                temperature=temperature,
                max_tokens=max_tokens,
                w_text=w_text,
                w_image=w_image,
                w_bm25=effective_w_bm25,
            )
        except Exception as e:
            st.error(f"LLM call failed: {e}")
            st.stop()

    # -------- Answer --------
    st.subheader("💬 Answer")
    st.markdown(result["answer"])

    # -------- Retrieved products --------
    st.subheader(f"📦 Relevant products found (top {len(result['retrieved'])})")
    st.caption(
        f"Mode: **{'CLIP + BM25 hybrid' if use_bm25 else 'CLIP only'}** · "
        f"k={top_k} · model={llm_model}"
    )

    retrieved = result["retrieved"]
    if retrieved:
        cols = st.columns(min(len(retrieved), 4))
        for i, (emb_row, score) in enumerate(retrieved):
            col = cols[i % len(cols)]
            with col:
                try:
                    img_path = rag.image_path(emb_row)
                    if Path(img_path).exists():
                        st.image(img_path, use_column_width=True)
                    else:
                        st.info("(image missing)")
                except Exception:
                    st.info("(image error)")
                meta_row = rag.meta.iloc[emb_row]
                name = str(meta_row.get("product_name", "—"))
                cat = str(meta_row.get("category_top", "—"))
                st.markdown(f"**{name[:80]}**")
                st.caption(f"{cat} · sim={score:.3f}")
    else:
        st.info("No matching products found in the catalog.")

    if show_debug:
        with st.expander("🔬 Debug: full prompt sent to LLM"):
            for msg in result["messages"]:
                st.markdown(f"**[{msg['role']}]**")
                st.text(msg["content"][:3000] + ("…" if len(msg["content"]) > 3000 else ""))

        with st.expander("🔬 Debug: retrieval breakdown"):
            st.write({
                "k_retrieved": len(retrieved),
                "image_match_confidence": result.get("image_match_confidence"),
                "image_match_score": result.get("image_match_score"),
                "w_text": w_text,
                "w_image": w_image,
                "w_bm25_effective": effective_w_bm25,
                "use_bm25": use_bm25,
                "scores": [round(s, 4) for _, s in retrieved],
                "embedding_rows": [r for r, _ in retrieved],
            })
