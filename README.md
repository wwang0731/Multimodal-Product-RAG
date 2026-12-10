# Multimodal Product RAG — ask about a product with text, a photo, or both

**A shopping assistant over 9,975 Amazon products. You type a question or upload a product photo, it finds the matching products with CLIP + BM25, and Llama writes an answer using only those products' listings.**

![Vision-language: CLIP ViT-B/32 dual encoder](docs/badges/vlm.svg)
![Vector search: FAISS exact cosine](docs/badges/vector.svg)
![Hybrid retrieval: CLIP dense + BM25 sparse](docs/badges/hybrid.svg)
![LLM: Llama 3.1 / 3.3 via Groq](docs/badges/llm.svg)
![Prompting: zero / few / multi-shot](docs/badges/prompt.svg)
![UI: Streamlit](docs/badges/ui.svg)
![Evaluation: Recall@K on 9,975 + 113-question QA](docs/badges/eval.svg)

ADSP 32027 Generative AI — Final Project (UChicago MS in Applied Data Science, Spring 2026)

**Contents:** [What it does](#what-it-does) · [Example answers](#example-answers) · [Architecture](#architecture) · [Results](#results) · [Data](#data) · [Repo layout](#repo-layout) · [How to run](#how-to-run)

## What it does

**Audience:** online shoppers and the customer-support teams behind an e-commerce catalog.
A shopper often has the product in hand (or a screenshot of it) and wants to know what it is, what it does, or how it compares to another one.

**Why it is hard:** keyword search can't take a photo. Pure image-text models like CLIP are good at "a pink kids' costume" but weak on exact names such as *Disney Frozen Elsa* or *K2 Skate Alexis 84*. An LLM on its own will happily make up specs for a product that isn't in the catalog.

**Question:** given a text question, a product photo, or both, can we return the right product from a 9,975-item catalog and answer from its real listing, without inventing facts?

**Approach:** CLIP puts product photos and product text in one 512-d space, so a photo can find a listing and a sentence can find a photo. BM25 adds exact keyword matching for brands and model names. The top products' listings go into a grounded prompt for Llama 3 (via Groq), and a Streamlit app shows the answer next to the retrieved product images.

## Example answers

Real outputs from `notebooks/05_rag_pipeline_colab.ipynb` (few-shot prompt, `evidence/rag/prompt_strategy_comparison.csv`):

> **Q: What are the features of a die-cast transformable car toy?**
> The ICS CIS 1:32 Die Cast Transformable Car to Robot features a detailed transformer design, a 1-button transformation from car to robot, and includes sound and lights. It is available in 4 different colors and has a scale of 1:32. […]

> **Q: Compare the Forum Novelties Zombie Girl Costume with the Rubies Ghostbusters costume.**
> […] The Forum Novelties Zombie Girl Costume is a child's medium-sized costume […] intended for kids aged 8-10. In contrast, the Rubies Costume Ghostbusters Slimer Dog Costume is a pet costume […]. The Zombie Girl Costume is priced at $27.07, while the Ghostbusters Slimer Dog Costume is priced at $17.09.

The comparison works because the retriever splits "Compare A with B" into two sub-queries, so both products reach the prompt instead of A filling all the slots.

![Text → image retrieval: top 3 products for 5 random catalog descriptions](evidence/embeddings/sanity_check_retrieval.png)

*CLIP text → image retrieval on five random products (✓ SELF = the exact product). Even when the exact item is #2 or missing, the neighbours are the right kind of product: other WWE HeroClix figures, other skates, other sloth plushies.*

## Architecture

```mermaid
flowchart TB
    subgraph OFF["Offline indexing (once)"]
        direction TB
        CSV[("Amazon Product Dataset 2020<br/>10,002 products")] --> CLEAN["Clean + build two texts<br/>retrieval_text (≤ 77 tokens)<br/>generation_context (markdown)"]
        CSV --> IMG["Download main images<br/>9,975 JPGs"]
        CLEAN --> CLIPT["CLIP text encoder"]
        IMG --> CLIPI["CLIP image encoder"]
        CLIPT --> FT[("FAISS text index<br/>9,975 × 512")]
        CLIPI --> FI[("FAISS image index<br/>9,975 × 512")]
        CLEAN --> BM[("BM25 index<br/>name + brand + text")]
    end
    subgraph ON["Online query (per question)"]
        direction TB
        U["User: text and/or photo"] --> ROUTE["Comparison router<br/>'A vs B' → 2 sub-queries"]
        ROUTE --> ENC["CLIP encode query"]
        ENC --> FUSE["Score fusion<br/>text 0.5 · image 0.5 · BM25 0.4"]
        FUSE --> PROMPT["Top-K listings → grounded prompt<br/>zero / few / multi-shot"]
        PROMPT --> LLM["Llama 3 via Groq"]
        LLM --> UI["Streamlit: answer + product images"]
    end
    FT -.-> FUSE
    FI -.-> FUSE
    BM -.-> FUSE
```

Two loops. **Offline**, each product gets two text fields: a short `retrieval_text` that fits CLIP's 77-token limit and a long `generation_context` (markdown with price, specs and bullets) for the LLM. Both texts and the main image are embedded with CLIP-ViT-B/32 and stored in FAISS. **Online**, a text query searches both the text and the image index (cross-modal), a photo searches the image index, and BM25 runs alongside. Scores are min-max normalised and fused, the top-K listings become the context, and the system prompt tells the model to answer only from that context.

| Component | Choice | Why |
|---|---|---|
| **Encoder** | `openai/clip-vit-base-patch32` (512-d, text + image) | one shared space, so text ↔ image search needs no captioning step; runs on a free Colab T4 in minutes |
| **Vector store** | FAISS `IndexFlatIP` on L2-normalised vectors | exact cosine; 10 K × 512 is small enough that approximate search buys nothing |
| **Sparse retrieval** | BM25 (`rank-bm25`) over name + brand + retrieval text | fixes CLIP's weak spot on brand, character and model names |
| **Query routing** | regex for "compare A with B", "A vs B", "differences between A and B" | runs retrieval once per product so both appear in the context |
| **LLM** | Llama-3.1-8B-instant (default) or Llama-3.3-70B-versatile, via Groq | open-weight models as the brief asks; 8B fits the free-tier daily token quota for a full eval run |
| **Prompting** | zero-shot, few-shot (2 examples), multi-shot (5 examples) | switchable in the UI; same retrieval, only the prompt changes |
| **UI** | Streamlit | text box + image upload, sidebar for top-K, BM25 on/off, model, prompt strategy, fusion weights, debug view of the full prompt |

## Results

### 1. Data: what goes into a product description (`evidence/eda/`)

![Top-level categories](evidence/eda/figures/category_top.png)

- **10,002 products, 28 columns, 13 of them completely empty** (brand, ASIN, list price, description, …). The brand had to be guessed from the first tokens of the product name.
- **Very imbalanced:** Toys & Games is 6,662 of 10,002 products (67%); 23 top-level categories in total. Category-level metrics below are therefore reported with macro averages and random baselines.
- **27 products had no downloadable image** → 9,975 products in the final catalog.
- **2.5% of retrieval texts were longer than CLIP's 77 tokens** → truncated with the real CLIP tokenizer (median 48 tokens). The LLM context is longer (median 1,347 characters) and fits easily.

Full reports: [`evidence/eda/eda_report.md`](evidence/eda/eda_report.md), [`evidence/eda/text_analysis.md`](evidence/eda/text_analysis.md).

### 2. Retrieval over the whole catalog (`evidence/retrieval/`)

![CLIP retrieval card: strict Recall@K over all 9,975 products](docs/retrieval_card.png)

Every one of the 9,975 products is used as a query against the full gallery, and **strict** recall only counts the exact paired product.

- Exact product in the top 10: **69.6%** (text → image) and **74.1%** (image → text).
- When the exact product is missed, a same-category product is still in the top 10 for 96.6% of text queries. Retrieval stays useful even when it is not exact.
- Matched text-image pairs score 0.341 cosine vs 0.172 for random pairs.
- Hardest categories: Hobbies (44% strict R@10) and Sports & Outdoors (60%), where many products look alike.

![Recall@K curves, 1 to 20](evidence/retrieval/figures/recall_at_k.png)

More figures: [per-category recall](evidence/retrieval/figures/per_category_recall.png), [similarity distribution](evidence/retrieval/figures/similarity_distribution.png), [failure cases](evidence/retrieval/figures/failure_cases.png); full report: [`evidence/retrieval/retrieval_report.md`](evidence/retrieval/retrieval_report.md).

### 3. End-to-end QA: 113 questions (`evidence/rag/`)

![QA eval card: recall and fact recall by question type](docs/qa_eval_card.png)

A fixed set of 113 questions across 7 types (65 text factual, 25 image retrieval, 6 comparisons, 10 image-based questions, 7 about products that are not in the catalog), each with a gold product and key facts. The pipeline returns 10 product IDs and an answer; metrics are computed by `evaluation/eval_adapter.py`.

| Metric | Score |
|---|---|
| Recall@1 / @5 / @10 of the gold product (106 graded) | **69.8% / 84.9% / 86.8%** |
| Fact recall (key facts that appear in the answer) | 44.6% |
| Image retrieval: right product image returned (25 graded) | 68.0% |
| Refusal on out-of-catalog questions (7 graded) | 0% by string match, **7 / 7 by hand** |

- **Recall on real questions (84.9% @5) is higher than in the catalog self-retrieval test (60.4% @5).** The two use different queries and the QA run adds BM25, so this is not a clean ablation; questions usually name a brand or model, which BM25 matches exactly.
- **Fact recall is the weak point (44.6%).** The metric is a strict substring match, so a paraphrased fact counts as missing; and only the top 5 products, each cut to 600 characters, go into the prompt to fit the free-tier token budget, so some facts never reach the model.
- **The refusal metric was wrong, not the model.** All 7 out-of-catalog answers say *"I couldn't find …"* and invent nothing, but the marker list only has `cannot find` / `can't find`. Details and all 7 answers: [`evidence/rag/refusal_check.md`](evidence/rag/refusal_check.md).

Raw output: [`evidence/rag/qa_eval_result.json`](evidence/rag/qa_eval_result.json) (all 113 answers and retrieved IDs); by type: [`evidence/rag/qa_eval_by_type.csv`](evidence/rag/qa_eval_by_type.csv). The questions themselves are not included.

### 4. Prompt strategies

Five queries (three text, two with an uploaded image) were run through zero-shot, few-shot and multi-shot prompts with the same retrieved context ([`evidence/rag/prompt_strategy_comparison.csv`](evidence/rag/prompt_strategy_comparison.csv)).

- Retrieval is the same for every strategy, so the top product never changes; only the wording does.
- Both image queries returned the right product: a Marvel Avengers storage bench, and a Q-Workshop steampunk dice set ("What is this and how do I use it?" → explains the 7 polyhedral dice and how they are used in tabletop games). The uploaded photos were the catalog's own images, so this is the easy case. (The notebook comments call these images "skates" and "die-cast car": that mixes up row number and product ID. Files are named by product ID.)
- Mean latency on the Groq free tier: 6.0 s zero-shot, 7.8 s few-shot, 9.5 s multi-shot. With 5 queries this is a demo, not a benchmark; few-shot is the app default.

## Data

| Source | Size | How it is fetched |
|---|---|---|
| Amazon Product Dataset 2020 | 10,002 products, 28 columns (name, category path, price, about, specs, image URLs, …) | public dataset, CSV; not included in this repo |
| Product images (Amazon CDN) | 9,975 main images, resized to ≤ 512 px | `scripts/download_images.py` (parallel, resumable, retries) |

**No data is committed:** no raw CSV, no images, no embeddings (`.npy`) and no FAISS indexes. All of them are rebuilt by the notebooks below.

### Data challenges (and how they are handled)
- **Empty brand column.** Brand is guessed from the first two tokens of the product name and left out of `retrieval_text` when the name already contains it.
- **CLIP's 77-token limit.** `retrieval_text` is built as `"A photo of {brand} {name}. Category: {top} > {sub}. {visual phrase}. {visual phrase}."`, with the two most visual bullet points (colours, materials, sizes) chosen by a keyword score, then cut with the real tokenizer.
- **Two jobs, two texts.** Short text for matching, long markdown `generation_context` for answering, so the LLM still sees price, specs and bullets.
- **Placeholder images.** Amazon's transparent-pixel placeholder is filtered out before choosing the main image.
- **Boilerplate.** Amazon's "Make sure this fits by entering your model number" line is removed from every product.

## Repo layout

```
app/app.py                 Streamlit UI (text + image input, sidebar controls, debug view)
app/rag.py                 MultimodalRAG: CLIP encoders, FAISS / NumPy search, BM25, fusion, comparison router, Groq call
app/prompts.py             system prompt and zero / few / multi-shot templates
app/.env.example           copy to app/.env and add GROQ_API_KEY
notebooks/02_…  07_…       Colab notebooks, one per phase (download → embeddings → retrieval eval → RAG → QA eval → app on Colab)
scripts/download_images.py image downloader (Phase 2)
scripts/make_readme_figs.py README cards and badges, read from evidence/
evaluation/eval_adapter.py metrics for the 113-question QA eval (Recall@K, fact recall, refusal, image match)
evidence/eda/              Phase 1–2: EDA report, text-field analysis, figures
evidence/embeddings/       Phase 3: embedding notes and the text → image sanity check
evidence/retrieval/        Phase 4: Recall@K summary, per-query log, report, figures
evidence/rag/              Phase 5: QA eval results, per-type breakdown, refusal check, prompt-strategy comparison
docs/                      README cards and badges
```

## How to run

Prerequisites: Python 3.10–3.12 (the pinned Torch/FAISS wheels don't support 3.13), a free [Groq API key](https://console.groq.com/keys), and a Google Colab account for the GPU steps.
**No secrets are committed.** The key is read from `app/.env` (git-ignored) or Colab Secrets.

```bash
pip install -r requirements.txt
cp app/.env.example app/.env        # then paste your GROQ_API_KEY into app/.env
```

**1. Build the data (Colab).** The notebooks read and write a Drive folder, `MyDrive/GenAI_final_multimodal_rag/`, with one `phaseN_outputs/` folder per phase.

| Step | Notebook | Output |
|---|---|---|
| Download images | `02_download_images_colab.ipynb` (or `python scripts/download_images.py`) | `images/{product_idx:05d}.jpg` |
| CLIP embeddings (T4, ~5–8 min) | `03_clip_embeddings_colab.ipynb` | `text_embeddings.npy`, `image_embeddings.npy`, `embeddings_meta.csv` |
| FAISS + retrieval eval | `04_retrieval_eval_colab.ipynb` | `faiss_text.index`, `faiss_image.index`, `evidence/retrieval/*` |
| RAG + prompt comparison | `05_rag_pipeline_colab.ipynb` | `prompt_strategy_comparison.csv`, `rag.py`, `prompts.py` |
| QA eval | `06_qa_evaluation_colab.ipynb` (needs a `qa_eval_pairs.json` question set) | `qa_eval_result.json` |

**2. Run the app locally.** Put the five files from steps 03–04 and the images in `app/data/`:

```
app/data/
├── embeddings_meta.csv
├── text_embeddings.npy
├── image_embeddings.npy
├── faiss_text.index
├── faiss_image.index
└── images/00000.jpg …      (optional: without it the app shows placeholders)
```

```bash
streamlit run app/app.py            # open http://localhost:8501
```

Set `USE_FAISS=1` to search with the FAISS indexes instead of NumPy dot products, or `DATA_DIR=/path/to/data` to keep the data elsewhere.
Or run the whole app on Colab with `07_streamlit_colab.ipynb`, which prints a temporary public `trycloudflare.com` link.

**3. Rebuild the README figures**

```bash
python scripts/make_readme_figs.py
```

*Note: the QA numbers above were produced by the pipeline as it was in notebook 06. `app/rag.py` has small later changes for the UI (an image-match confidence label and filtering of rows with invalid product names) and was not re-scored.*
