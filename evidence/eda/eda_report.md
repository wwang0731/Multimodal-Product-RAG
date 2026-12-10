# Phase 1 – EDA Report
Amazon Product Dataset 2020 — Multimodal Conversational AI Project

## 1. Dataset overview
- Raw rows: **10002**, raw columns: **28**
- After dropping 13 fully empty columns and de-duplicating by `Uniq Id`: **10002 rows**.
- Fully empty columns removed: `Brand Name, Asin, List Price, Quantity, Sku, Stock, Product Details, Dimensions, Color, Ingredients, Direction To Use, Size Quantity Variant, Product Description`

## 2. Coverage of key fields (after cleaning)
| Field | Non-null | % |
|---|---|---|
| Product Name | 10002 | 100.0% |
| Category (top) | 9172 | 91.7% |
| Selling Price (USD) | 9739 | 97.4% |
| About Product | 9729 | 97.3% |
| Technical Details | 9212 | 92.1% |
| Product Specification | 8370 | 83.7% |
| Main image URL | 10002 | 100.0% |
| Usable for RAG (image + text) | **10002** | **100.0%** |

![Missing values](figures/missing_values.png)

## 3. Category distribution
- Unique top-level categories: **23**
- Top 5: Toys & Games (6662), Home & Kitchen (708), Clothing, Shoes & Jewelry (630), Sports & Outdoors (540), Baby Products (214)

![Top categories](figures/category_top.png)

## 4. Price distribution
- Min $0.01 / Median $16.99 / Mean $39.71 / 95th $121.01 / Max $5332.00

![Price](figures/price_distribution.png)

## 5. Image availability
- Products with ≥1 valid image: **10002 (100.0%)**
- Mean # images per product: 3.41
- Note: Images are stored as URLs (Amazon CDN). Phase 2 will download main images locally for CLIP encoding.

![# images](figures/num_images.png)

## 6. Combined-description text length
- This is the field we will feed to CLIP-text & to the LLM as retrieved context.
- It concatenates: Product Name, Brand (guessed), Category, Price, About bullets, Tech Details, Specification.
- Median length: **1138 chars**, 95th pct: 2027.

![Text length](figures/text_length.png)

## 7. Cleaning steps applied
1. Dropped 13 all-NaN columns.
2. De-duplicated by `Uniq Id` (removed 0 dupes).
3. Parsed `Selling Price` from "$237.68" strings to float (`selling_price_usd`).
4. Split `Category` (pipe-separated path) → `category_top`, `category_sub`, `category_path`.
5. Extracted `brand_guess` heuristically from the first 2 tokens of `Product Name` (since the original Brand column is entirely empty).
6. Parsed `Image` into a list of URLs, filtered out the Amazon transparent-pixel placeholder, took the first valid URL as `main_image_url`.
7. Cleaned `About Product` bullet points (removed Amazon "Make sure this fits..." boilerplate).
8. Built `combined_text` = Product + Brand + Category + Price + About + Tech Details + Specification – this is the canonical description used by Phase 2 onward.
9. Added quality flags: `has_image`, `has_text`, `usable_for_rag`.

## 8. Recommendations going into Phase 2
- Work on the **10002** "usable_for_rag" rows for embedding + retrieval; this avoids garbage embeddings.
- For products with very long Tech Details, we are already truncating to 500 chars in `combined_text` to keep CLIP-text within its 77-token context.
- For Phase 2 (image download): expect to download ~10002 images. At a few hundred KB each that is on the order of a few GB; consider downloading at reduced resolution (e.g. 224×224) since CLIP-ViT-B/32 resizes anyway.
- Brand extraction is heuristic; if downstream retrieval needs better brand fidelity, we can fine-tune the regex or run an NER pass later.

## 9. Open questions for you (before Phase 2)
- Do you want to keep all 10K rows or downsample (say, 2K) for speed during prototyping? Downsampling is recommended for first end-to-end RAG validation.
- Any specific categories you'd like to focus on (e.g. Electronics, Toys & Games)?
- Image storage: local folder vs. just keep URLs and download on-demand?
