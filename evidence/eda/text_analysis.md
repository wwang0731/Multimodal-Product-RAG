# Phase 2.5 – Text Field Analysis

## Summary
- Started from 10002 cleaned products.
- Dropped 27 that had no downloadable image. **Final usable: 9975**.
- Built two text fields per product:
  - `retrieval_text` — short, CLIP-friendly (≤77 tokens after truncation)
  - `generation_context` — long, markdown-formatted (for LLM context)

## CLIP token length (retrieval_text)
Before truncation:
- median **48** tokens, mean 48.2, max 101
- Products that needed truncation (>77 tokens): **253 (2.5%)**

After hard-truncation to ≤75 tokens:
- max 74, P95 72, P50 48

![retrieval token distribution](figures/retrieval_token_dist.png)

## Generation context length
- median **1347** chars
- 95th percentile **2536** chars
- max **4201** chars
- All comfortably fit in any modern LLM context (Llama-3.1 8K+, GPT-4o 128K).

![generation context distribution](figures/gencontext_chars.png)

## Construction rules

**retrieval_text** =
`"A photo of {brand} {product_name}. Category: {top} > {sub}. {visual_phrase_1}. {visual_phrase_2}."`

- Visual phrases are pulled from `About Product` bullets and ranked by a visual-keyword score
  (colors, materials, sizes, "wireless", "bluetooth", "led", etc.)
- Brand is omitted if it is already a substring of `product_name`.
- Final pass: hard-truncates to ≤75 CLIP tokens (so encoder leaves 2 tokens for special tokens).

**generation_context** =
Markdown document with `# Product Name`, then bulleted Brand / Category / Price / Model,
then `**About:**` (up to 8 bullets) and `**Technical Details:**` / `**Specification:**`
(truncated to 1000 / 800 chars respectively).

## Random samples (after final truncation)

### `05494` — Btswim NHL Pool Noodles (Pack of 3)
- tokens: **34**
- retrieval_text: `A photo of Btswim NHL Pool Noodles (Pack of 3). Category: Toys & Games > Sports & Outdoor Play. Includes. Removable and re-washable spandex-like cover.`

### `08937` — Janod Confetti Guitar
- tokens: **48**
- retrieval_text: `A photo of Janod Confetti Guitar. Category: Toys & Games > Learning & Education. Brightly colored with confetti colored polka dots, wooden six-string guitar. Great for learning your first notes to composing your first song.`

### `08966` — The Kids Room by Stupell Le Petit Oiseau-The Little Bird on a Birdhouse with But
- tokens: **55**
- retrieval_text: `A photo of The Kids Room by Stupell Le Petit Oiseau-The Little Bird on a Birdhouse with Butterflies Oval Wall Plaque. Category: Baby Products > Nursery. Lithograph Print Mounted on Sturdy 0.5 Inch MDF (wood) - Hand Finished & Ready. Dimensions.`

### `01105` — Ravensburger Coral Reef Majesty 2000 Piece Jigsaw Puzzle for Adults - Every Piec
- tokens: **74**
- retrieval_text: `A photo of Ravensburger Coral Reef Majesty 2000 Piece Jigsaw Puzzle for Adults - Every Piece is Unique, Softclick Technology Means Pieces Fit Together Perfectly. Category: Toys & Games > Puzzles. Precision fit – No matter how large or small our puzzles, each is precision. Bestselling puzzle brand worldwide - With over 1 billion puzzles.`

### `06633` — Little Tikes Girl Playhouse Tent
- tokens: **41**
- retrieval_text: `A photo of Little Tikes Girl Playhouse Tent. Category: Toys & Games > Sports & Outdoor Play. Light weight and portable, easy assembly, and no tools required.. 20 play balls.`

