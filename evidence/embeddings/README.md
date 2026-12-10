# Phase 3 outputs
- text_embeddings.npy  : float32, shape (9975, 512), L2-normalized
- image_embeddings.npy : float32, shape (9975, 512), L2-normalized
- embeddings_meta.csv  : 9975 rows; column `embedding_row` is the row index in both .npy arrays

Both vectors are L2-normalized so cosine similarity = dot product:
    sim_matrix = text_emb @ img_emb.T        # (N_text, N_img)

Model: openai/clip-vit-base-patch32
Failed image loads: 0

Text fields in embeddings_meta.csv:
- retrieval_text       : original short description from Phase 2.5
- retrieval_text_clip  : exact display text fed to CLIP after token-aware truncation
- generation_context   : long markdown context for the LLM in Phase 5
