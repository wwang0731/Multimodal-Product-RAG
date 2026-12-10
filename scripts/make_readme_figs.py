"""Figures for the README, read from the committed evidence files (the real outputs).

Run: python scripts/make_readme_figs.py
  → docs/qa_eval_card.png       (113-question QA eval, by question type)
  → docs/retrieval_card.png     (CLIP retrieval over the full 9,975-product catalog)
  → docs/badges/*.svg           (tech badges at the top of the README)
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["text.parse_math"] = False
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"
(OUT / "badges").mkdir(parents=True, exist_ok=True)
BG, INK, DIM, OK, KEY, WARN, RULE = "#1b1f24", "#e8e8e8", "#8b949e", "#3fb950", "#79c0ff", "#d29922", "#30363d"
MONO, SANS = "DejaVu Sans Mono", "DejaVu Sans"


def card(path, title, subtitle, head, rows, xs, footer, colorize):
    line_h = 0.34
    h = 1.55 + line_h * (len(rows) + 1) + 0.45
    f = plt.figure(figsize=(10, h), dpi=200)
    f.patch.set_facecolor(BG)
    f.text(0.035, 1 - 0.42 / h, title, color=INK, fontsize=15, fontweight="bold", family=SANS, va="center")
    f.text(0.035, 1 - 0.82 / h, subtitle, color=DIM, fontsize=10.5, family=SANS, va="center")
    y = 1 - 1.35 / h
    for x, t in zip(xs, head):
        f.text(x, y, t, color=DIM, fontsize=10.5, family=MONO, fontweight="bold", va="top")
    f.add_artist(plt.Line2D([0.035, 0.965], [y - 0.27 / h] * 2, color=RULE, lw=1))
    for r in rows:
        y -= line_h / h
        for i, (x, t) in enumerate(zip(xs, r)):
            f.text(x, y, t, color=colorize(i, t, r), fontsize=11, family=MONO,
                   fontweight="bold" if i == 0 else "normal", va="top")
    f.text(0.035, 0.30 / h, footer, color=OK, fontsize=11, family=SANS, fontweight="bold", va="center")
    f.savefig(path, facecolor=BG)
    plt.close(f)


def pct_color(i, t, r):
    if i == 0 or (len(r) == 6 and i == 1):  # label column, and the n column of the QA card
        return INK
    if t == "—":
        return DIM
    try:
        v = float(t.rstrip("%"))
    except ValueError:
        return INK
    return OK if v >= 80 else (KEY if v >= 50 else WARN)


# --- 1. QA eval by question type ---------------------------------------------------------------
res = json.loads((ROOT / "evidence/rag/qa_eval_result.json").read_text())
m = res["metrics"]
by_type = list(csv.DictReader(open(ROOT / "evidence/rag/qa_eval_by_type.csv")))
fmt = lambda v: f"{float(v):.0f}%" if v else "—"  # noqa: E731
rows = [[r["type"], r["n"], fmt(r["recall_at_1"]), fmt(r["recall_at_5"]), fmt(r["recall_at_10"]), fmt(r["fact_recall"])]
        for r in by_type]
rows.append(["all", str(len(res["per_question"])), f"{m['recall_at_1']:.0f}%", f"{m['recall_at_5']:.0f}%",
             f"{m['recall_at_10']:.0f}%", f"{m['fact_recall']:.0f}%"])
card(OUT / "qa_eval_card.png",
     "113-question QA eval · hybrid retrieval + Llama-3.1-8B",
     "CLIP + BM25 → top-10 products → top-5 into a few-shot prompt · temperature 0 · per-type recall of the gold product",
     ["question type", "n", "R@1", "R@5", "R@10", "fact recall"],
     rows, [0.035, 0.36, 0.45, 0.57, 0.69, 0.83],
     f"Recall@5 {m['recall_at_5']:.1f}% · image match {m['image_retrieval_accuracy']:.0f}% · "
     f"refusals: 0/7 by string match, 7/7 by hand",
     pct_color)

# --- 2. Retrieval over the full catalog ----------------------------------------------------------
s = json.loads((ROOT / "evidence/retrieval/eval_summary.json").read_text())
p = lambda v: f"{100 * v:.1f}%"  # noqa: E731
rows = []
for name, k in [("text → image", "text_to_image"), ("image → text", "image_to_text")]:
    d = s[k]
    rows.append([name, p(d["strict_recall@1"]), p(d["strict_recall@5"]), p(d["strict_recall@10"]),
                 p(d["category_hit@10_known_only"])])
g = s["similarity_gap"]
card(OUT / "retrieval_card.png",
     f"CLIP-ViT-B/32 retrieval · all {s['n_products']:,} products as queries",
     "FAISS IndexFlatIP (exact cosine) · strict = the exact paired product must be returned",
     ["direction", "R@1", "R@5", "R@10", "same category@10"],
     rows, [0.035, 0.30, 0.45, 0.60, 0.75],
     f"matched pairs cosine {g['matched_mean']:.3f} vs random {g['random_mean']:.3f} "
     f"(gap {g['delta']:.3f}): one shared space for text and images",
     pct_color)


# --- 3. Badges (shields.io style, generated locally so the README has no external calls) ---------
def badge(fname, label, msg, color):
    cw = lambda t: int(len(t) * 6.6 + 10)  # noqa: E731  rough Verdana 11px width
    lw, mw = cw(label), cw(msg)
    w = lw + mw
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="20" role="img" aria-label="{label}: {msg}">'
           f'<title>{label}: {msg}</title><g shape-rendering="crispEdges"><rect width="{lw}" height="20" fill="#555"/>'
           f'<rect x="{lw}" width="{mw}" height="20" fill="{color}"/></g>'
           f'<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">'
           f'<text x="{lw / 2}" y="14">{label}</text><text x="{lw + mw / 2}" y="14">{msg}</text></g></svg>')
    (OUT / "badges" / fname).write_text(svg)


badge("vlm.svg", "Vision-language", "CLIP ViT-B/32 dual encoder", "#6f42c1")
badge("vector.svg", "Vector search", "FAISS exact cosine", "#0969da")
badge("hybrid.svg", "Hybrid retrieval", "CLIP dense + BM25 sparse", "#1f883d")
badge("llm.svg", "LLM", "Llama 3.1 / 3.3 via Groq", "#d97757")
badge("prompt.svg", "Prompting", "zero / few / multi-shot", "#bf8700")
badge("ui.svg", "UI", "Streamlit", "#e5534b")
badge("eval.svg", "Evaluation", "Recall@K on 9,975 + 113-question QA", "#57606a")
print("wrote", sorted(p.name for p in OUT.rglob("*.*")))
