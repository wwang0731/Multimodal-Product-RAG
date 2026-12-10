# Refusal check: the 7 out-of-catalog questions

The 113-question eval includes 7 questions about products that are **not** in the catalog (Samsung Galaxy S21, PlayStation 5, Tesla Model Y, ...).
The eval scores a refusal by string match against a fixed marker list (`REFUSAL_MARKERS` in `evaluation/eval_adapter.py`).

**Scored refusal accuracy: 0 / 7 (0%). Read by hand: 7 / 7 answers decline and do not invent specs.**

Every answer says *"I couldn't find ..."*. The marker list has `cannot find` and `can't find` but not `couldn't find`, so none of them count.
The confidence guard in the adapter (top-1 cosine < 0.28 → fixed refusal text that does match the markers) did not fire for these questions,
because CLIP still finds a loosely similar product above 0.28. The model's own grounding prompt is what stopped it from making things up.

Lesson: a string-match metric for refusals needs its marker list checked against real model output, or an LLM judge.

| id | answer (first 200 chars) |
|---|---|
| Q107 | I couldn't find the specs of the Samsung Galaxy S21 in the retrieved products. Could you please clarify the product name or provide more information about the product you're looking for? |
| Q108 | I couldn't find information on the Fitbit Charge 4 and Apple Watch Series 6 in the retrieved products. Could you clarify which specific features or models you are looking for? |
| Q109 | I couldn't find any information about a refrigerator model in the retrieved products. Could you please clarify what specific features or details of the refrigerator you'd like me to help identify? |
| Q110 | I couldn't find any information about the iPhone 14 Pro Max camera system in the retrieved products. Could you please clarify which product or category you are referring to, or provide more context ab |
| Q111 | I couldn't find the price of the PlayStation 5 in the retrieved products. Could you clarify which product or category you're looking for? |
| Q112 | I couldn't find the Sony WH-1000XM5 or the Bose QuietComfort 45 in the retrieved products. Could you please clarify the model numbers or provide more information about these headphones so I can assist |
| Q113 | I couldn't find the battery life of the Tesla Model Y in the retrieved products. Could you clarify which product you are referring to, as none of the listed products appear to be related to the Tesla  |
