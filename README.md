# Thai Restaurant Review Analyzer

[![CI](https://github.com/Satwik-26/thai-review-analyzer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Satwik-26/thai-review-analyzer/actions/workflows/ci.yml)

Predicts the star rating of a Thai restaurant review and pulls out what diners complain about (food, service, price, wait time, cleanliness).

**Why:** a food platform has millions of reviews but most are never read. A rating model flags reviews whose text and stars disagree, and complaint tags tell a restaurant what to fix.

**Data:** the public [Wongnai review corpus](https://github.com/wongnai/wongnai-corpus), 40,000 Thai reviews with 1 to 5 stars (LGPL-3.0). The labels are skewed: 47% are 4 stars and only 1% are 1 star. The corpus test file has no labels, so I split the 40k into 80% train, 10% validation and 10% test, stratified by rating, seed 42.

## Results (held-out test set, 4,000 reviews)

| Model | Accuracy | Macro F1 | MAE (stars) |
|---|---|---|---|
| Always predict 4 stars | 0.469 | 0.128 | 0.598 |
| TF-IDF character 2-4 grams + logistic regression | 0.528 | 0.461 | 0.529 |
| TF-IDF PyThaiNLP words 1-2 grams + logistic regression | 0.529 | 0.457 | 0.518 |
| WangchanBERTa fine-tuned, class-weighted loss, 3 epochs | **0.555** | **0.556** | **0.478** |

Macro F1 is the main metric because accuracy rewards ignoring the rare 1 and 2 star reviews.

Fine-tuning WangchanBERTa raised macro F1 from 0.46 to 0.56. Most of the gain is on the rare classes: F1 on 1-star reviews went from 0.34 to 0.61, and on 2-star from 0.40 to 0.52. Per-class numbers and validation scores per epoch are in `results/wangchanberta_results.json`, and the test-set predictions are in `results/wangchanberta_test_preds.csv`.

A second training run with the same settings scored 0.546 macro F1 (accuracy 0.552), which shows the run-to-run noise on a GPU. That second model is the one published at [Sat-26/wangchanberta-wongnai-stars](https://huggingface.co/Sat-26/wangchanberta-wongnai-stars) and used in the demo. Its 8-bit version, which runs in the browser, scores 0.544 on the same 4,000 test reviews.

**What it gets wrong:** almost all errors are off by one star (41% off by one, 3% off by two or more), and the class-weighted loss makes it over-predict 5 stars. Full write-up: [docs/error_analysis.md](docs/error_analysis.md).

## Complaint tagging

`src/complaints.py` tags reviews with six complaint types (food, service, price, wait, cleanliness, portion) using a list of Thai phrases, skipping a phrase right after a negation (ไม่, ไม่ต้อง, ไม่ได้). It is a transparent baseline, not a trained model. As a sanity check, 60% of 1-star reviews get at least one tag against 14% of 5-star reviews. In 1-2 star reviews the most common complaints are food (687), price (459) and portion size (194).

**How accurate are the tags?** A first look at 40 tagged reviews found two fixable error types: คาว matched the neutral phrase อาหารคาว ("savoury food"), and negations with a word in between (ไม่ต้องรอนาน, "no need to wait long") were counted as complaints. After fixing those, a fresh random sample of 40 tagged reviews (44 tags, `results/complaint_tag_check.csv`) gave:

| Aspect | Correct tags |
|---|---|
| food | 17 of 17 |
| price | 10 of 14 |
| portion | 4 of 7 |
| cleanliness | 3 of 3 |
| wait | 2 of 3 |
| **all** | **36 of 44 (82%)** |

The remaining misses are mostly context: "แพง" in "some dishes are cheap, some expensive", or "น้อยไป" about too few staff rather than small portions. Recall is the bigger weakness. In 15 random 1-2 star reviews with no tag, 11 did contain a complaint the phrase list missed, such as เค็มเว่อร์ ("way too salty"), ไม่ค่อยใส่ใจ ("not very attentive") or a 90-minute wait described in numbers. A trained aspect model would be the next step. These labels were made with an AI assistant and have not been checked by a native Thai speaker yet, so treat the numbers as rough.

## Demo

Live demo: https://huggingface.co/spaces/Sat-26/thai-review-analyzer

The demo runs entirely in the browser, because free Hugging Face Spaces only serve static pages. It loads the fine-tuned WangchanBERTa as an 8-bit ONNX model (about 100 MB) with transformers.js. The notebook's last cells export and upload it. While that downloads, a small TF-IDF model answers instantly: `demo/export_static.py` exports it to `demo/static/model.json` (60k n-grams, test macro F1 0.446), and `demo/static/model.js` re-implements the TF-IDF and logistic regression maths in JavaScript. `node demo/test_static.js` checks that against sklearn (on 300 test reviews the probabilities differ by at most 0.0001). `demo/app.py` is a Gradio version for running locally.

**Deploys:** `.github/workflows/deploy-demo.yml` runs after the CI checks pass on main. It re-checks the JavaScript model against sklearn, then uploads `demo/static` to the Space. It needs a Hugging Face write token saved as the repository secret `HF_TOKEN`.

## Run it

```
pip install -r requirements.txt
python src/baseline.py
python src/load_db.py   # builds data/reviews.db for sql/questions.sql
```

## Plan

1. Baselines (done)
2. Fine-tune WangchanBERTa on a free Colab GPU (`notebooks/finetune_wangchanberta.ipynb`) (done)
3. Error analysis: which reviews the model gets wrong and why
4. SQL analysis: load reviews and predictions into SQLite (`src/load_db.py`) and answer business questions (`sql/questions.sql`)
5. Complaint tagging: keyword baseline and precision check (done), then a trained aspect model to fix recall
6. Live demo on Hugging Face Spaces (done). It runs the fine-tuned model in the browser, because free Spaces can't host a Python app
