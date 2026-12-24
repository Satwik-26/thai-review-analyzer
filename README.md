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
5. Complaint tagging with an LLM on a sample of low-star reviews, checked against 200 hand labels
6. Streamlit demo: paste a review, get stars and complaint tags
