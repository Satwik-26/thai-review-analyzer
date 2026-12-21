# Thai Restaurant Review Analyzer

Predicts the star rating of a Thai restaurant review and pulls out what diners complain about (food, service, price, wait time, cleanliness).

**Why:** a food platform has millions of reviews but most are never read. A rating model flags reviews whose text and stars disagree, and complaint tags tell a restaurant what to fix.

**Data:** the public [Wongnai review corpus](https://github.com/wongnai/wongnai-corpus), 40,000 Thai reviews with 1 to 5 stars (LGPL-3.0). The labels are skewed: 47% are 4 stars and only 1% are 1 star. The corpus test file has no labels, so I split the 40k into 80% train, 10% validation and 10% test, stratified by rating, seed 42.

## Results (held-out test set, 4,000 reviews)

| Model | Accuracy | Macro F1 | MAE (stars) |
|---|---|---|---|
| Always predict 4 stars | 0.469 | 0.128 | 0.598 |
| TF-IDF character 2-4 grams + logistic regression | 0.528 | 0.461 | 0.529 |
| TF-IDF PyThaiNLP words 1-2 grams + logistic regression | 0.529 | 0.457 | 0.518 |
| WangchanBERTa fine-tuned | to do | to do | to do |

Macro F1 is the main metric because accuracy rewards ignoring the rare 1 and 2 star reviews.

## Run it

```
pip install pandas scikit-learn pythainlp
bash src/get_data.sh
python src/baseline.py
python src/load_db.py   # builds data/reviews.db for sql/questions.sql
```

## Plan

1. Baselines (done)
2. Fine-tune WangchanBERTa on a free Colab GPU (`notebooks/finetune_wangchanberta.ipynb`)
3. Error analysis: which reviews the model gets wrong and why
4. SQL analysis: load reviews and predictions into SQLite (`src/load_db.py`) and answer business questions (`sql/questions.sql`)
5. Complaint tagging with an LLM on a sample of low-star reviews, checked against 200 hand labels
6. Streamlit demo: paste a review, get stars and complaint tags
