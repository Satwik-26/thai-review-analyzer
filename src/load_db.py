"""Build reviews.db (SQLite) from the Wongnai corpus plus baseline predictions on the test split."""
import os
import sqlite3
import pandas as pd
from baseline import load, run

train, val, test = load()
reviews = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
reviews = reviews.rename_axis("review_id").reset_index()  # row number in the original csv
reviews["n_chars"] = reviews.text.str.len()

preds = pd.DataFrame({"review_id": test.index, "model": "tfidf_char_lr", "pred_rating": run("char", train, test)})
if os.path.exists("data/wangchanberta_test_preds.csv"):  # written by the Colab notebook
    preds = pd.concat([preds, pd.read_csv("data/wangchanberta_test_preds.csv").assign(model="wangchanberta")])

with sqlite3.connect("data/reviews.db") as db:
    db.executescript(open("sql/schema.sql").read())
    reviews[["review_id", "text", "rating", "split", "n_chars"]].to_sql("reviews", db, if_exists="append", index=False)
    preds.to_sql("predictions", db, if_exists="append", index=False)
    n = db.execute("select count(*) from reviews").fetchone()[0]
    assert n == 40000, n
    print(n, "reviews,", db.execute("select count(*) from predictions").fetchone()[0], "predictions")
