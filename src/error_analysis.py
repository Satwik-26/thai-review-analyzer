"""Numbers behind docs/error_analysis.md. Run src/load_db.py first."""
import sqlite3
import pandas as pd
from complaints import tag

d = pd.read_sql("""
    SELECT r.text, r.rating, r.n_chars, w.pred_rating AS w, t.pred_rating AS t
    FROM reviews r
    JOIN predictions w ON w.review_id = r.review_id AND w.model = 'wangchanberta'
    JOIN predictions t ON t.review_id = r.review_id AND t.model = 'tfidf_char_lr'
""", sqlite3.connect("data/reviews.db"))
assert len(d) == 4000, "needs results/wangchanberta_test_preds.csv loaded into the DB"
d["err"] = d.w - d.rating

print("Confusion matrix, rows = true stars, columns = WangchanBERTa\n", pd.crosstab(d.rating, d.w))
print("\nTrue vs predicted counts\n", pd.DataFrame({"true": d.rating.value_counts(), "pred": d.w.value_counts()}).sort_index())
print("\nOff by 1:", round((d.err.abs() == 1).mean(), 3), " off by 2+:", round((d.err.abs() >= 2).mean(), 3))
print("\nMean (predicted - true) by true stars\n", d.groupby("rating").err.mean().round(2))
d["length"] = pd.qcut(d.n_chars, 4, labels=["shortest", "short", "long", "longest"])
print("\nAccuracy by length quartile\n", d.groupby("length", observed=True).apply(
    lambda g: pd.Series({"median_chars": g.n_chars.median(), "wangchanberta": (g.w == g.rating).mean(), "tfidf": (g.t == g.rating).mean()})).round(3))
print("\nOnly WangchanBERTa right:", round(((d.w == d.rating) & (d.t != d.rating)).mean(), 3),
      " only TF-IDF right:", round(((d.t == d.rating) & (d.w != d.rating)).mean(), 3),
      " both wrong:", round(((d.w != d.rating) & (d.t != d.rating)).mean(), 3))
hi = d[d.rating >= 4].assign(tagged=lambda x: x.text.map(lambda s: bool(tag(s))))
print("\n4-5 star reviews, mean (predicted - true) with and without a complaint tag\n", hi.groupby("tagged").err.agg(["count", "mean"]).round(2))
