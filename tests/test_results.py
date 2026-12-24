"""Check that the saved WangchanBERTa predictions still match the test split and the reported scores."""
import json
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

sys.path.insert(0, "src")
from baseline import load

train, val, test = load()
assert (len(train), len(val), len(test)) == (32000, 4000, 4000)

pred = pd.read_csv("results/wangchanberta_test_preds.csv", index_col="review_id").pred_rating
assert set(pred.index) == set(test.index), "predictions are for a different test split"
pred = pred[test.index]

with open("results/wangchanberta_results.json") as f:
    saved = json.load(f)["test"]
now = {
    "acc": accuracy_score(test.rating, pred),
    "macro_f1": f1_score(test.rating, pred, average="macro"),
    "mae": mean_absolute_error(test.rating, pred),
}
for name, value in now.items():
    assert abs(value - saved[name]) < 0.0001, f"{name}: {value:.4f} now, {saved[name]} saved"
print("saved results match:", {k: round(v, 4) for k, v in now.items()})
