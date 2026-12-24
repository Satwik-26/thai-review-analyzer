"""Train a smaller TF-IDF model and export it to demo/static/model.json for the in-browser demo.

Free Hugging Face Spaces only host static pages, so the browser runs the model itself.
60k character n-grams instead of 300k keeps the file small (test macro F1 0.446 vs 0.461).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from baseline import load
from complaints import ASPECTS, NEGATIONS

train, _, test = load()
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=60_000, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000, C=4, class_weight="balanced").fit(vec.fit_transform(train.text), train.rating)

vocab = sorted(vec.vocabulary_, key=vec.vocabulary_.get)  # feature i -> ngram
model = {
    "ngrams": vocab,
    "idf": [round(float(x), 4) for x in vec.idf_],
    "coef": [[round(float(x), 4) for x in row] for row in clf.coef_],
    "intercept": [round(float(x), 4) for x in clf.intercept_],
    "classes": [int(c) for c in clf.classes_],
    "aspects": ASPECTS,
    "negations": NEGATIONS,
}
json.dump(model, open("demo/static/model.json", "w"), ensure_ascii=False, separators=(",", ":"))

# Reference predictions so the JS port can be checked against sklearn
sample = test.head(300)
ref = {"texts": sample.text.tolist(), "probs": clf.predict_proba(vec.transform(sample.text)).round(4).tolist()}
json.dump(ref, open("demo/static_ref.json", "w"), ensure_ascii=False)
print("model.json", os.path.getsize("demo/static/model.json") // 1024, "KB")
