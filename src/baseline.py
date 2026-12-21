"""TF-IDF + logistic regression baseline for Wongnai star-rating prediction."""
import sys
import pandas as pd
from get_data import get_data
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, classification_report
from sklearn.model_selection import train_test_split

SEED = 42


def load(path="data/w_review_train.csv"):
    get_data()
    df = pd.read_csv(path, sep=";", header=None, names=["text", "rating"])
    # The corpus test file has no labels, so hold out 20% of train as val + test.
    train, rest = train_test_split(df, test_size=0.2, stratify=df.rating, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.rating, random_state=SEED)
    return train, val, test


def report(name, y, p):
    print(f"{name}: acc={accuracy_score(y, p):.3f} macroF1={f1_score(y, p, average='macro'):.3f} MAE={mean_absolute_error(y, p):.3f}")


def run(analyzer, train, test):
    if analyzer == "char":
        kw = dict(analyzer="char_wb", ngram_range=(2, 4))
    else:
        from pythainlp.tokenize import word_tokenize  # only the word baseline needs PyThaiNLP
        kw = dict(tokenizer=word_tokenize, token_pattern=None, ngram_range=(1, 2))
    vec = TfidfVectorizer(min_df=3, max_features=300_000, sublinear_tf=True, **kw)
    X = vec.fit_transform(train.text)
    clf = LogisticRegression(max_iter=2000, alpha=0.25, class_weight="balanced").fit(X, train.rating)
    return clf.predict(vec.transform(test.text))


if __name__ == "__main__":
    train, val, test = load()
    assert len(train) + len(val) + len(test) == 40000
    print("majority class baseline:")
    report("  always-4", test.rating, [4] * len(test))
    for a in sys.argv[1:] or ["char", "word"]:
        p = run(a, train, test)
        report(f"  tfidf-{a}", test.rating, p)
        print(classification_report(test.rating, p, digits=3))
