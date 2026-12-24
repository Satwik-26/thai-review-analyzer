"""Gradio demo: paste a Thai restaurant review, get a predicted star rating and complaint tags."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))  # layout on the HF Space

import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from baseline import load
from complaints import tag

# Same model as the tfidf-char row in the README (test macro F1 0.46), trained once at startup.
# shortcut: uses the TF-IDF baseline, swap in the fine-tuned WangchanBERTa once it's pushed to the Hub.
train, _, _ = load()
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=300_000, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000, C=4, class_weight="balanced").fit(vec.fit_transform(train.text), train.rating)

EXAMPLES = [
    "อาหารไม่อร่อยเลย รอนานมาก พนักงานหน้าบึ้ง ราคาก็แพง ไม่กลับมาอีกแน่นอน",
    "ร้านสะอาด บรรยากาศดี ราคาไม่แพง ต้มยำกุ้งอร่อยมาก น้ำซุปเข้มข้น จะกลับมาอีก",
    "รสชาติโอเค แต่ปริมาณน้อยไปหน่อยสำหรับราคานี้ ที่จอดรถหายาก",
]


def predict(text):
    if not text.strip():
        return {}, "Paste a review first."
    probs = clf.predict_proba(vec.transform([text]))[0]
    stars = {f"{c} star": float(p) for c, p in zip(clf.classes_, probs)}
    tags = tag(text)
    return stars, ", ".join(tags) if tags else "No complaint keywords found"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=6, label="Thai restaurant review"),
    outputs=[gr.Label(num_top_classes=5, label="Predicted star rating"), gr.Textbox(label="Complaint tags")],
    examples=EXAMPLES,
    title="Thai Restaurant Review Analyzer",
    description="Trained on 40,000 public Wongnai reviews. Stars come from a TF-IDF model; complaint tags come from a Thai keyword list. "
    "Code: https://github.com/Satwik-26/thai-review-analyzer",
)

if __name__ == "__main__":
    demo.launch()
