---
title: Thai Review Analyzer
emoji: 🍜
colorFrom: green
colorTo: gray
sdk: static
pinned: false
short_description: Predict star ratings and complaints from Thai food reviews
---

Paste a Thai restaurant review to get a predicted star rating (1 to 5) and the complaints it mentions. It runs WangchanBERTa fine-tuned on 40,000 public Wongnai reviews entirely in the browser (8-bit ONNX via transformers.js), with a small TF-IDF model answering while it loads.

This Space is deployed automatically from https://github.com/Satwik-26/thai-review-analyzer (folder `demo/static`) whenever the checks pass on main.
