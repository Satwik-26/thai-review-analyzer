# What the model gets wrong, and why

The fine-tuned WangchanBERTa gets 55.5% of the 4,000 test reviews exactly right (macro F1 0.556). This note looks at the other 44.5%. All numbers come from `python src/error_analysis.py`, which reads both models' test predictions from the SQLite database.

## 1. Almost every mistake is off by one star

41.4% of reviews are off by exactly one star and only 3.2% are off by two or more. Only 4 reviews out of 4,000 are off by three stars. So the model reads the tone of a review well and mostly struggles with where to draw the line between neighbouring ratings, which is hard for people too: the gap between a 3 and a 4 is a matter of taste.

| True \ Predicted | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 1 | **26** | 14 | 1 | 1 | 0 |
| 2 | 14 | **103** | 61 | 5 | 1 |
| 3 | 4 | 92 | **680** | 351 | 90 |
| 4 | 0 | 5 | 330 | **939** | 603 |
| 5 | 0 | 2 | 17 | 189 | **472** |

## 2. The class weights push predictions towards 5 stars

The model predicts 5 stars 1,166 times, but only 680 test reviews are 5-star. The biggest single error is 603 four-star reviews called five-star. This is a side effect of a deliberate choice: training used a class-weighted loss so the rare 1 and 2 star reviews would not be ignored. That worked (1-star F1 went from 0.34 to 0.61) but it also makes the model too keen on the less common 5-star class at the expense of the most common 4-star class (4-star recall is only 0.50).

On average the model over-rates 1, 2 and 3 star reviews (by 0.45, 0.33 and 0.35 stars) and under-rates 5-star ones (by 0.34). A fix that keeps the rare-class gains would be to tune the decision thresholds on the validation set, or to treat the task as ordinal regression so the model knows a 4 is closer to a 5 than to a 1.

## 3. Longer reviews are easier, but only for the transformer

| Review length (quartile) | Median characters | WangchanBERTa | TF-IDF |
|---|---|---|---|
| Shortest | 224 | 0.523 | 0.521 |
| Short | 308 | 0.549 | 0.529 |
| Long | 469 | 0.567 | 0.520 |
| Longest | 914 | 0.581 | 0.542 |

On short reviews the two models are tied. WangchanBERTa's advantage grows with length, which fits the idea that it uses context (a "but" halfway through, a verdict at the end) that a bag of character n-grams can't. Reviews were cut at 416 tokens, so very long reviews lose their ending, which is often where the verdict is.

## 4. Complaints in happy reviews pull the score down

Many 4 and 5 star reviews still mention something negative, like "a bit too sweet, but delicious". Among 4-5 star reviews, the ones with a complaint phrase are predicted 0.13 stars too low on average, against 0.04 too high for the rest. The model weighs the complaint words more than the reviewer did.

## 5. Some labels don't match the text

The four reviews that are off by three stars look more like inconsistent labels than model failures:

- A 5-star review of a hotel bar that says the view is great but the food is "really not tasty" and the set menu cost over 1,000 baht. The model says 2.
- A 5-star birthday dinner review that calls the food "ordinary, really ordinary" for the price. The model says 2.
- A 2-star review that praises the shrimp and the sauce and recommends another dish. The model says 5.
- A 1-star review whose first 200 characters praise the decor before the complaints start. The model says 4. This one is partly the model's fault, since it should catch the turn.

Star ratings also cover things the text may not mention (parking, a bad night, a friend's opinion), so some of the 44.5% can't be fixed by any model reading the text alone.

## 6. The two models make different mistakes

WangchanBERTa is right and TF-IDF wrong on 18.4% of reviews, but the reverse happens on 15.6%. Both are wrong on 28.8%. Since their errors overlap less than expected, averaging their probabilities is a cheap thing to try next.

## Next steps

1. Tune per-class thresholds on the validation set to undo the 4 to 5 shift.
2. Average the two models' probabilities.
3. Keep the first and last part of long reviews instead of only the first 416 tokens.
4. Read a sample of the biggest disagreements to estimate how much of the error is label noise.
