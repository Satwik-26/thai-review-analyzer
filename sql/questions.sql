-- Business questions about the Wongnai reviews. Write each query yourself.
-- Run with: sqlite3 data/reviews.db < sql/questions.sql   (or open in VS Code / DBeaver)
-- Tables: reviews(review_id, text, rating, split, n_chars), predictions(review_id, model, pred_rating)

-- Q1. How many reviews are there per star rating, and what share of the total is each? (GROUP BY)


-- Q2. Do unhappy diners write longer reviews? Average and median length per rating. (GROUP BY, aggregates)


-- Q3. For each model, what is its accuracy on the test split? (JOIN reviews to predictions)


-- Q4. Confusion matrix for one model: count of reviews for every (true rating, predicted rating) pair. (JOIN, GROUP BY two columns)


-- Q5. Which reviews does the model get most wrong? Top 20 by |rating - pred_rating|, longest first on ties. (JOIN, ORDER BY)


-- Q6. Within each rating, rank reviews by length and show the 3 longest per rating. (window function: ROW_NUMBER() OVER (PARTITION BY ...))


-- Q7. Does the model do worse on short or long reviews? Bucket n_chars into quartiles and report accuracy per bucket. (NTILE, CASE WHEN)


-- Q8. Where do two models disagree? Reviews where tfidf_char_lr and wangchanberta predict different ratings, and who was right. (self-join or pivot with CASE)
