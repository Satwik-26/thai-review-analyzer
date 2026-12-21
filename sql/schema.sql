DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS reviews;

CREATE TABLE reviews (
    review_id   INTEGER PRIMARY KEY,  -- row number in w_review_train.csv
    text        TEXT NOT NULL,
    rating      INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    split       TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
    n_chars     INTEGER NOT NULL
);

-- One row per (review, model). Only test-split reviews get predictions.
CREATE TABLE predictions (
    review_id   INTEGER NOT NULL REFERENCES reviews(review_id),
    model       TEXT NOT NULL,        -- e.g. tfidf_char_lr, wangchanberta
    pred_rating INTEGER NOT NULL,
    PRIMARY KEY (review_id, model)
);
