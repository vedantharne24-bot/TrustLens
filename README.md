# TrustLens

Paste a product review, or a link to a page with reviews, and TrustLens says whether each one looks real or computer-generated, with a confidence score.

## How it works

1. The text is cleaned: lower case, letters only, common words removed, words cut to their stem.
2. TF-IDF turns it into 5,000 word and word-pair features.
3. Logistic regression gives the probability that it is fake.

It was trained on 40,432 labelled reviews, half real and half computer-generated. On 8,087 reviews kept out of training, it gets 89% right.

It has only seen English product reviews, so treat other kinds of text with care. A score is a hint, not proof.

## Run it

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.

- `python train_model.py` trains the model again and saves `model.pkl`.
- `python -m unittest test_app` runs the tests.

## Files

| File | What it does |
| --- | --- |
| `app.py` | Flask server and the `/predict` route |
| `text_cleaning.py` | Cleaning shared by training and predictions |
| `safe_fetch.py` | Opens review links, but refuses addresses inside your own network |
| `train_model.py` | Trains and saves the model |
| `templates/`, `static/` | The web page |
