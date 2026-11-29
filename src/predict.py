"""Step 9: use the trained model to judge a news article.

Run it from the project root (after python src/train.py has saved the model):
    python src/predict.py "Headline" --text-file article.txt   # headline + article from a file
    python src/predict.py "Headline" --text "Article text..."  # headline + article typed in
    python src/predict.py "Headline"                           # headline only (less accurate)
    python src/predict.py                                      # demo on 5 test-set articles
"""
import argparse
import sys
from pathlib import Path

import keras  # Loads the saved model
from keras.src.legacy.preprocessing.text import tokenizer_from_json  # Loads the saved tokenizer

from config import CLASS_NAMES, MODEL_PATH, TOKENIZER_PATH, USE_ARTICLE_TEXT
from text_processing import combine_text, pad, texts_to_sequences


def load_artifacts():
    """Load the model and tokenizer that train.py saved in models/."""
    if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists():
        sys.exit("No trained model found in models/. Run  python src/train.py  first.")
    model = keras.models.load_model(MODEL_PATH)
    tokenizer = tokenizer_from_json(TOKENIZER_PATH.read_text(encoding="utf-8"))
    return model, tokenizer


def predict(inputs, model, tokenizer):
    """Return (label, confidence) for each input text.

    Each input must be built the same way as in training: combine_text(title, text).
    It then goes through the same steps as in training: the SAME tokenizer
    (so every word gets the same number as before) and the same padding to
    MAX_LENGTH. A new tokenizer here would give words different numbers,
    and the model's answers would be meaningless.
    """
    X = pad(texts_to_sequences(tokenizer, inputs))
    probabilities = model.predict(X, verbose=0).ravel()  # Chance each input is REAL (0 to 1)

    results = []
    for p in probabilities:
        is_real = p >= 0.5
        label = CLASS_NAMES[int(is_real)]
        confidence = p if is_real else 1 - p  # How sure it is of the label it picked
        results.append((label, float(confidence)))
    return results


def demo(model, tokenizer):
    """Predict 5 articles from the test set (never seen in training) and show the true answer."""
    from data_loader import load_data
    from text_processing import get_inputs, split_data

    data, _ = load_data()
    _, test_inputs, _, test_labels = split_data(get_inputs(data), data["label"].to_numpy())
    inputs, truths = test_inputs[:5], test_labels[:5]

    for text, truth, (label, confidence) in zip(inputs, truths, predict(inputs, model, tokenizer)):
        mark = "right" if label == CLASS_NAMES[truth] else "WRONG"
        print(f"{label} ({confidence:.0%} sure, truly {CLASS_NAMES[truth]}, {mark}): {text[:90]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify a news article as FAKE or REAL.")
    parser.add_argument("headline", nargs="?", help="The article's headline")
    parser.add_argument("--text", default="", help="The article text")
    parser.add_argument("--text-file", type=Path, help="A .txt file holding the article text")
    args = parser.parse_args()

    model, tokenizer = load_artifacts()

    if args.headline is None:
        demo(model, tokenizer)
        sys.exit()

    text = args.text_file.read_text(encoding="utf-8") if args.text_file else args.text
    if USE_ARTICLE_TEXT and not text:
        print("Note: the model was trained on headline + article text; "
              "with the headline alone its answer is less reliable.\n")

    [(label, confidence)] = predict([combine_text(args.headline, text)], model, tokenizer)
    print(f"{label} ({confidence:.0%} sure): {args.headline}")
