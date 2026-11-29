"""Step 9: use the trained model to judge new headlines.

Run it from the project root (after python src/train.py has saved the model):
    python src/predict.py "Some news headline" "Another headline"
With no headlines given, it runs a few examples.
"""
import sys

import keras  # Loads the saved model
from keras.src.legacy.preprocessing.text import tokenizer_from_json  # Loads the saved tokenizer

from config import CLASS_NAMES, MODEL_PATH, TOKENIZER_PATH
from text_processing import pad, texts_to_sequences


def load_artifacts():
    """Load the model and tokenizer that train.py saved in models/."""
    if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists():
        sys.exit("No trained model found in models/. Run  python src/train.py  first.")
    model = keras.models.load_model(MODEL_PATH)
    tokenizer = tokenizer_from_json(TOKENIZER_PATH.read_text(encoding="utf-8"))
    return model, tokenizer


def predict(headlines, model, tokenizer):
    """Return (label, confidence) for each headline.

    The headlines go through exactly the same steps as in training: the SAME
    tokenizer (so every word gets the same number as before) and the same
    padding to MAX_LENGTH. Using a new tokenizer here would give words
    different numbers, and the model's answers would be meaningless.
    """
    X = pad(texts_to_sequences(tokenizer, headlines))
    probabilities = model.predict(X, verbose=0).ravel()  # Chance each headline is REAL (0 to 1)

    results = []
    for p in probabilities:
        is_real = p >= 0.5
        label = CLASS_NAMES[int(is_real)]
        confidence = p if is_real else 1 - p  # How sure it is of the label it picked
        results.append((label, float(confidence)))
    return results


if __name__ == "__main__":
    headlines = sys.argv[1:] or [
        "Karry to go to France in gesture of sympathy",  # The tutorial's example
        "Obama signs new trade agreement with Japan",
        "BREAKING: Hillary's secret email scandal EXPOSED, you won't believe what they found",
    ]

    model, tokenizer = load_artifacts()
    for headline, (label, confidence) in zip(headlines, predict(headlines, model, tokenizer)):
        print(f"{label} ({confidence:.0%} sure): {headline}")
