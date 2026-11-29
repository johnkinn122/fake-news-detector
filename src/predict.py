"""Step 9: use the trained model to judge a new headline.

Run it from the project root with:  python src/predict.py "Some news headline"

TODO (step 9):
    - Load the saved model (MODEL_PATH) and tokenizer (TOKENIZER_PATH) from models/.
    - Tokenize and pad the headline exactly as in training (same tokenizer, same MAX_LENGTH).
    - model.predict() gives a number from 0 to 1: 0.5 or more -> REAL, below 0.5 -> FAKE.
"""
from config import MAX_LENGTH, MODEL_PATH, TOKENIZER_PATH
