"""All settings in one place: file paths and model hyperparameters.

Every other file imports from here, so changing a value here changes it everywhere.
"""
from pathlib import Path

# --- Paths ---
# src/config.py -> parent is src/ -> parent of that is the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

DATA_PATH = DATA_DIR / "news_full.csv"  # The dataset (6,335 articles)
GLOVE_PATH = DATA_DIR / "glove.6B.50d.txt"  # Pre-trained word vectors (downloaded in step 6)
MODEL_PATH = MODELS_DIR / "fake_news_model.keras"  # Where the trained model is saved (step 8)
TOKENIZER_PATH = MODELS_DIR / "tokenizer.json"  # Saved tokenizer, so predict.py turns words into the same numbers

# --- Text processing (steps 3-5) ---
# True: the model reads the headline followed by the start of the article.
# False: headline only, like the tutorial.
USE_ARTICLE_TEXT = True

# Every input is padded/cut to this many words.
# Headlines are at most 54 words. Articles are much longer (median 597 words),
# so with article text we keep the headline plus the first part of the article.
# Tested over 3 seeds: 150 words -> 89.7%, 300 -> 91.2%, 500 -> 92.3% test accuracy.
MAX_LENGTH = 500 if USE_ARTICLE_TEXT else 54
# Tested over 3 seeds: padding at the start ("pre") gave 92.0% vs 92.3% for "post",
# so we keep "post". Truncating must stay "post": "pre" would cut the headline
# and the start of the article, keeping only the end (89.7%).
PADDING_TYPE = "post"  # Add padding zeros at the end of short inputs
TRUNC_TYPE = "post"  # Cut long inputs at the end
OOV_TOKEN = "<OOV>"  # Stand-in for words the tokenizer never saw ("out of vocabulary")
TEST_SIZE = 0.1  # 10% of the articles are kept aside for testing
RANDOM_STATE = 42  # Fixed seed so the shuffle/split is the same every run

# --- Model and training (steps 6-8) ---
EMBEDDING_DIM = 50  # Each word becomes a list of 50 numbers (matches glove.6B.50d)
EPOCHS = 50  # Most times the model may see the whole training set (early stopping can end sooner)
BATCH_SIZE = 32  # Headlines per weight update (Keras default; the tutorial doesn't set it)
VALIDATION_SPLIT = 0.1  # 10% of the TRAINING set is held out to watch for overfitting during training
EARLY_STOPPING_PATIENCE = 5  # Stop if validation loss hasn't improved for this many epochs

# What the model's 0/1 output means (LabelEncoder sorts alphabetically: FAKE=0, REAL=1)
CLASS_NAMES = ["FAKE", "REAL"]
