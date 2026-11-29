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
MAX_LENGTH = 54  # Every headline is padded/cut to this many words
PADDING_TYPE = "post"  # Add padding zeros at the end of short headlines
TRUNC_TYPE = "post"  # Cut long headlines at the end
OOV_TOKEN = "<OOV>"  # Stand-in for words the tokenizer never saw ("out of vocabulary")
TEST_SIZE = 0.1  # 10% of the articles are kept aside for testing
RANDOM_STATE = 42  # Fixed seed so the shuffle/split is the same every run

# --- Model and training (steps 6-8) ---
EMBEDDING_DIM = 50  # Each word becomes a list of 50 numbers (matches glove.6B.50d)
EPOCHS = 50  # How many times the model sees the whole training set
