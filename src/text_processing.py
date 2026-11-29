"""Steps 3-5: turn headlines into equal-length lists of numbers and split the data.

The order matters: we split first (step 5), then tokenize (step 3) and pad
(step 4) using only what the tokenizer learned from the training headlines.
prepare_data() at the bottom runs all three in that order.
"""
import re  # Regular expressions: find-and-replace patterns in text

import numpy as np  # Keras models take NumPy arrays as input
from keras.src.legacy.preprocessing.text import Tokenizer  # Maps each word to a number
from keras.utils import pad_sequences  # Pads/cuts the number lists so all headlines have the same length
from sklearn.model_selection import train_test_split  # Splits data into training and test sets

from config import (
    MAX_LENGTH,
    OOV_TOKEN,
    PADDING_TYPE,
    RANDOM_STATE,
    TEST_SIZE,
    TRUNC_TYPE,
    USE_ARTICLE_TEXT,
)


# --- Cleaning (added after step 8, raises GloVe coverage from 81.7% to about 93%) ---
def clean_text(text):
    """Rewrite a headline so its words match the way GloVe spells them.

    GloVe splits "trump's" into "trump" + "'s" and "don't" into "do" + "n't",
    so it has no entry for "trump's" or "don't". Without cleaning, those
    words get all-zero vectors and the model learns nothing from them.
    """
    text = re.sub(r"[‘’‛′]", "'", text)  # Curly apostrophes -> straight ones
    text = re.sub(r"'s\b", "", text, flags=re.IGNORECASE)  # "trump's" -> "trump"
    text = re.sub(r"n't\b", " not", text, flags=re.IGNORECASE)  # "don't" -> "do not"
    text = text.replace("'", " ")  # Other apostrophes: "we're" -> "we re"
    text = re.sub(r"[“”„–—…]", " ", text)  # Curly quotes, long dashes, "..." -> space
    return text


# --- Step 3: Tokenize ---
def fit_tokenizer(texts):
    """Build the vocabulary: give every word in `texts` its own number.

    The Tokenizer lowercases the text, strips punctuation and splits on spaces.
    It then numbers the words by how often they appear: 1 is reserved for
    OOV_TOKEN, the most common word gets 2, the next gets 3, and so on.
    0 is never used for a word, because step 4 uses 0 as padding.

    Any word the tokenizer never saw here gets the OOV_TOKEN's number
    (always 1), instead of being silently dropped. The tutorial defines
    OOV_TOKEN but forgets to pass it in, which is why we do it here.
    """
    tokenizer = Tokenizer(oov_token=OOV_TOKEN)
    tokenizer.fit_on_texts([clean_text(t) for t in texts])  # Builds the word -> number table
    return tokenizer


def texts_to_sequences(tokenizer, texts):
    """Clean each text, then replace each word with its number from the tokenizer.

    Cleaning happens here (and in fit_tokenizer) so training, testing and
    predict.py always clean text the same way.
    """
    return tokenizer.texts_to_sequences([clean_text(t) for t in texts])


# --- Step 4: Pad ---
def pad(sequences):
    """Make every sequence exactly MAX_LENGTH numbers long.

    A neural network takes input of a fixed shape, so all headlines must be
    the same length:
    - Shorter ones get 0s added at the end (padding="post").
    - Longer ones are cut at the end (truncating="post"). Headlines alone are
      at most 54 words, so none are cut. With article text (MAX_LENGTH = 500),
      more than half of the articles are cut, keeping their first 500 words.

    The tutorial leaves out maxlen, which pads to the longest headline in
    whatever list it's given. That length can change between datasets and
    then no longer matches the model, so we always pass MAX_LENGTH.

    Returns a NumPy array of shape (number of headlines, MAX_LENGTH).
    """
    return pad_sequences(
        sequences,
        maxlen=MAX_LENGTH,
        padding=PADDING_TYPE,
        truncating=TRUNC_TYPE,
    )


# --- Step 5: Split ---
def split_data(texts, labels):
    """Split headlines and labels into a training set and a test set.

    - test_size=TEST_SIZE: 10% of the articles go to the test set.
    - Shuffled: rows are mixed randomly before splitting. The tutorial just
      takes the first rows of the file as the test set, which only works if
      the file happens to be in random order.
    - random_state=RANDOM_STATE: the "random" shuffle is the same every run,
      so results can be compared fairly between runs.
    - stratify=labels: both sets keep the same FAKE/REAL ratio as the full data.

    Returns train_texts, test_texts, train_labels, test_labels.
    """
    return train_test_split(
        texts,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )


# --- Choosing what the model reads ---
def combine_text(title, text=""):
    """Join a headline and its article into one input, headline first.

    With truncating="post", anything past MAX_LENGTH words is cut from the
    end, so the model always sees the headline and the start of the article.
    """
    if not USE_ARTICLE_TEXT or not isinstance(text, str):
        return title
    return f"{title}. {text}"


def get_inputs(data):
    """Return the list of input texts for every row of the DataFrame."""
    return [combine_text(title, text) for title, text in zip(data["title"], data["text"])]


# --- Steps 3-5 together ---
def prepare_data(data):
    """Turn the loaded DataFrame into arrays the model can train on.

    "Headlines" below means whatever get_inputs() returns: the headline alone,
    or the headline plus article text when USE_ARTICLE_TEXT is True.

    1. Split the raw headlines first (step 5).
    2. Fit the tokenizer on the training headlines ONLY (step 3). If it also
       saw the test headlines, the test set would no longer be truly unseen.
       This mistake is called data leakage, and the tutorial makes it.
    3. Turn both sets into number sequences with that tokenizer and pad them (steps 3-4).
       Test headlines can contain words the tokenizer never saw; those become
       the OOV token (1), exactly like a brand-new headline would in predict.py.

    Returns X_train, X_test, y_train, y_test (NumPy arrays) and the fitted tokenizer.
    X = model inputs (padded headlines), y = answers (0 = FAKE, 1 = REAL).
    """
    train_texts, test_texts, y_train, y_test = split_data(
        get_inputs(data), data["label"].to_numpy()
    )

    tokenizer = fit_tokenizer(train_texts)

    X_train = pad(texts_to_sequences(tokenizer, train_texts))
    X_test = pad(texts_to_sequences(tokenizer, test_texts))

    return X_train, X_test, np.asarray(y_train), np.asarray(y_test), tokenizer


# Runs only when this file is started directly (python src/text_processing.py),
# so you can look at what each step does without running the whole pipeline.
if __name__ == "__main__":
    from data_loader import load_data

    data, _ = load_data()
    titles = data["title"].tolist()

    # Step 3 demo (on all headlines, just to explore the data)
    tokenizer = fit_tokenizer(titles)
    sequences = texts_to_sequences(tokenizer, titles)

    # +1 because word numbers start at 1 and 0 is reserved for padding
    print(f"Vocabulary size: {len(tokenizer.word_index) + 1} (unique words + 1 for padding)")
    print("Most common words:", list(tokenizer.word_index.items())[:10])
    print()
    for title, seq in zip(titles[:3], sequences[:3]):
        print(f"{title!r}\n -> {seq}\n")

    # A word the tokenizer never saw becomes 1 (the <OOV> token)
    print("Unknown word test:", texts_to_sequences(tokenizer, ["Zorblax wins election"]))

    lengths = [len(s) for s in sequences]
    print(f"Headline length: longest {max(lengths)} words, average {sum(lengths) / len(lengths):.1f}")

    # Step 4 demo: every headline becomes exactly MAX_LENGTH numbers
    padded = pad(sequences)
    print(f"\nPadded shape: {padded.shape} (headlines, numbers per headline)")
    print(f"{titles[2]!r}\n -> {padded[2][:15].tolist()} ... ({MAX_LENGTH} numbers in total)")

    # An input longer than MAX_LENGTH is cut to fit
    too_long = " ".join(["news"] * (MAX_LENGTH + 10))
    print(f"\n{MAX_LENGTH + 10}-word input -> {pad(texts_to_sequences(tokenizer, [too_long])).shape[1]} numbers after padding")

    # Step 5: the real pipeline (split first, tokenizer learns from training headlines only)
    X_train, X_test, y_train, y_test, train_tokenizer = prepare_data(data)
    print(f"\nTraining set: {X_train.shape[0]} articles, test set: {X_test.shape[0]} articles")
    print(f"REAL share -> training: {y_train.mean():.1%}, test: {y_test.mean():.1%}")
    print(f"Vocabulary learned from the training set only: {len(train_tokenizer.word_index) + 1}")
    oov_share = (X_test == 1).sum() / (X_test > 0).sum()
    print(f"Test-set words the tokenizer never saw (became <OOV>): {oov_share:.1%}")
