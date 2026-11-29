"""Steps 3-5: turn headlines into equal-length lists of numbers and split the data.

TODO (step 3): tokenize the headlines
    - Create a Tokenizer with oov_token=OOV_TOKEN and fit it on the training headlines.
    - texts_to_sequences() turns each headline into a list of word numbers.

TODO (step 4): pad the sequences
    - pad_sequences(..., maxlen=MAX_LENGTH, padding=PADDING_TYPE, truncating=TRUNC_TYPE)
      so every headline has exactly MAX_LENGTH numbers.

TODO (step 5): split into training and test sets
    - train_test_split(..., test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels)
      shuffles first, unlike the tutorial, which takes rows in file order.
"""
from keras.src.legacy.preprocessing.text import Tokenizer  # Maps each word to a number
from keras.utils import pad_sequences  # Pads/cuts the number lists so all headlines have the same length
from sklearn.model_selection import train_test_split  # Splits data into training and test sets

from config import MAX_LENGTH, OOV_TOKEN, PADDING_TYPE, RANDOM_STATE, TEST_SIZE, TRUNC_TYPE
