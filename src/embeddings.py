"""Step 6: build the embedding matrix from pre-trained GloVe word vectors.

TODO (step 6):
    - Download glove.6B.zip from Stanford and put glove.6B.50d.txt in data/.
    - Read the file into a dict: word -> array of EMBEDDING_DIM numbers.
    - Make a matrix with one row per word in the tokenizer's vocabulary,
      filled with that word's GloVe vector (words GloVe doesn't know stay all zeros).
"""
import numpy as np  # The embedding matrix is a NumPy array

from config import EMBEDDING_DIM, GLOVE_PATH
