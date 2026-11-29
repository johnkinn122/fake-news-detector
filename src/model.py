"""Step 7: define the neural network.

TODO (step 7): build a Keras Sequential model, layer by layer:
    - Embedding: turns word numbers into GloVe vectors (frozen, trainable=False)
    - Dropout(0.2): randomly switches off 20% of values to reduce overfitting
    - Conv1D(64, 5, relu): finds short word patterns, about 5 words long
    - MaxPooling1D(4): keeps the strongest signal from each group of 4
    - LSTM(64): reads the patterns in order and remembers context
    - Dense(1, sigmoid): outputs a number from 0 (FAKE) to 1 (REAL)
    Compile with loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"].
"""
import tensorflow as tf  # Deep-learning framework used to build the model

from config import EMBEDDING_DIM, MAX_LENGTH
