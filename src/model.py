"""Step 7: define the neural network.

An input (headline + start of the article, MAX_LENGTH = 500 words) flows
through the layers top to bottom. Sizes in brackets are for headlines only (54 words):

    500 word numbers
      -> Embedding     each number becomes its 50 GloVe numbers   -> 500 x 50  (54 x 50)
      -> Dropout       randomly hides 20% of values while training
      -> Conv1D        finds 5-word patterns ("breaking: you won't believe") -> 496 x 64  (50 x 64)
      -> MaxPooling1D  keeps the strongest signal in each group of 4         -> 124 x 64  (12 x 64)
      -> LSTM          reads the patterns in order, remembers context        -> 64
      -> Dense         squeezes everything into one number from 0 to 1       -> 1

The output is the model's confidence that the headline is REAL
(0 = surely FAKE, 1 = surely REAL), because LabelEncoder made FAKE = 0, REAL = 1.
"""
import keras  # High-level API for building neural networks (runs on TensorFlow)
from keras import layers

from config import EMBEDDING_DIM, MAX_LENGTH


def build_model(embedding_matrix):
    """Build and compile the model, using the GloVe matrix from step 6."""
    vocab_size = embedding_matrix.shape[0]  # One row per word, plus row 0 for padding

    model = keras.Sequential(
        [
            # Input: one headline = MAX_LENGTH word numbers.
            # (The tutorial passes input_length= to Embedding; Keras 3 removed that.)
            keras.Input(shape=(MAX_LENGTH,)),
            # Looks up each word number's row in the GloVe matrix.
            # trainable=False freezes it: the model uses GloVe's word meanings as they are,
            # instead of changing them to fit our small dataset.
            # Tested over 3 seeds: trainable=True gave 92.9% vs 92.3%, a difference
            # within run-to-run noise, at twice the training time, so we keep it frozen.
            # (The tutorial uses weights=[...]; in Keras 3 the matrix goes in as an initializer.)
            layers.Embedding(
                input_dim=vocab_size,
                output_dim=EMBEDDING_DIM,
                embeddings_initializer=keras.initializers.Constant(embedding_matrix),
                trainable=False,
            ),
            # While training, sets a random 20% of values to 0 each time, so the model
            # can't rely too much on any single word. This fights overfitting.
            layers.Dropout(0.2),
            # 64 "pattern detectors", each looking at 5 neighbouring words at a time.
            # relu keeps positive signals and turns negatives into 0.
            layers.Conv1D(64, 5, activation="relu"),
            # Keeps only the strongest value out of every 4, shrinking 50 positions to 12.
            # Less data to process, and small shifts in word position matter less.
            layers.MaxPooling1D(pool_size=4),
            # Reads the 12 positions in order and keeps a 64-number "memory" of what it saw,
            # so word order and context count, not just which words appear.
            layers.LSTM(64),
            # One output neuron. sigmoid turns any number into a value between 0 and 1.
            layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        # binary_crossentropy: the standard error measure for yes/no answers.
        # It punishes confident wrong answers much more than unsure ones.
        loss="binary_crossentropy",
        # adam: the method that adjusts the weights after each batch to reduce the loss.
        optimizer="adam",
        # accuracy: % of headlines classified correctly, printed while training.
        metrics=["accuracy"],
    )
    return model


# Runs only when this file is started directly (python src/model.py),
# so you can see the layers and their sizes without training.
if __name__ == "__main__":
    from data_loader import load_data
    from embeddings import build_embedding_matrix, load_glove
    from text_processing import prepare_data

    data, _ = load_data()
    X_train, _, _, _, tokenizer = prepare_data(data)
    embedding_matrix, _ = build_embedding_matrix(tokenizer.word_index, load_glove())

    model = build_model(embedding_matrix)
    model.summary()

    # Before training the weights are random, so predictions sit near 0.5 (a coin flip)
    print("Untrained predictions for 3 headlines:", model.predict(X_train[:3], verbose=0).ravel().round(3))
