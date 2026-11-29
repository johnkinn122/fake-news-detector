"""Main script: runs the whole pipeline, from loading the data to saving the trained model.

Run it from the project root with:  python src/train.py
Each step lives in its own file; this script just calls them in order.
"""
from data_loader import load_data
from embeddings import build_embedding_matrix, load_glove
from model import build_model
from text_processing import prepare_data

# Steps 1-2: load the articles and turn FAKE/REAL into 0/1
data, label_encoder = load_data()
print(f"Loaded {len(data)} articles")

# Steps 3-5: split, then tokenize and pad the headlines
X_train, X_test, y_train, y_test, tokenizer = prepare_data(data)
print(f"Training set: {X_train.shape}, test set: {X_test.shape}")

# Step 6: look up a GloVe vector for every word in our vocabulary
embedding_matrix, found = build_embedding_matrix(tokenizer.word_index, load_glove())
print(f"Embedding matrix: {embedding_matrix.shape}, {found} of {len(tokenizer.word_index)} words found in GloVe")

# Step 7: build the Conv1D + LSTM network on top of the GloVe matrix
model = build_model(embedding_matrix)
model.summary()

# TODO step 8: train with model.fit(), check test accuracy, save model + tokenizer to models/
