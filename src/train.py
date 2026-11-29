"""Main script: runs the whole pipeline, from loading the data to saving the trained model.

Run it from the project root with:  python src/train.py
Each step lives in its own file; this script just calls them in order.
"""
from data_loader import load_data

# Steps 1-2: load the articles and turn FAKE/REAL into 0/1
data, label_encoder = load_data()
print(f"Loaded {len(data)} articles")

# TODO steps 3-5 (text_processing.py): tokenize, pad and split the headlines
# TODO step 6 (embeddings.py): build the GloVe embedding matrix
# TODO step 7 (model.py): build the model
# TODO step 8: train with model.fit(), check test accuracy, save model + tokenizer to models/
