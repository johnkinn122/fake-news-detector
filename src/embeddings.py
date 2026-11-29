"""Step 6: build the embedding matrix from pre-trained GloVe word vectors.

What is an embedding? The tokenizer gave each word a number (e.g. "president" -> 59),
but that number says nothing about the word's meaning: 59 and 60 aren't
"similar words". An embedding replaces each word with a list of EMBEDDING_DIM
numbers (a "vector"), chosen so that words with similar meanings get similar
vectors. "president" and "senator" end up close together; "president" and
"banana" far apart.

GloVe vectors were learned by Stanford from 6 billion words of Wikipedia and
news text. Reusing them gives our model a head start: it already "knows" that
"hoax" and "fake" are related, even if our 5,701 headlines rarely show it.
"""
import numpy as np  # The embedding matrix is a NumPy array

from config import EMBEDDING_DIM, GLOVE_PATH


def load_glove(path=GLOVE_PATH):
    """Read the GloVe file into a dict: word -> vector of EMBEDDING_DIM numbers.

    Each line of the file is a word followed by its numbers, e.g.:
        the 0.418 0.24968 -0.41242 ... (50 numbers)
    The file has 400,000 words, so this takes a few seconds.
    """
    embeddings_index = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, *numbers = line.rstrip().split(" ")
            embeddings_index[word] = np.asarray(numbers, dtype="float32")
    return embeddings_index


def build_embedding_matrix(word_index, embeddings_index):
    """Make a table with one row per word in our vocabulary, holding its GloVe vector.

    Row i holds the vector of the word the tokenizer numbered i, so the
    model's Embedding layer can look up "word number -> vector" by row.
    - Row 0 is padding and stays all zeros.
    - Words GloVe doesn't know (rare names, typos, site names like
      "truthfeed") also stay all zeros. clean_text() in text_processing.py
      fixes apostrophes first, so about 97% of our words are found.

    Returns the matrix, shape (vocabulary size + 1, EMBEDDING_DIM), and how
    many of our words were found in GloVe.
    """
    vocab_size = len(word_index) + 1  # +1 for row 0 (padding)
    embedding_matrix = np.zeros((vocab_size, EMBEDDING_DIM), dtype="float32")

    found = 0
    for word, i in word_index.items():
        vector = embeddings_index.get(word)
        if vector is not None:
            embedding_matrix[i] = vector
            found += 1

    return embedding_matrix, found


# Runs only when this file is started directly (python src/embeddings.py),
# so you can see what the GloVe vectors look like.
if __name__ == "__main__":
    from data_loader import load_data
    from text_processing import prepare_data

    print("Loading GloVe...")
    embeddings_index = load_glove()
    print(f"GloVe words: {len(embeddings_index):,}, numbers per word: {len(embeddings_index['the'])}")
    print(f"'president' -> {[round(float(x), 3) for x in embeddings_index['president'][:5]]} ... (first 5 of 50)")

    # Similar meanings -> similar vectors. Cosine similarity: 1 = same direction, 0 = unrelated.
    def similarity(a, b):
        va, vb = embeddings_index[a], embeddings_index[b]
        return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))

    for a, b in [("president", "senator"), ("fake", "hoax"), ("president", "banana")]:
        print(f"similarity({a!r}, {b!r}) = {similarity(a, b):.2f}")

    data, _ = load_data()
    _, _, _, _, tokenizer = prepare_data(data)
    embedding_matrix, found = build_embedding_matrix(tokenizer.word_index, embeddings_index)

    total = len(tokenizer.word_index)
    print(f"\nEmbedding matrix shape: {embedding_matrix.shape} (words + padding row, numbers per word)")
    print(f"Our words found in GloVe: {found:,} of {total:,} ({found / total:.1%})")
    missing = [w for w in tokenizer.word_index if w not in embeddings_index]
    print("Some words GloVe doesn't know (their rows stay zero):", missing[:10])
