# Fake News Detection Model

A machine learning project that classifies news articles
as real or fake using Python and Natural Language Processing (NLP).
The model reads each article's headline plus its first 500 words.
It uses pre-trained GloVe word vectors with a Conv1D + LSTM neural network,
based on the GeeksforGeeks tutorial
[Fake News Detection Model using TensorFlow in Python](https://www.geeksforgeeks.org/nlp/fake-news-detection-model-using-tensorflow-in-python/).

## Technologies Used

- Python
- NumPy
- pandas
- TensorFlow and Keras
- scikit-learn

## Project Workflow

1. Load the dataset and encode the labels (FAKE = 0, REAL = 1).
2. Split into training and test sets (shuffled, 90/10).
3. Join each headline with its article text, then tokenize and pad (500 words).
4. Build an embedding matrix from GloVe word vectors.
5. Build and train the model, with early stopping.
6. Evaluate on the test set and predict new articles.

## Project Structure

```
src/
├── config.py           # File paths and hyperparameters
├── data_loader.py      # Load the CSV and encode labels
├── text_processing.py  # Tokenize, pad and split
├── embeddings.py       # GloVe embedding matrix
├── model.py            # Conv1D + LSTM network
├── train.py            # Run the full pipeline and save the model
└── predict.py          # Classify new articles
```

## Installation

Requires Python 3.14. Install the exact library versions the project was tested with:

```bash
pip install -r requirements.txt
```

The code uses Keras's legacy `Tokenizer` (`keras.src.legacy`), which is not part of
Keras's public API and may change in other versions, so the versions are pinned.

## Data

The data files are not stored in this repository. Put both in `data/`:

1. **Dataset:** download
   [news.csv](https://media.geeksforgeeks.org/wp-content/uploads/20250319152540940977/news.csv)
   and save it as `data/news_full.csv`.
2. **GloVe vectors:** download
   [glove.6B.zip](https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip)
   (822 MB) and extract `glove.6B.50d.txt` into `data/`.

## Usage

Run from the project root.

Train the model (saves it to `models/`):

```bash
python src/train.py
```

Classify an article with the trained model:

```bash
python src/predict.py "Headline" --text-file article.txt   # headline + article text from a file
python src/predict.py "Headline" --text "Article text..."  # headline + article text typed in
python src/predict.py "Headline"                           # headline only (less reliable)
python src/predict.py                                      # demo on 5 test-set articles
```

To go back to headlines only (like the tutorial), set `USE_ARTICLE_TEXT = False`
in `src/config.py` and retrain.

## Results

Test accuracy on 634 articles the model never saw during training,
averaged over 3 random seeds:

| Model reads | Test accuracy |
|---|---|
| Headline only | 73.0% |
| Headline only, with apostrophe cleaning | 75.6% |
| Headline + first 150 words of the article | 89.7% |
| Headline + first 300 words | 91.2% |
| **Headline + first 500 words (final model)** | **92.3%** |

The saved model (seed 42) scores 90.5%; single runs range from about 90% to 93%.

- **Apostrophe cleaning** (`"trump’s"` → `"trump"`, `"don't"` → `"do not"`) lets GloVe
  recognise more words: headline vocabulary coverage rose from 81.7% to 97%.
- **Article text** adds the biggest gain. The tutorial loads the text but only uses headlines.

Changes tried on the final model that did **not** clearly help, so they were not kept
(same 3 seeds):

| Change | Test accuracy |
|---|---|
| Padding at the start instead of the end | 92.0% |
| Padding and cutting at the start (loses the headline) | 89.7% |
| Trainable GloVe embeddings (twice the training time) | 92.9% (within noise) |

**Limitations:** the dataset is US political news from around 2016, so the model
learns the style of that era's fake and real outlets. It does not check facts.
