# Fake News Detection Model

A machine learning project that classifies news headlines
as real or fake using Python and Natural Language Processing (NLP).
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
3. Tokenize and pad the headlines.
4. Build an embedding matrix from GloVe word vectors.
5. Build and train the model, with early stopping.
6. Evaluate on the test set and predict new headlines.

## Project Structure

```
src/
├── config.py           # File paths and hyperparameters
├── data_loader.py      # Load the CSV and encode labels
├── text_processing.py  # Tokenize, pad and split
├── embeddings.py       # GloVe embedding matrix
├── model.py            # Conv1D + LSTM network
├── train.py            # Run the full pipeline and save the model
└── predict.py          # Classify new headlines
```

## Installation

```bash
pip install numpy pandas tensorflow scikit-learn
```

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

Classify headlines with the trained model:

```bash
python src/predict.py "Senate passes budget bill after long debate"
```

## Results

76.8% accuracy on 634 test headlines the model never saw during training
(75.6% averaged over 3 random seeds).

Cleaning apostrophes before tokenizing (`"trump’s"` → `"trump"`, `"don't"` → `"do not"`)
raised GloVe word coverage from 81.7% to 97% and test accuracy from 73.0% to 75.6%
(both averaged over 3 seeds).
