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

## How the Model Works

This section follows one article from raw text to a FAKE/REAL answer.

```
article text → numbers → word meanings → patterns → context → one number (0 to 1) → FAKE or REAL
```

A neural network can only do arithmetic, so the job is to turn text into numbers that
still carry meaning, then learn which number patterns show up in fake news.

### 1. Preparing the text

This happens in [`text_processing.py`](src/text_processing.py), the same way for training and prediction.

1. **Combine headline and article.**
   `"Kerry to go to Paris in gesture of sympathy. Secretary of State John Kerry said..."`
   The headline comes first, so it is never cut off.
2. **Clean.** Curly apostrophes become straight ones, `"Kerry's"` → `"Kerry"`,
   `"don't"` → `"do not"`, so words match GloVe's spelling.
3. **Tokenize.** Each word is replaced by its number from the vocabulary learned on the training set:
   ```
   kerry  to  go  to  paris  in  gesture  of  sympathy ...
    525    3  196   3   226   4    3450   6     3451  ...
   ```
   Common words get small numbers. A word never seen in training becomes `1` (`<OOV>`, "unknown word").
4. **Pad or cut to exactly 500 numbers.** Short articles get zeros added at the end;
   long ones keep their first 500 words. Every article is now a row of 500 numbers.

### 2. Inside the model

The model is defined in [`model.py`](src/model.py). Each layer changes the shape of the data:

```
500 numbers
  → Embedding     → 500 × 50    each word becomes 50 numbers of meaning
  → Dropout       → 500 × 50    (training only) randomly hides 20%
  → Conv1D        → 496 × 64    finds 5-word patterns
  → MaxPooling1D  → 124 × 64    keeps the strongest signals
  → LSTM          →  64         reads the patterns in order, builds a summary
  → Dense         →   1         one number: how likely the article is REAL
```

**Embedding: word number → meaning.** Word number 525 says nothing by itself. This layer
looks up row 525 of the GloVe matrix and replaces it with the 50 numbers GloVe learned for
"kerry". Words with similar meanings get similar numbers: "president" and "senator" have a
similarity of 0.66, "president" and "banana" only 0.26. The layer is frozen, so the model
uses GloVe's knowledge as is.

**Dropout (training only).** Sets a random 20% of the numbers to zero each time, so the model
can't depend on any single word. When predicting, it does nothing.

**Conv1D: finding phrases.** 64 detectors, each a window 5 words wide, slide along the article
one word at a time. At each position, every detector scores how well those 5 words match its
pattern, such as "you won't believe what" or "officials said on Tuesday". Nobody tells it
which patterns to look for; it discovers useful ones during training.
A 5-word window fits in 500 − 5 + 1 = 496 positions.

**MaxPooling1D: keeping the strongest signals.** Splits the 496 positions into groups of 4
and keeps only the highest score in each. The message becomes "this pattern appeared around
here", so the exact position matters less, and the data is 4 times smaller (124 positions).

**LSTM: reading in order, with memory.** The Conv layer sees only 5 words at a time. The LSTM
reads all 124 positions from start to end and carries a running memory of 64 numbers.
Built-in "gates" decide at each step what to add to that memory, what to forget and what to
keep. At the end, those 64 numbers summarise the whole article, including the order things
appeared in.

**Dense + sigmoid: the decision.** Multiplies each of the 64 numbers by a learned weight,
adds them up plus a learned bias, and sigmoid squeezes the result into the range 0 to 1:
close to **0** means FAKE, close to **1** means REAL (LabelEncoder made FAKE = 0, REAL = 1).
0.5 or more counts as REAL; `predict.py` shows 0.93 as "REAL (93% sure)" and 0.11 as
"FAKE (89% sure)".

### 3. How it learns

This happens in [`train.py`](src/train.py). The model has **49,153 numbers it can adjust**,
called weights: 16,064 in Conv1D, 33,024 in the LSTM and 65 in Dense. The GloVe numbers are
frozen. At the start the weights are random, so every prediction is about 0.5, a coin flip.

Training repeats this loop:

1. **Take a batch of 32 articles** and predict each one.
2. **Measure how wrong it was** with *binary cross-entropy*, which punishes confident mistakes
   hardest. For an article that is truly REAL: predicting 0.9 costs 0.11, 0.5 costs 0.69,
   and 0.1 costs 2.30.
3. **Work out each weight's share of the blame** (*backpropagation*): for every weight, would
   nudging it up a little make the error smaller?
4. **Nudge every weight a little in the direction that reduces the error.** The *Adam*
   optimizer decides how big each nudge is.

Going through all **161 batches** once is one **epoch** (5,131 training articles ÷ 32, after
setting aside 570 for validation).

**When does it stop?** After each epoch, the model is checked on the 570 validation articles,
which it doesn't train on. At first the validation error falls as it learns. Later, it starts
memorising the training articles instead of learning general patterns (*overfitting*), and the
validation error rises. **Early stopping** waits 5 epochs without improvement, then stops and
restores the weights from the best epoch.

**Final exam.** Only then is the model scored on the **634 test articles** it never saw in any form.

### 4. Predicting a new article

[`predict.py`](src/predict.py):

1. Loads the saved model and the **same tokenizer**, so "kerry" is still word number 525.
2. Combines, cleans, tokenizes and pads the article to 500 numbers, exactly as in training.
3. Runs it through the 6 layers to get one number.
4. 0.5 or more means REAL, below means FAKE; the distance from 0.5 is the confidence.

### In one sentence

The model turns words into meaning-vectors (GloVe), finds short phrases typical of fake or
real news (Conv1D), reads the article in order to see how those phrases add up (LSTM), and
combines everything into one probability (Dense). It learned this by adjusting 49,153 numbers
until its mistakes on 5,131 articles got as small as possible without memorising them.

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
