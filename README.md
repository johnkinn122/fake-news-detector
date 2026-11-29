# Fake News Detection Model

A machine learning project that aims to classify news
articles as real or fake using Python and Natural
Language Processing (NLP).

## Technologies Used

- Python
- NumPy
- pandas
- TensorFlow and Keras
- scikit-learn

## Project Workflow

1. Load and preprocess the dataset.
2. Split the data into training and testing sets.
3. Tokenize and pad the text sequences.
4. Build and train the model.
5. Evaluate the model and make predictions.

## Installation

```bash
pip install numpy pandas tensorflow scikit-learn
```

## Dataset

The dataset is not stored in this repository. Download
[news.csv](https://media.geeksforgeeks.org/wp-content/uploads/20250319152540940977/news.csv)
and save it as `data/news_full.csv`.

## Usage

Run from the project root:

```bash
python src/train.py
```
