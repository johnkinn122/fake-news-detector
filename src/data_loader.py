"""Steps 1-2: load the dataset and turn the labels into numbers."""
import pandas as pd  # Loads the dataset into a table (DataFrame)
from sklearn import preprocessing  # LabelEncoder turns "FAKE"/"REAL" labels into 0/1

from config import DATA_PATH


def load_data(path=DATA_PATH):
    """Read the CSV, drop the ID column and encode the labels.

    Returns the cleaned DataFrame (columns: title, text, label) and the
    fitted LabelEncoder, which remembers which number means FAKE or REAL.
    """
    # --- Step 1: Load the dataset ---
    data = pd.read_csv(path)

    # The first column ("Unnamed: 0") is just an article ID. It says nothing about
    # whether the news is fake, so the model doesn't need it.
    data = data.drop(columns=["Unnamed: 0"])

    # --- Step 2: Turn the labels into numbers ---
    # Models only work with numbers, so "FAKE"/"REAL" must become 0/1.
    # LabelEncoder sorts the labels alphabetically, so FAKE -> 0 and REAL -> 1.
    # (The tutorial's comment says the opposite; this is the real mapping.)
    label_encoder = preprocessing.LabelEncoder()
    data["label"] = label_encoder.fit_transform(data["label"])

    return data, label_encoder


# Runs only when this file is started directly (python src/data_loader.py),
# not when another file imports load_data. Handy for checking this step alone.
if __name__ == "__main__":
    data, label_encoder = load_data()
    print(data.shape)  # (rows, columns) -> should be (6335, 3)
    print(data.head())  # First 5 rows, to check the data loaded correctly
    print(dict(zip(label_encoder.classes_, range(len(label_encoder.classes_)))))  # {'FAKE': 0, 'REAL': 1}
    print(data["label"].value_counts())  # How many of each class
