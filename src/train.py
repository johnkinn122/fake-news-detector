"""Main script: runs the whole pipeline, from loading the data to saving the trained model.

Run it from the project root with:  python src/train.py
Each step lives in its own file; this script just calls them in order.
"""
import keras  # Training tools: random seed and early stopping
from sklearn.metrics import classification_report, confusion_matrix  # Detailed test results

from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TOKENIZER_PATH,
    VALIDATION_SPLIT,
)
from data_loader import load_data
from embeddings import build_embedding_matrix, load_glove
from model import build_model
from text_processing import prepare_data

# Same starting weights and same dropout pattern every run, so results can be compared
keras.utils.set_random_seed(RANDOM_STATE)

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

# --- Step 8: Train ---
# Early stopping watches the validation loss after every epoch. When it hasn't
# improved for EARLY_STOPPING_PATIENCE epochs, the model has started memorising
# the training headlines (overfitting), so training stops and the weights from
# the best epoch are put back.
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=EARLY_STOPPING_PATIENCE,
    restore_best_weights=True,
)

# validation_split takes the last 10% of the training set as a "practice exam"
# checked after every epoch. The tutorial uses the test set for this instead,
# which means the test set influences training and is no longer a fair final exam.
history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=VALIDATION_SPLIT,
    callbacks=[early_stopping],
    verbose=2,  # One line per epoch
)

best_epoch = history.history["val_loss"].index(min(history.history["val_loss"])) + 1
print(f"\nTrained {len(history.history['loss'])} epochs; best was epoch {best_epoch} (weights restored from it)")

# --- Evaluate on the test set: 634 headlines the model has never seen ---
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
train_loss, train_accuracy = model.evaluate(X_train, y_train, verbose=0)
print(f"Training accuracy: {train_accuracy:.1%}")
print(f"Test accuracy:     {test_accuracy:.1%}  <- the honest number")

# Probabilities (0 to 1) -> class 0 or 1, using 0.5 as the cut-off
y_pred = (model.predict(X_test, verbose=0).ravel() >= 0.5).astype(int)

# Rows = true label, columns = predicted label
print("\nConfusion matrix (rows = truth, columns = prediction):")
print(f"           {CLASS_NAMES[0]:>6} {CLASS_NAMES[1]:>6}")
for name, row in zip(CLASS_NAMES, confusion_matrix(y_test, y_pred)):
    print(f"  {name:<6}   {row[0]:>6} {row[1]:>6}")

# precision: when it says FAKE, how often is it right?
# recall:    of all FAKE headlines, how many did it catch?
print("\n" + classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=3))

# --- Save the model and tokenizer so predict.py can use them without retraining ---
MODELS_DIR.mkdir(exist_ok=True)
model.save(MODEL_PATH)
TOKENIZER_PATH.write_text(tokenizer.to_json(), encoding="utf-8")
print(f"Saved model to {MODEL_PATH}")
print(f"Saved tokenizer to {TOKENIZER_PATH}")
