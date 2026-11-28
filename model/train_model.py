
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report
)

# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "symptoms_dataset.csv"
MODEL_PATH = BASE_DIR / "model" / "healthtrack_model.joblib"

# -----------------------------------------
# 2. LOAD AND CLEAN DATASET
# -----------------------------------------

df = pd.read_csv(DATASET_PATH)

df["symptoms"] = df["symptoms"].str.strip().str.lower()
df["condition"] = df["condition"].str.strip()

# Remove empty records
df = df.dropna(subset=["symptoms", "condition"])

df = df[
    (df["symptoms"] != "") &
    (df["condition"] != "")
]

X = df["symptoms"]
y = df["condition"]

print("Dataset loaded successfully!")
print("Total records:", len(df))
print("Unique conditions:", y.nunique())

# -----------------------------------------
# 3. SPLIT DATASET
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# -----------------------------------------
# 4. CREATE ML PIPELINE
# -----------------------------------------

model_pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])

# -----------------------------------------
# 5. TRAIN MODEL
# -----------------------------------------

print("\nTraining the machine learning model...")

model_pipeline.fit(X_train, y_train)

print("Model training completed!")

# -----------------------------------------
# 6. EVALUATE MODEL
# -----------------------------------------

y_pred = model_pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation")
print("---------------------------")

print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# -----------------------------------------
# 7. TRAIN FINAL MODEL ON FULL DATASET
# -----------------------------------------

final_model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])

final_model.fit(X, y)

# -----------------------------------------
# 8. SAVE TRAINED MODEL
# -----------------------------------------

joblib.dump(final_model, MODEL_PATH)

print("\nFinal model saved successfully!")
print("Model location:", MODEL_PATH)
