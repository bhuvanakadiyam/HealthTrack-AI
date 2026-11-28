
import joblib
import re

from pathlib import Path


# -----------------------------------------
# 1. MODEL PATH
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "model" / "healthtrack_model.joblib"


# -----------------------------------------
# 2. LOAD TRAINED MODEL
# -----------------------------------------

def load_model():

    """
    Load the previously trained machine learning model.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Please train the model first."
        )

    return joblib.load(MODEL_PATH)


# -----------------------------------------
# 3. PREDICT POTENTIAL CONDITIONS
# -----------------------------------------

def predict_conditions(symptoms, top_n=3):

    """
    Predict potential conditions from user symptoms.

    Args:
        symptoms: User-provided symptom description.
        top_n: Number of top predictions to return.

    Returns:
        List of predicted conditions and confidence scores.
    """

    # Validate empty input
    if not isinstance(symptoms, str) or not symptoms.strip():
        raise ValueError("Please enter at least one symptom")

    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer")

    # Normalize input
    cleaned_symptoms = symptoms.strip().lower()

    # Load trained model
    model = load_model()

    # Check whether the input contains known vocabulary
    vectorizer = model.named_steps["tfidf"]

    input_words = set(
        re.findall(r"\b[a-zA-Z]+\b", cleaned_symptoms)
    )

    known_words = input_words.intersection(
        vectorizer.vocabulary_.keys()
    )

    # Handle completely unknown input
    if not known_words:
        return []

    # -------------------------------------
    # 4. GENERATE PREDICTIONS
    # -------------------------------------

    probabilities = model.predict_proba(
        [cleaned_symptoms]
    )[0]

    classes = model.classes_

    # -------------------------------------
    # 5. SORT TOP PREDICTIONS
    # -------------------------------------

    sorted_indices = probabilities.argsort()[::-1]

    results = []

    for index in sorted_indices[:min(top_n, len(classes))]:

        confidence = float(probabilities[index]) * 100

        results.append({
            "condition": str(classes[index]),
            "confidence": round(confidence, 2)
        })

    if not results:
        return []

    return results


# -----------------------------------------
# 6. TEST PREDICTION ENGINE
# -----------------------------------------

if __name__ == "__main__":

    sample_symptoms = (
        "fever cough sore throat runny nose"
    )

    print("Input symptoms:", sample_symptoms)

    try:

        predictions = predict_conditions(
            sample_symptoms,
            top_n=3
        )

        if predictions:

            print("\nTop 3 potential conditions:")

            for item in predictions:

                print(
                    f"{item['condition']} - "
                    f"{item['confidence']}%"
                )

        else:

            print(
                "Unable to predict conditions at this time"
            )

    except Exception as error:

        print("Prediction error:", error)
