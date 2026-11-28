
def validate_symptoms(symptoms):
    """
    Validate the user's symptom input.
    """

    if not isinstance(symptoms, str) or not symptoms.strip():
        return False, "Please enter at least one symptom"

    return True, ""
