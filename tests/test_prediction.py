
import pytest

from utils.validation import validate_symptoms
from model.prediction import predict_conditions


def test_empty_symptoms():
    is_valid, message = validate_symptoms("")

    assert is_valid is False
    assert message == "Please enter at least one symptom"


def test_valid_symptoms():
    is_valid, message = validate_symptoms("fever and cough")

    assert is_valid is True
    assert message == ""


def test_whitespace_symptoms():
    is_valid, message = validate_symptoms("   ")

    assert is_valid is False
    assert message == "Please enter at least one symptom"


def test_unknown_symptoms():
    result = predict_conditions("xyzabc qwerty")

    assert result == []


def test_valid_prediction():
    result = predict_conditions(
        "fever cough sore throat runny nose",
        top_n=3
    )

    assert len(result) == 3

    for item in result:
        assert "condition" in item
        assert "confidence" in item
        assert isinstance(item["confidence"], float)
        assert 0 <= item["confidence"] <= 100
