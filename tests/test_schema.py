import pytest
from pydantic import ValidationError

from rxparse.schema import ExtractionResult, Medication, Timings

EXAMPLE = {
    "medications": [
        {
            "drug": "Amoxicillin",
            "drug_raw_ocr": "Amoxcilin",
            "match_score": 0.91,
            "strength": "500 mg",
            "form": "capsule",
            "frequency": "1-0-1",
            "frequency_normalized": "twice daily",
            "duration": "5 days",
            "route": "oral",
        }
    ],
    "doctor": None,
    "date": None,
    "raw_text": "Cap. Amoxcilin 500mg 1-0-1 x 5 days",
    "ocr_confidence": 0.78,
    "timings_ms": {"preprocess": 0, "ocr": 0, "ner": 0},
}


def test_example_validates_and_round_trips():
    result = ExtractionResult.model_validate(EXAMPLE)
    assert result.medications[0].drug == "Amoxicillin"
    assert ExtractionResult.model_validate_json(result.model_dump_json()) == result


def test_defaults_are_empty_result():
    result = ExtractionResult()
    assert result.medications == []
    assert result.timings_ms == Timings()


def test_medication_only_requires_drug():
    assert Medication(drug="Paracetamol").strength is None


@pytest.mark.parametrize("score", [-0.1, 1.5])
def test_match_score_out_of_range_rejected(score):
    with pytest.raises(ValidationError):
        Medication(drug="X", match_score=score)


def test_ocr_confidence_out_of_range_rejected():
    with pytest.raises(ValidationError):
        ExtractionResult(ocr_confidence=1.2)


def test_negative_timing_rejected():
    with pytest.raises(ValidationError):
        Timings(ocr=-1)


def test_empty_drug_rejected():
    with pytest.raises(ValidationError):
        Medication(drug="")


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        Medication(drug="X", dose="1 tab")
