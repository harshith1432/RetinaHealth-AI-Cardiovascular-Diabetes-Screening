"""Clinical Data Validation and Feature Processing Service (Retina-First Compatible).

Defines schemas, medical range validation, and structured clinical feature representations.
Supports Retina-First screening where manual biomarker inputs are optional.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Tuple, Optional, List
import numpy as np


# Medically validated reference bounds and defaults (All optional for Retina-First screening)
CLINICAL_BOUNDS = {
    "age": {"min": 1, "max": 120, "default": 50.0, "unit": "years", "required": False},
    "sbp": {"min": 60, "max": 260, "default": 120.0, "unit": "mmHg", "required": False},
    "dbp": {"min": 35, "max": 160, "default": 80.0, "unit": "mmHg", "required": False},
    "bmi": {"min": 10.0, "max": 75.0, "default": 24.5, "unit": "kg/m²", "required": False},
    "glucose": {"min": 40.0, "max": 600.0, "default": 95.0, "unit": "mg/dL", "required": False},
    "hba1c": {"min": 3.5, "max": 20.0, "default": 5.4, "unit": "%", "required": False},
    "insulin": {"min": 0.0, "max": 600.0, "default": 12.0, "unit": "µIU/mL", "required": False},
    "cholesterol": {"min": 70.0, "max": 600.0, "default": 190.0, "unit": "mg/dL", "required": False},
}


@dataclass
class PatientClinicalData:
    patient_id: str = "P-1001"
    patient_name: str = "Anonymous Patient"
    age: float = 50.0
    gender: str = "Male"
    sbp: float = 120.0
    dbp: float = 80.0
    bmi: float = 24.5
    glucose: float = 95.0
    hba1c: float = 5.4
    insulin: float = 12.0
    cholesterol: float = 190.0
    smoking: bool = False
    diabetes_history: bool = False
    hypertension_history: bool = False
    family_history: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_boolean(val: Any) -> bool:
    """Safely convert various frontend boolean representations to bool."""
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    val_str = str(val).strip().lower()
    return val_str in ("true", "1", "yes", "on", "t", "y")


def extract_clinical_feature_vector(patient: PatientClinicalData) -> np.ndarray:
    """Extracts a 13-dimensional feature array matching clinical evaluation standards."""
    is_male = 1.0 if str(patient.gender).lower() == "male" else 0.0
    return np.array([
        float(patient.age),
        float(is_male),
        float(patient.sbp),
        float(patient.dbp),
        float(patient.bmi),
        float(patient.glucose),
        float(patient.hba1c),
        float(patient.insulin),
        float(patient.cholesterol),
        1.0 if patient.smoking else 0.0,
        1.0 if patient.diabetes_history else 0.0,
        1.0 if patient.hypertension_history else 0.0,
        1.0 if patient.family_history else 0.0,
    ], dtype=np.float32)


def validate_and_parse_patient_data(form_data: Dict[str, Any]) -> Tuple[Optional[PatientClinicalData], List[str]]:
    """Validates raw request/form data against clinical ranges.

    Returns:
        Tuple of (PatientClinicalData instance or None, list of error messages)
    """
    errors: List[str] = []
    parsed_values: Dict[str, Any] = {}

    # Patient ID
    raw_pid = form_data.get("patient_id") or form_data.get("patientId")
    parsed_values["patient_id"] = str(raw_pid).strip() if raw_pid else f"PAT_{np.random.randint(1000, 9999)}"

    # Patient Name
    raw_name = form_data.get("patient_name") or form_data.get("patientName") or form_data.get("name")
    parsed_values["patient_name"] = str(raw_name).strip() if raw_name else "Anonymous Patient"

    # Gender
    raw_gender = form_data.get("gender", "Male")
    if raw_gender:
        raw_gender = str(raw_gender).strip().capitalize()
        if raw_gender not in ("Male", "Female", "Other"):
            raw_gender = "Male"
    else:
        raw_gender = "Male"
    parsed_values["gender"] = raw_gender

    # Numeric fields validation
    for field_name, meta in CLINICAL_BOUNDS.items():
        raw_val = form_data.get(field_name)
        if raw_val is None or str(raw_val).strip() == "":
            parsed_values[field_name] = meta["default"]
            continue

        try:
            num_val = float(raw_val)
            if num_val < meta["min"] or num_val > meta["max"]:
                errors.append(
                    f"{field_name.upper()} value ({num_val} {meta['unit']}) is outside medically plausible range "
                    f"[{meta['min']} - {meta['max']} {meta['unit']}]."
                )
            else:
                parsed_values[field_name] = num_val
        except (ValueError, TypeError):
            errors.append(f"Invalid numeric input for '{field_name.upper()}': received '{raw_val}'.")

    # Hemodynamic check if both SBP and DBP were provided
    if "sbp" in parsed_values and "dbp" in parsed_values:
        if parsed_values["sbp"] <= parsed_values["dbp"]:
            errors.append("Systolic BP (SBP) must be strictly higher than Diastolic BP (DBP).")

    # Boolean history fields
    parsed_values["smoking"] = parse_boolean(form_data.get("smoking", False))
    parsed_values["diabetes_history"] = parse_boolean(form_data.get("diabetes_history", False))
    parsed_values["hypertension_history"] = parse_boolean(form_data.get("hypertension_history", False))
    parsed_values["family_history"] = parse_boolean(form_data.get("family_history", False))

    if errors:
        return None, errors

    return PatientClinicalData(**parsed_values), []
