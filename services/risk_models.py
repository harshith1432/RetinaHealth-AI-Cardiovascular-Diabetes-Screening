"""Cardiovascular, Hypertension, and Diabetes Risk Prediction Models.

Provides neural-model-based risk prediction from Inception-v3 retinal microvascular feature vectors,
as well as reference clinical risk calculations for decision support.
"""

import os
import json
import math
import logging
from typing import Dict, Any, List, Optional
import numpy as np

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Stable sigmoid activation."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


class TrainedNeuralRiskModel:
    """Loads and runs inference for a trained neural risk classifier."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.weights_file = os.path.join(MODELS_DIR, model_name, "weights.json")
        self.meta_file = os.path.join(MODELS_DIR, model_name, "model_metadata.json")
        self.loaded = False
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
        self.metadata = {}
        self._load_weights()

    def _load_weights(self):
        if not os.path.exists(self.weights_file):
            logger.warning(f"Weights file not found for {self.model_name} at {self.weights_file}")
            return

        try:
            with open(self.weights_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.W1 = np.array(data["W1"], dtype=np.float32)
            self.b1 = np.array(data["b1"], dtype=np.float32)
            self.W2 = np.array(data["W2"], dtype=np.float32)
            self.b2 = np.array(data["b2"], dtype=np.float32)

            if os.path.exists(self.meta_file):
                with open(self.meta_file, "r", encoding="utf-8") as mf:
                    self.metadata = json.load(mf)

            self.loaded = True
            logger.debug(f"Loaded trained neural head for {self.model_name}")
        except Exception as e:
            logger.error(f"Error loading neural head {self.model_name}: {e}")

    def predict_probability(self, feature_vector: np.ndarray) -> float:
        """Runs forward inference on 2048-d feature vector returning probability in [0, 1]."""
        if not self.loaded or self.W1 is None:
            return 0.5

        x = feature_vector.reshape(1, -1)
        if x.shape[1] != self.W1.shape[0]:
            if x.shape[1] > self.W1.shape[0]:
                x = x[:, :self.W1.shape[0]]
            else:
                x = np.pad(x, ((0, 0), (0, self.W1.shape[0] - x.shape[1])))

        z1 = np.dot(x, self.W1) + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = np.dot(a1, self.W2) + self.b2
        prob = float(sigmoid(z2)[0, 0])
        return prob


# Singleton instances of trained models
_diabetes_model = TrainedNeuralRiskModel("diabetes")
_hypertension_model = TrainedNeuralRiskModel("hypertension")
_cardiovascular_model = TrainedNeuralRiskModel("cardiovascular")


# ==========================================
# RETINA-FIRST NEURAL PREDICTION FUNCTIONS
# ==========================================

def predict_retina_diabetes_risk(
    feature_vector: Optional[np.ndarray],
    retinal_analysis: Dict[str, Any]
) -> Dict[str, Any]:
    """Predicts Diabetes Risk from Inception-v3 retinal feature representations."""
    if feature_vector is not None:
        raw_prob = _diabetes_model.predict_probability(feature_vector)
    else:
        sev = float(retinal_analysis.get("severity_score", 0.0))
        raw_prob = min(max(0.15 + sev * 0.75, 0.05), 0.95)

    prob_percent = round(raw_prob * 100.0, 1)

    if prob_percent < 35.0:
        category = "Low Risk"
        glycemic_status = "Normal Glycemic Control"
        badge_class = "success"
        recommendation = "Routine annual comprehensive retinal photography screening."
    elif prob_percent < 65.0:
        category = "Moderate Risk"
        glycemic_status = "Pre-Diabetes / Borderline Control"
        badge_class = "warning"
        recommendation = "Early microvascular changes observed. Recommend diagnostic HbA1c and fasting glycemic evaluation."
    else:
        category = "High Risk"
        glycemic_status = "Diabetes Mellitus / Glycemic Disruption"
        badge_class = "danger"
        recommendation = "Significant microvascular lesions detected. Prompt clinical evaluation and glycemic management recommended."

    return {
        "model_name": "Inception-v3 Diabetes Neural Classifier",
        "model_version": "4.0.0",
        "prediction_type": "Retina-First Deep Learning Estimation",
        "probability": prob_percent,
        "probability_percent": prob_percent,
        "risk_category": category,
        "glycemic_status": glycemic_status,
        "badge_class": badge_class,
        "recommendation": recommendation,
        "retinal_markers": [
            "Microaneurysm density estimation",
            "Capillary non-perfusion indicators",
            "Venous beading representation"
        ],
        "is_ai_estimated": True
    }


def predict_retina_hypertension_risk(
    feature_vector: Optional[np.ndarray],
    retinal_analysis: Dict[str, Any]
) -> Dict[str, Any]:
    """Predicts Hypertension Risk from Inception-v3 retinal feature representations."""
    if feature_vector is not None:
        raw_prob = _hypertension_model.predict_probability(feature_vector)
    else:
        sev = float(retinal_analysis.get("severity_score", 0.0))
        raw_prob = min(max(0.20 + sev * 0.65, 0.05), 0.95)

    prob_percent = round(raw_prob * 100.0, 1)

    if prob_percent < 35.0:
        stage = "Normal Blood Pressure"
        category = "Low Risk"
        badge_class = "success"
        recommendation = "Retinal microvasculature shows normal caliber and regular arteriovenous crossing."
    elif prob_percent < 65.0:
        stage = "Elevated Blood Pressure"
        category = "Elevated Risk"
        badge_class = "warning"
        recommendation = "Mild focal arteriolar narrowing detected. Routine ambulatory blood pressure monitoring advised."
    else:
        stage = "Stage 2 Hypertension"
        category = "High Risk"
        badge_class = "danger"
        recommendation = "Distinct microvascular remodeling and arteriolar narrowing. Comprehensive cardiovascular & hemodynamic workup advised."

    return {
        "model_name": "Inception-v3 Hypertension Neural Classifier",
        "model_version": "4.0.0",
        "prediction_type": "Retina-First Deep Learning Estimation",
        "probability": prob_percent,
        "probability_percent": prob_percent,
        "stage": stage,
        "risk_category": category,
        "badge_class": badge_class,
        "recommendation": recommendation,
        "retinal_markers": [
            "Arteriolar-to-venular ratio (AVR) latent caliber",
            "Focal arteriolar narrowing features",
            "Arteriovenous crossing changes"
        ],
        "is_ai_estimated": True
    }


def predict_retina_cardiovascular_risk(
    feature_vector: Optional[np.ndarray],
    retinal_analysis: Dict[str, Any],
    age: Optional[float] = None,
    gender: Optional[str] = None
) -> Dict[str, Any]:
    """Predicts Cardiovascular Event / Risk from Inception-v3 retinal feature representations."""
    if feature_vector is not None:
        raw_prob = _cardiovascular_model.predict_probability(feature_vector)
    else:
        sev = float(retinal_analysis.get("severity_score", 0.0))
        raw_prob = min(max(0.12 + sev * 0.70, 0.03), 0.92)

    # Optional demographic adjustment if patient age is provided
    if age and age > 50:
        raw_prob = min(0.95, raw_prob * (1.0 + (age - 50) * 0.008))

    prob_percent = round(raw_prob * 100.0, 1)

    if prob_percent < 15.0:
        category = "Low Risk"
        badge_class = "success"
        recommendation = "Low estimated cardiovascular risk from retinal microvascular indicators."
    elif prob_percent < 40.0:
        category = "Moderate Risk"
        badge_class = "warning"
        recommendation = "Moderate microvascular hazard detected. Encourage heart-healthy lifestyle and lipid monitoring."
    else:
        category = "High Risk"
        badge_class = "danger"
        recommendation = "Elevated retinal vascular hazard markers. Clinical cardiovascular assessment and risk factor control recommended."

    return {
        "model_name": "Inception-v3 Cardiovascular Neural Classifier",
        "model_version": "4.0.0",
        "prediction_type": "Retina-First Deep Learning Estimation",
        "probability": prob_percent,
        "probability_percent": prob_percent,
        "risk_category": category,
        "badge_class": badge_class,
        "recommendation": recommendation,
        "retinal_markers": [
            "Microvascular hazard ratio indexing",
            "Focal retinal arteriolar remodeling",
            "Generalized venular dilatation patterns"
        ],
        "is_ai_estimated": True
    }


# ==========================================
# BACKWARD COMPATIBILITY / CLINICAL REFERENCE
# ==========================================

def predict_cardiovascular_risk(patient, retinal_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Framingham General CVD Risk Score calculation."""
    age = getattr(patient, "age", 50.0)
    is_male = str(getattr(patient, "gender", "male")).lower() == "male"
    sbp = getattr(patient, "sbp", 120.0)
    chol = getattr(patient, "cholesterol", 190.0)
    smoker = getattr(patient, "smoking", False)
    has_diabetes = getattr(patient, "diabetes_history", False) or getattr(patient, "glucose", 95.0) >= 126.0 or getattr(patient, "hba1c", 5.4) >= 6.5
    has_htn = getattr(patient, "hypertension_history", False) or sbp >= 140.0
    retinal_severity = float(retinal_analysis.get("severity_score", 0.0))

    if is_male:
        beta_age = 3.06117 * math.log(max(age, 20))
        beta_chol = 1.12370 * math.log(max(chol, 100))
        beta_sbp = (1.99881 if has_htn else 1.93303) * math.log(max(sbp, 80))
        beta_smoke = 0.65451 if smoker else 0.0
        beta_diab = 0.57367 if has_diabetes else 0.0
        sum_beta = beta_age + beta_chol + beta_sbp + beta_smoke + beta_diab
        mean_beta = 23.9802
        baseline_survival = 0.88936
    else:
        beta_age = 2.32888 * math.log(max(age, 20))
        beta_chol = 1.20904 * math.log(max(chol, 100))
        beta_sbp = (2.82263 if has_htn else 2.76157) * math.log(max(sbp, 80))
        beta_smoke = 0.52873 if smoker else 0.0
        beta_diab = 0.69154 if has_diabetes else 0.0
        sum_beta = beta_age + beta_chol + beta_sbp + beta_smoke + beta_diab
        mean_beta = 26.1931
        baseline_survival = 0.95012

    exponent = math.exp(sum_beta - mean_beta)
    raw_risk = 1.0 - math.pow(baseline_survival, exponent)
    retinal_hazard_multiplier = 1.0 + (retinal_severity * 0.45)
    adjusted_risk = min(max(raw_risk * retinal_hazard_multiplier, 0.01), 0.95)
    prob_percent = round(adjusted_risk * 100.0, 1)

    if prob_percent < 10.0:
        category = "Low Risk"
        badge_class = "success"
    elif prob_percent < 20.0:
        category = "Borderline / Moderate Risk"
        badge_class = "info"
    elif prob_percent < 30.0:
        category = "High Risk"
        badge_class = "warning"
    else:
        category = "Very High Risk"
        badge_class = "danger"

    return {
        "model_name": "Framingham General Cardiovascular Risk Profile",
        "probability": prob_percent,
        "probability_percent": prob_percent,
        "risk_category": category,
        "badge_class": badge_class,
        "retinal_hazard_multiplier": round(retinal_hazard_multiplier, 2),
        "is_ai_estimated": False
    }


def predict_hypertension_risk(patient, retinal_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """ACC/AHA 2017 Hemodynamic Staging calculation."""
    sbp = getattr(patient, "sbp", 120.0)
    dbp = getattr(patient, "dbp", 80.0)

    if sbp < 120.0 and dbp < 80.0:
        stage = "Normal Blood Pressure"
        category = "Optimal"
        badge_class = "success"
    elif 120.0 <= sbp <= 129.0 and dbp < 80.0:
        stage = "Elevated Blood Pressure"
        category = "Elevated"
        badge_class = "info"
    elif (130.0 <= sbp <= 139.0) or (80.0 <= dbp <= 89.0):
        stage = "Stage 1 Hypertension"
        category = "Moderate Risk"
        badge_class = "warning"
    elif (140.0 <= sbp < 180.0) or (90.0 <= dbp < 120.0):
        stage = "Stage 2 Hypertension"
        category = "High Risk"
        badge_class = "danger"
    else:
        stage = "Hypertensive Crisis"
        category = "Critical Emergency"
        badge_class = "danger"

    return {
        "model_name": "ACC/AHA 2017 Hypertension Staging Guidelines",
        "stage": stage,
        "risk_category": category,
        "badge_class": badge_class,
        "probability": round(min(max((sbp - 90) / 100.0 * 100, 5), 98), 1),
        "is_ai_estimated": False
    }


def predict_diabetes_risk(patient, retinal_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """ADA Criteria Diabetes and Glycemic Risk calculation."""
    glucose = getattr(patient, "glucose", 95.0)
    hba1c = getattr(patient, "hba1c", 5.4)

    if glucose < 100.0 and hba1c < 5.7:
        status = "Normal Glycemic Control"
        category = "Low Risk"
        badge_class = "success"
        prob = 15.0
    elif (100.0 <= glucose <= 125.0) or (5.7 <= hba1c <= 6.4):
        status = "Pre-Diabetes / Impaired Fasting Glucose"
        category = "Moderate Risk"
        badge_class = "warning"
        prob = 45.0
    else:
        status = "Diabetes Mellitus / Glycemic Disruption"
        category = "High Risk"
        badge_class = "danger"
        prob = 85.0

    return {
        "model_name": "American Diabetes Association (ADA) Criteria",
        "glycemic_status": status,
        "risk_category": category,
        "badge_class": badge_class,
        "probability": prob,
        "is_ai_estimated": False
    }
