"""Multi-Modal Feature Fusion Service.

Fuses normalized clinical patient vectors with deep learning retinal embeddings.
"""

from typing import Dict, Any, Tuple
import numpy as np
from services.clinical_service import PatientClinicalData, extract_clinical_feature_vector


def create_fused_feature_vector(
    patient: PatientClinicalData,
    retinal_analysis: Dict[str, Any]
) -> np.ndarray:
    """Fuses clinical features with retinal deep learning embeddings and severity metrics.

    Combined feature representation:
    - 13 Clinical features (Age, Gender, SBP, DBP, BMI, Glucose, HbA1c, Insulin, Cholesterol,
      Smoking, Diabetes Hist, HTN Hist, Family Hist)
    - 5 Retinal class probabilities
    - 1 Continuous Retinopathy Severity Score
    - 6 Summary statistics of the 2048-d CNN bottleneck (mean, std, min, max, l2_norm, median)

    Total dimension: 25 features
    """
    clin_vec = extract_clinical_feature_vector(patient)
    
    # Retinal class probabilities
    probs_dict = retinal_analysis.get("class_probabilities", {})
    probs_vec = np.array([
        probs_dict.get(i, {}).get("probability", 0.0) / 100.0
        for i in range(5)
    ], dtype=np.float32)
    
    # Severity score
    severity_score = np.array([float(retinal_analysis.get("severity_score", 0.0))], dtype=np.float32)
    
    # Bottleneck summary statistics
    raw_feats = retinal_analysis.get("feature_vector")
    if raw_feats is not None and len(raw_feats) > 0:
        raw_arr = np.array(raw_feats, dtype=np.float32)
        feat_stats = np.array([
            float(np.mean(raw_arr)),
            float(np.std(raw_arr)),
            float(np.min(raw_arr)),
            float(np.max(raw_arr)),
            float(np.linalg.norm(raw_arr)),
            float(np.median(raw_arr))
        ], dtype=np.float32)
    else:
        feat_stats = np.zeros(6, dtype=np.float32)

    fused = np.concatenate([clin_vec, probs_vec, severity_score, feat_stats])
    return fused
