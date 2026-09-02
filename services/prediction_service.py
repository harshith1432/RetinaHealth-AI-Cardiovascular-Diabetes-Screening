"""Central Prediction Service Orchestrator (Retina-First Architecture).

Coordinates image validation, EM segmentation, Inception-v3 deep feature extraction (2048-d),
dedicated neural prediction models, and generates clear, patient-friendly plain-language summaries.
"""

import os
import logging
from typing import Dict, Any, Tuple, Optional, List
from services.clinical_service import (
    PatientClinicalData,
    validate_and_parse_patient_data
)
from services.retinal_service import (
    analyze_retinal_image,
    validate_image_file
)
from services.clustering_service import segment_and_cluster_image
from services.fusion_service import create_fused_feature_vector
from services.risk_models import (
    predict_retina_cardiovascular_risk,
    predict_retina_hypertension_risk,
    predict_retina_diabetes_risk,
    predict_cardiovascular_risk,
    predict_hypertension_risk,
    predict_diabetes_risk
)
from services.quality_service import assess_image_quality
from services.history_service import save_prediction_record

logger = logging.getLogger(__name__)


def generate_patient_friendly_summary(
    retinal_result: Dict[str, Any],
    diab_risk: Dict[str, Any],
    htn_risk: Dict[str, Any],
    cvd_risk: Dict[str, Any]
) -> Dict[str, Any]:
    """Translates complex clinical machine learning outputs into an accurate, personalized 3-4 line plain language summary."""
    dr_class = int(retinal_result.get("predicted_class", 0))
    dr_label = str(retinal_result.get("class_label", "Normal")).strip()
    
    # Safe float extractions
    try:
        diab_prob = float(diab_risk.get("probability_percent") or diab_risk.get("probability", 0.0))
    except (ValueError, TypeError):
        diab_prob = 0.0

    try:
        htn_prob = float(htn_risk.get("probability_percent") or htn_risk.get("probability", 0.0))
    except (ValueError, TypeError):
        htn_prob = 0.0

    try:
        cvd_prob = float(cvd_risk.get("probability_percent") or cvd_risk.get("probability", 0.0))
    except (ValueError, TypeError):
        cvd_prob = 0.0

    # Determine Overall Clinical Tier & Badge
    if dr_class >= 3 or diab_prob >= 75.0 or htn_prob >= 75.0 or cvd_prob >= 50.0:
        overall_title = "Doctor Review Strongly Recommended"
        overall_status = "High Clinical Priority"
        overall_badge = "danger"
    elif dr_class == 2 or diab_prob >= 55.0 or htn_prob >= 55.0 or cvd_prob >= 35.0:
        overall_title = "Moderate Signs Detected &bull; Clinical Consultation Advised"
        overall_status = "Moderate Concern"
        overall_badge = "warning"
    elif dr_class == 1 or diab_prob >= 35.0 or htn_prob >= 35.0 or cvd_prob >= 20.0:
        overall_title = "Mild Changes Found &bull; Routine Monitoring Advised"
        overall_status = "Mild Concern"
        overall_badge = "warning"
    else:
        overall_title = "Healthy Eye Blood Vessels &bull; Low Overall Risk"
        overall_status = "Normal & Healthy"
        overall_badge = "success"

    # =========================================================================
    # BUILD DYNAMIC 3-4 LINE SUMMARY TAILORED SPECIFICALLY TO THIS ANSWER
    # =========================================================================
    summary_lines: List[str] = []

    # LINE 1: Eye & Retinal Vasculature Status (Based on DR Class 0 to 4)
    if dr_class == 0:
        line1 = "1. Eye Scan: Your retinal photo shows clear, healthy blood vessels with normal circulation and no visible signs of damage, micro-bleeding, or fluid buildup."
    elif dr_class == 1:
        line1 = "1. Eye Scan: Early, subtle micro-vessel changes (Mild NPDR) were detected, showing isolated tiny capillary spots in the peripheral retina."
    elif dr_class == 2:
        line1 = "1. Eye Scan: Noticeable microvascular alterations (Moderate NPDR) are present, including localized dot-and-blot hemorrhages and early lipid deposits in the retina."
    elif dr_class == 3:
        line1 = "1. Eye Scan: Significant retinal vessel changes (Severe NPDR) are visible with extensive intraretinal hemorrhages and vessel swelling indicating reduced capillary blood flow."
    else:  # Class 4
        line1 = "1. Eye Scan: Advanced microvascular changes (Proliferative DR) with fragile new vessel growth (neovascularization) were detected, requiring immediate eye specialist care."
    summary_lines.append(line1)

    # LINE 2: Diabetes & Glycemic Risk Impact (Based on Diabetes Risk %)
    if diab_prob < 35.0:
        line2 = f"2. Diabetes Risk ({diab_prob:.1f}%): Sugar-related vessel markers are within safe baseline limits, indicating minimal blood sugar stress on your eye capillaries."
    elif diab_prob < 65.0:
        line2 = f"2. Diabetes Risk ({diab_prob:.1f}%): Moderate vessel markers suggest borderline blood sugar fluctuations or pre-diabetic capillary strain that warrants regular glucose monitoring."
    else:
        line2 = f"2. Diabetes Risk ({diab_prob:.1f}%): Elevated glycemic vascular indicators reflect noticeable metabolic stress on micro-vessels consistent with active diabetic risk."
    summary_lines.append(line2)

    # LINE 3: Hypertension & Cardiovascular Impact (Based on HTN Stage and CVD %)
    if htn_prob < 40.0 and cvd_prob < 25.0:
        line3 = f"3. Blood Pressure & Heart (HTN: {htn_prob:.1f}%, CVD: {cvd_prob:.1f}%): Vessel widths and elasticity indicate healthy blood pressure control and low estimated cardiovascular strain."
    elif htn_prob >= 40.0 and cvd_prob < 35.0:
        line3 = f"3. Blood Pressure & Heart (HTN: {htn_prob:.1f}%, CVD: {cvd_prob:.1f}%): Mild vessel narrowing suggests slight blood pressure strain on your arterial walls that should be monitored."
    elif cvd_prob >= 35.0 and htn_prob < 50.0:
        line3 = f"3. Blood Pressure & Heart (HTN: {htn_prob:.1f}%, CVD: {cvd_prob:.1f}%): Vascular patterns show moderate circulatory strain that would benefit from routine cholesterol and heart wellness checks."
    else:
        line3 = f"3. Blood Pressure & Heart (HTN: {htn_prob:.1f}%, CVD: {cvd_prob:.1f}%): Combined vessel narrowing and vascular changes indicate elevated blood pressure and cardiovascular workload on your arterial system."
    summary_lines.append(line3)

    # LINE 4: Targeted Clinical Recommendation & Action Plan
    if overall_badge == "danger":
        line4 = "4. Action Plan: An in-person dilated eye examination with an eye specialist is strongly recommended, along with a full doctor review of your blood sugar and blood pressure."
    elif overall_badge == "warning":
        line4 = "4. Action Plan: Schedule a routine checkup with your healthcare provider for an HbA1c blood sugar test, blood pressure check, and follow-up eye screening in 3 to 6 months."
    else:
        line4 = "4. Action Plan: Continue routine annual preventative eye checkups and maintain healthy daily habits including regular walking, balanced meals, and hydration."
    summary_lines.append(line4)

    # Combined clean paragraph
    overall_summary = " ".join([l.split(": ", 1)[1] for l in summary_lines])

    # Card findings
    findings: List[Dict[str, Any]] = [
        {
            "icon": "bi-eye-fill" if dr_class >= 2 else ("bi-eye" if dr_class == 1 else "bi-check-circle-fill"),
            "title": "Eye & Sugar Health",
            "status": "High Attention" if dr_class >= 2 else ("Mild Changes" if dr_class == 1 else "Clear & Normal"),
            "badge": "danger" if dr_class >= 2 else ("warning" if dr_class == 1 else "success"),
            "simple_text": line1.split(": ", 1)[1]
        },
        {
            "icon": "bi-activity",
            "title": "Blood Pressure",
            "status": "Higher Strain" if htn_prob >= 60.0 else ("Mild Strain" if htn_prob >= 40.0 else "Normal Vessels"),
            "badge": "danger" if htn_prob >= 60.0 else ("warning" if htn_prob >= 40.0 else "success"),
            "simple_text": line3.split(": ", 1)[1]
        },
        {
            "icon": "bi-heart-pulse-fill" if cvd_prob >= 40.0 else "bi-heart-pulse",
            "title": "Heart & Circulation",
            "status": "Elevated Risk" if cvd_prob >= 40.0 else ("Moderate Risk" if cvd_prob >= 20.0 else "Low Risk"),
            "badge": "danger" if cvd_prob >= 40.0 else ("warning" if cvd_prob >= 20.0 else "success"),
            "simple_text": line2.split(": ", 1)[1]
        }
    ]

    action_steps = [
        {"icon": "bi-calendar2-check", "text": "Schedule a dilated eye examination with an optometrist or ophthalmologist."},
        {"icon": "bi-clipboard2-pulse", "text": "Have your doctor check your blood pressure and 3-month blood sugar average (HbA1c)."},
        {"icon": "bi-heart", "text": "Keep up heart-healthy daily habits: daily walking, lower salt and sugar, and plenty of water."}
    ]

    return {
        "overall_title": overall_title,
        "overall_status": overall_status,
        "overall_badge": overall_badge,
        "overall_summary": overall_summary,
        "summary_lines": summary_lines,
        "findings": findings,
        "action_steps": action_steps,
        "urgent_warning": "If you notice sudden blurry vision, a dark curtain-like shadow, or large new floaters, seek urgent medical eye evaluation."
    }


def process_full_prediction_pipeline(
    form_data: Dict[str, Any],
    image_path: str,
    output_static_dir: str,
    model_path: str = "retrained_graph.pb",
    user_email: Optional[str] = None
) -> Tuple[bool, Dict[str, Any]]:
    """Runs the complete Retina-First AI prediction pipeline.

    Args:
        form_data: Raw dictionary from request form fields (Patient ID, optional Age, Sex).
        image_path: Path to uploaded retinal fundus photograph.
        output_static_dir: Directory to save generated visual artifacts.
        model_path: Path to Inception-v3 TensorFlow frozen graph.
        user_email: Authenticated user email for isolated patient history persistence.

    Returns:
        Tuple of (is_success: bool, response_dict: Dict)
    """
    # 1. Parse Patient Demographics (All biomarkers optional in Retina-First mode)
    patient, validation_errors = validate_and_parse_patient_data(form_data)
    if validation_errors:
        return False, {
            "status": "error",
            "error_type": "validation_error",
            "message": "Patient input validation failed.",
            "errors": validation_errors
        }

    # 2. Assess Image Quality & File Integrity
    quality_result = assess_image_quality(image_path)
    if not quality_result["is_valid"]:
        return False, {
            "status": "error",
            "error_type": "image_quality_error",
            "message": f"Retinal image quality check failed: {quality_result['message']}",
            "quality_assessment": quality_result
        }

    try:
        # 3. Retinal Clustering & Gaussian Segmentation
        clustering_result = segment_and_cluster_image(
            image_path=image_path,
            output_dir=output_static_dir,
            n_clusters=int(form_data.get("cluster", 3)) if form_data.get("cluster") else 3
        )

        # 4. Inception-v3 Deep Learning Feature Extraction + 5-Class Classification + CAM Heatmap
        retinal_result = analyze_retinal_image(
            image_path=image_path,
            model_path=model_path,
            output_dir=output_static_dir
        )
        feature_vector = retinal_result.get("feature_vector")

        # 5. Dedicated Neural Risk Predictions from Retinal Features
        diab_risk = predict_retina_diabetes_risk(feature_vector, retinal_result)
        htn_risk = predict_retina_hypertension_risk(feature_vector, retinal_result)
        cvd_risk = predict_retina_cardiovascular_risk(
            feature_vector,
            retinal_result,
            age=patient.age,
            gender=patient.gender
        )

        # 6. Multi-Modal Feature Fusion (25-d latent vector)
        fused_vector = create_fused_feature_vector(patient, retinal_result)

        # 7. Generate Plain-Language Patient Summary
        plain_summary = generate_patient_friendly_summary(
            retinal_result=retinal_result,
            diab_risk=diab_risk,
            htn_risk=htn_risk,
            cvd_risk=cvd_risk
        )

        # 8. Image artifact paths
        orig_img_path = os.path.join(output_static_dir, "orig_image.jpg")
        prep_img_path = os.path.join(output_static_dir, "preprocessed_image.jpg")
        em_img_path = os.path.join(output_static_dir, "em_image.jpg")
        cam_img_path = os.path.join(output_static_dir, "attention_image.jpg")

        image_paths = {
            "orig_image": orig_img_path if os.path.exists(orig_img_path) else image_path,
            "preprocessed_image": prep_img_path if os.path.exists(prep_img_path) else None,
            "em_image": em_img_path if os.path.exists(em_img_path) else None,
            "attention_image": cam_img_path if os.path.exists(cam_img_path) else None
        }

        # 9. Persist Prediction Record to PostgreSQL & JSON with user email tagging
        saved_record = save_prediction_record(
            patient_id=patient.patient_id,
            clinical_data=patient.to_dict(),
            retinal_analysis=retinal_result,
            cvd_risk=cvd_risk,
            htn_risk=htn_risk,
            diabetes_risk=diab_risk,
            image_paths=image_paths,
            user_email=user_email,
            patient_summary=plain_summary
        )

        response_data = {
            "status": "success",
            "pipeline": "Retina-First Deep Learning Screening",
            "prediction_id": saved_record.get("prediction_id"),
            "patient_id": patient.patient_id,
            "timestamp": saved_record.get("timestamp"),
            "quality_assessment": quality_result,
            "retinal_analysis": {
                "predicted_class": retinal_result["predicted_class"],
                "class_label": retinal_result["class_label"],
                "class_short": retinal_result["class_short"],
                "description": retinal_result["description"],
                "confidence": retinal_result["confidence"],
                "severity_score": retinal_result["severity_score"],
                "class_probabilities": retinal_result["class_probabilities"],
                "has_explainability": retinal_result["has_explainability"],
                "attention_image_url": saved_record.get("images", {}).get("attention_image"),
                "preprocessed_image_url": saved_record.get("images", {}).get("preprocessed_image"),
                "orig_image_url": saved_record.get("images", {}).get("orig_image")
            },
            "cardiovascular_risk": cvd_risk,
            "hypertension_risk": htn_risk,
            "diabetes_risk": diab_risk,
            "clustering": clustering_result,
            "fused_features_dim": len(fused_vector),
            "patient_summary": plain_summary,
            "images": saved_record.get("images", {}),
            "report_url": f"/report/{saved_record.get('prediction_id')}",
            "medical_disclaimer": "This system provides AI-based screening and risk estimation for research and informational purposes. It is not a medical diagnosis and should not replace evaluation by a qualified healthcare professional."
        }

        return True, response_data

    except Exception as e:
        logger.error(f"Inference error in retina-first prediction pipeline: {e}", exc_info=True)
        return False, {
            "status": "error",
            "error_type": "inference_error",
            "message": f"Prediction failed during neural inference: {str(e)}"
        }
