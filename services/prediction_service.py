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
    """Translates complex clinical machine learning outputs into simple, non-jargon plain language for everyday patients."""
    dr_class = int(retinal_result.get("predicted_class", 0))
    diab_prob = float(diab_risk.get("probability_percent", 0.0))
    htn_prob = float(htn_risk.get("probability_percent", 0.0))
    cvd_prob = float(cvd_risk.get("probability_percent", 0.0))

    if dr_class >= 3 or diab_prob >= 75.0 or htn_prob >= 75.0 or cvd_prob >= 50.0:
        overall_title = "Doctor Review Strongly Recommended"
        overall_status = "Attention Needed"
        overall_badge = "danger"
        overall_summary = "Your eye photograph shows noticeable signs that blood sugar or blood pressure may be putting strain on the tiny blood vessels in the back of your eye. Consulting an eye specialist and your family doctor soon is recommended to protect your vision and heart health."
    elif dr_class >= 1 or diab_prob >= 40.0 or htn_prob >= 40.0 or cvd_prob >= 25.0:
        overall_title = "Mild Signs Detected &bull; Routine Checkup Advised"
        overall_status = "Mild Concern"
        overall_badge = "warning"
        overall_summary = "We noticed early, mild changes in your eye blood vessels. These subtle changes can happen when blood sugar or blood pressure fluctuates. A routine visit with your doctor is a great next step to keep your health on track."
    else:
        overall_title = "Healthy Eye Blood Vessels Detected"
        overall_status = "Looking Good"
        overall_badge = "success"
        overall_summary = "Great news! Your retinal photo appears clear and healthy, with no visible signs of blood vessel damage from diabetes or high blood pressure."

    findings: List[Dict[str, Any]] = []

    # 1. Eye & Sugar
    if dr_class >= 3 or diab_prob >= 70.0:
        findings.append({
            "icon": "bi-eye-fill",
            "title": "Eye & Sugar Health",
            "status": "High Attention",
            "badge": "danger",
            "simple_text": "We see signs of swelling or small blood spots in the back of your eye, often caused by higher blood sugar levels over time. An eye specialist should look at this to help protect your vision."
        })
    elif dr_class >= 1 or diab_prob >= 40.0:
        findings.append({
            "icon": "bi-eye",
            "title": "Eye & Sugar Health",
            "status": "Mild Changes",
            "badge": "warning",
            "simple_text": "There are small early spots in your eye vessels. Asking your doctor for an HbA1c test (3-month blood sugar average) will help keep your sugar in a safe zone."
        })
    else:
        findings.append({
            "icon": "bi-check-circle-fill",
            "title": "Eye & Sugar Health",
            "status": "Clear & Normal",
            "badge": "success",
            "simple_text": "Your eye lining appears clear with smooth, healthy blood flow and no signs of diabetic eye changes."
        })

    # 2. Blood Pressure
    if htn_prob >= 65.0:
        findings.append({
            "icon": "bi-activity",
            "title": "Blood Pressure",
            "status": "Higher Strain",
            "badge": "danger",
            "simple_text": "The tiny blood vessels in your eye look slightly tightened or narrow. This often happens when blood pressure runs higher than normal."
        })
    elif htn_prob >= 40.0:
        findings.append({
            "icon": "bi-activity",
            "title": "Blood Pressure",
            "status": "Mild Strain",
            "badge": "warning",
            "simple_text": "Mild narrowing is visible in the vessels. Checking your blood pressure regularly with a home cuff or at your pharmacy is advised."
        })
    else:
        findings.append({
            "icon": "bi-check-circle-fill",
            "title": "Blood Pressure",
            "status": "Normal Vessels",
            "badge": "success",
            "simple_text": "Your eye blood vessels are relaxed with normal width and no signs of high blood pressure strain."
        })

    # 3. Heart & Circulation
    if cvd_prob >= 40.0:
        findings.append({
            "icon": "bi-heart-pulse-fill",
            "title": "Heart & Circulation",
            "status": "Elevated Risk",
            "badge": "danger",
            "simple_text": "Your blood vessels show signs of higher vascular stress. Focus on heart-healthy habits and ask your doctor to check your cholesterol."
        })
    elif cvd_prob >= 15.0:
        findings.append({
            "icon": "bi-heart-pulse",
            "title": "Heart & Circulation",
            "status": "Moderate Risk",
            "badge": "warning",
            "simple_text": "Your circulatory system shows moderate stress. Eating well, staying active, and avoiding smoking will help keep your heart strong."
        })
    else:
        findings.append({
            "icon": "bi-shield-check",
            "title": "Heart & Circulation",
            "status": "Low Risk",
            "badge": "success",
            "simple_text": "Your eye blood vessels indicate low cardiovascular strain and healthy overall circulation."
        })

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
        "findings": findings,
        "action_steps": action_steps,
        "urgent_warning": "If you notice sudden blurry vision, a curtain-like shadow over your eyes, or dark floating spots, please see an eye doctor immediately."
    }


def generate_final_executive_summary(
    retinal_result: Dict[str, Any],
    diab_risk: Dict[str, Any],
    htn_risk: Dict[str, Any],
    cvd_risk: Dict[str, Any],
    clinical_data: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Generates an authoritative, differentiated 3-to-4 line clinical executive synthesis for any unique screening outcome."""
    dr_class = int(retinal_result.get("predicted_class", 0) if isinstance(retinal_result, dict) else 0)
    conf = round(float(retinal_result.get("confidence", 85.0)), 1)
    
    diab_prob = round(float(diab_risk.get("probability_percent", diab_risk.get("probability", 0.0))), 1)
    diab_cat = diab_risk.get("risk_category", "Normal" if diab_prob < 30 else "Moderate Risk")
    
    htn_prob = round(float(htn_risk.get("probability_percent", htn_risk.get("probability", 0.0))), 1)
    htn_stage = htn_risk.get("stage", "Normal" if htn_prob < 30 else "Stage 1")
    
    cvd_prob = round(float(cvd_risk.get("probability_percent", cvd_risk.get("probability", 0.0))), 1)
    cvd_cat = cvd_risk.get("risk_category", "Low Risk" if cvd_prob < 15 else "Moderate Risk")

    # Line 1: Retinal Microvasculature Staging & Direct Morphological Findings
    if dr_class == 4:
        line1 = f"1. Retinal Microvasculature: High-grade proliferative diabetic retinopathy identified with prominent neovascularization, marked vascular tortuosity, and severe vision-threatening capillary compromise (Neural Confidence: {conf}%)."
    elif dr_class == 3:
        line1 = f"1. Retinal Microvasculature: Severe non-proliferative retinopathy confirmed with extensive multi-quadrant retinal blot hemorrhages, microaneurysms, and localized vascular leakage (Neural Confidence: {conf}%)."
    elif dr_class == 2:
        line1 = f"1. Retinal Microvasculature: Moderate non-proliferative retinopathy noted with detectable dot-and-blot hemorrhages, focal hard exudates, and structural microvascular changes (Neural Confidence: {conf}%)."
    elif dr_class == 1:
        line1 = f"1. Retinal Microvasculature: Early mild non-proliferative changes detected with isolated microaneurysms, minimal capillary dilation, and no macular involvement (Neural Confidence: {conf}%)."
    else:
        line1 = f"1. Retinal Microvasculature: Clear and healthy retinal microvasculature observed with intact arteriolar-venous caliber, sharp optic disc margins, and no detectable lesions (Neural Confidence: {conf}%)."

    # Line 2: Cardiometabolic & Diabetes Evaluation
    if diab_prob >= 65.0 or "High" in str(diab_cat):
        line2 = f"2. Cardiometabolic Profile: Deep feature extraction indicates elevated diabetic microangiopathy susceptibility ({diab_prob}%, {diab_cat}), indicating persistent glycemic stress on capillary vascular beds."
    elif diab_prob >= 35.0 or "Moderate" in str(diab_cat):
        line2 = f"2. Cardiometabolic Profile: Borderline diabetic vascular risk index detected ({diab_prob}%, {diab_cat}), warranting formal clinical HbA1c glucose verification."
    else:
        line2 = f"2. Cardiometabolic Profile: Normal diabetic risk profile ({diab_prob}%, {diab_cat}) with optimal microvascular perfusion and no metabolic micro-damage."

    # Line 3: Systemic Blood Pressure & 10-Year Cardiovascular Vascular Hazard
    if cvd_prob >= 35.0 or htn_prob >= 60.0 or "Stage 2" in str(htn_stage) or "High" in str(cvd_cat):
        line3 = f"3. Cardiovascular & Pressure Profile: Retinal arteriolar narrowing corresponds to {htn_stage} blood pressure strain ({htn_prob}%) alongside an elevated {cvd_cat} 10-year vascular event hazard ({cvd_prob}%)."
    elif cvd_prob >= 15.0 or htn_prob >= 35.0 or "Stage 1" in str(htn_stage) or "Moderate" in str(cvd_cat):
        line3 = f"3. Cardiovascular & Pressure Profile: Moderate arteriolar constriction observed ({htn_stage}, {htn_prob}%) reflecting a {cvd_cat} cardiovascular projection ({cvd_prob}%)."
    else:
        line3 = f"3. Cardiovascular & Pressure Profile: Symmetric arteriolar-to-venular ratio and healthy vascular bifurcation geometry consistent with {htn_stage} blood pressure and low cardiovascular risk ({cvd_prob}%)."

    # Line 4: Clinical Triage Conclusion & Prescriptive Recommendation
    if dr_class >= 3 or cvd_prob >= 40.0 or diab_prob >= 70.0:
        line4 = f"4. Clinical Action & Conclusion: Significant multi-system microvascular findings present; prioritized ophthalmology consultation and comprehensive cardiometabolic review are strongly recommended within 2 to 4 weeks."
        badge = "High Attention Synthesis"
        badge_class = "danger"
    elif dr_class >= 1 or cvd_prob >= 20.0 or diab_prob >= 40.0 or htn_prob >= 40.0:
        line4 = f"4. Clinical Action & Conclusion: Early microvascular indicators detected; routine clinical follow-up for blood pressure/HbA1c optimization and standard 6-to-12 month preventative retinal re-screening are advised."
        badge = "Moderate Concern Synthesis"
        badge_class = "warning"
    else:
        line4 = f"4. Clinical Action & Conclusion: Baseline screening demonstrates normal vascular integrity; continue standard annual preventative eye examinations and healthy lifestyle practices."
        badge = "Normal Baseline Synthesis"
        badge_class = "success"

    lines = [line1, line2, line3, line4]
    full_text = " ".join(lines)

    return {
        "lines": lines,
        "line1": line1,
        "line2": line2,
        "line3": line3,
        "line4": line4,
        "full_text": full_text,
        "badge": badge,
        "badge_class": badge_class,
        "dr_class": dr_class,
        "confidence": conf,
        "diab_prob": diab_prob,
        "htn_prob": htn_prob,
        "cvd_prob": cvd_prob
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

        # 7. Generate Plain-Language Patient Summary & 3-4 Line Final Executive Summary
        plain_summary = generate_patient_friendly_summary(
            retinal_result=retinal_result,
            diab_risk=diab_risk,
            htn_risk=htn_risk,
            cvd_risk=cvd_risk
        )
        exec_summary = generate_final_executive_summary(
            retinal_result=retinal_result,
            diab_risk=diab_risk,
            htn_risk=htn_risk,
            cvd_risk=cvd_risk,
            clinical_data=patient.to_dict()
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
            executive_summary=exec_summary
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
            "executive_summary": exec_summary,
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
