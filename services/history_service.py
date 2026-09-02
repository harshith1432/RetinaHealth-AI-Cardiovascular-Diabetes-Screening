"""Persistent Prediction History and Clinical Record Storage Service.

Provides secure JSON-based persistence and image archiving for patient predictions,
enabling isolated per-user historical record retrieval, search, pagination, and printable report generation.
"""

import os
import re
import json
import shutil
import logging
from datetime import datetime
from uuid import uuid4
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
HISTORY_DIR = os.path.join(BASE_DIR, "history")
RECORDS_DIR = os.path.join(HISTORY_DIR, "records")
IMAGES_DIR = os.path.join(HISTORY_DIR, "images")

os.makedirs(RECORDS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)


def sanitize_id(identifier: str) -> str:
    """Sanitizes user input to prevent directory traversal and illegal characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(identifier).strip())
    return cleaned[:64] if cleaned else f"PAT_{uuid4().hex[:8]}"


def save_prediction_record(
    patient_id: str,
    clinical_data: Dict[str, Any],
    retinal_analysis: Dict[str, Any],
    cvd_risk: Dict[str, Any],
    htn_risk: Dict[str, Any],
    diabetes_risk: Dict[str, Any],
    image_paths: Dict[str, Optional[str]],
    user_email: Optional[str] = None,
    patient_summary: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Persists a complete patient analysis record and archives associated image artifacts."""
    safe_pat_id = sanitize_id(patient_id)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_suffix = uuid4().hex[:8]
    prediction_id = f"{safe_pat_id}_{timestamp_str}_{unique_suffix}"

    pred_img_dir = os.path.join(IMAGES_DIR, prediction_id)
    os.makedirs(pred_img_dir, exist_ok=True)

    # Archive image files securely
    archived_images: Dict[str, Optional[str]] = {}
    for key, src_path in image_paths.items():
        if src_path and os.path.exists(src_path):
            ext = os.path.splitext(src_path)[1].lower() or ".jpg"
            dest_filename = f"{key}{ext}"
            dest_path = os.path.join(pred_img_dir, dest_filename)
            try:
                shutil.copy2(src_path, dest_path)
                archived_images[key] = f"/history/images/{prediction_id}/{dest_filename}"
            except Exception as e:
                logger.warning(f"Failed to copy image {src_path} for record {prediction_id}: {e}")
                archived_images[key] = None
        else:
            archived_images[key] = None

    # Tag user email if authenticated
    if user_email:
        clinical_data["user_email"] = user_email.strip().lower()

    record = {
        "prediction_id": prediction_id,
        "patient_id": safe_pat_id,
        "user_email": user_email.strip().lower() if user_email else None,
        "timestamp": datetime.now().isoformat(),
        "date_formatted": datetime.now().strftime("%B %d, %Y %I:%M %p"),
        "clinical_data": clinical_data,
        "retinal_analysis": {
            "predicted_class": retinal_analysis.get("predicted_class"),
            "class_label": retinal_analysis.get("class_label"),
            "class_short": retinal_analysis.get("class_short"),
            "confidence": retinal_analysis.get("confidence"),
            "severity_score": retinal_analysis.get("severity_score"),
            "class_probabilities": retinal_analysis.get("class_probabilities"),
            "has_explainability": retinal_analysis.get("has_explainability", False)
        },
        "cardiovascular_risk": cvd_risk,
        "hypertension_risk": htn_risk,
        "diabetes_risk": diabetes_risk,
        "patient_summary": patient_summary,
        "images": archived_images
    }

    record_path = os.path.join(RECORDS_DIR, f"{prediction_id}.json")
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    # Persist directly into PostgreSQL database table
    try:
        from services.db_service import db_manager
        db_manager.save_screening(record)
    except Exception as db_err:
        logger.warning(f"Database sync warning: {db_err}")

    logger.info(f"Saved prediction record {prediction_id} successfully.")
    return record


def get_prediction_by_id(prediction_id: str) -> Optional[Dict[str, Any]]:
    """Loads a specific prediction record by ID, preventing path traversal."""
    safe_pred_id = sanitize_id(prediction_id)
    record_path = os.path.join(RECORDS_DIR, f"{safe_pred_id}.json")
    
    record = None
    if os.path.exists(record_path):
        try:
            with open(record_path, "r", encoding="utf-8") as f:
                record = json.load(f)
        except Exception as e:
            logger.error(f"Error reading prediction file {record_path}: {e}")

    if not record:
        try:
            from services.db_service import db_manager
            record = db_manager.get_screening_by_id(safe_pred_id)
        except Exception:
            pass

    if record:
        # Guarantee patient_summary with dynamic 3-4 lines is always populated
        ps = record.get("patient_summary")
        if not ps or not ps.get("summary_lines"):
            try:
                from services.prediction_service import generate_patient_friendly_summary
                record["patient_summary"] = generate_patient_friendly_summary(
                    retinal_result=record.get("retinal_analysis", {}),
                    diab_risk=record.get("diabetes_risk", {}),
                    htn_risk=record.get("hypertension_risk", {}),
                    cvd_risk=record.get("cardiovascular_risk", {})
                )
            except Exception as e:
                logger.warning(f"Dynamic summary generation error: {e}")

    return record


def get_all_predictions(
    page: int = 1,
    per_page: int = 10,
    search_query: Optional[str] = None,
    user_email: Optional[str] = None,
    is_admin: bool = False
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Retrieves paginated history summaries, strictly isolated by user unless admin."""
    all_records: List[Dict[str, Any]] = []

    if not os.path.exists(RECORDS_DIR):
        return [], 0, 1

    filenames = [f for f in os.listdir(RECORDS_DIR) if f.endswith(".json")]

    normalized_user_email = user_email.strip().lower() if user_email else None

    for f in filenames:
        fp = os.path.join(RECORDS_DIR, f)
        try:
            with open(fp, "r", encoding="utf-8") as file_obj:
                rec = json.load(file_obj)
                
                # Strict user isolation: If not admin and user_email is provided, only show their records
                if not is_admin and normalized_user_email:
                    rec_email = (rec.get("user_email") or rec.get("clinical_data", {}).get("user_email") or "").strip().lower()
                    if rec_email and rec_email != normalized_user_email:
                        continue

                # Filter by search query if provided
                if search_query:
                    q = search_query.lower()
                    pat_id = str(rec.get("patient_id", "")).lower()
                    pat_name = str(rec.get("clinical_data", {}).get("patient_name", "")).lower()
                    pred_id = str(rec.get("prediction_id", "")).lower()
                    cvd_cat = str(rec.get("cardiovascular_risk", {}).get("risk_category", "")).lower()
                    if q not in pat_id and q not in pat_name and q not in pred_id and q not in cvd_cat:
                        continue

                cvd_data = rec.get("cardiovascular_risk", {})
                htn_data = rec.get("hypertension_risk", {})
                diab_data = rec.get("diabetes_risk", {})

                # Store lightweight summary for list display
                all_records.append({
                    "prediction_id": rec.get("prediction_id"),
                    "patient_id": rec.get("patient_id"),
                    "patient_name": rec.get("clinical_data", {}).get("patient_name", "Anonymous Patient"),
                    "user_email": rec.get("user_email"),
                    "timestamp": rec.get("timestamp"),
                    "date_formatted": rec.get("date_formatted", rec.get("timestamp")),
                    "age": rec.get("clinical_data", {}).get("age"),
                    "gender": rec.get("clinical_data", {}).get("gender"),
                    "retinal_class": rec.get("retinal_analysis", {}).get("class_short"),
                    "retinal_confidence": rec.get("retinal_analysis", {}).get("confidence"),
                    "cvd_risk_category": cvd_data.get("risk_category"),
                    "cvd_probability": cvd_data.get("probability", cvd_data.get("risk_probability")),
                    "htn_stage": htn_data.get("stage", htn_data.get("hypertension_stage")),
                    "diabetes_category": diab_data.get("risk_category", diab_data.get("glycemic_status")),
                    "thumbnail_url": rec.get("images", {}).get("orig_image")
                })
        except Exception as e:
            logger.warning(f"Error loading history file {f}: {e}")

    # Sort descending by timestamp
    all_records.sort(key=lambda x: x.get("timestamp", ""), reverse=True)

    total_records = len(all_records)
    total_pages = max(1, (total_records + per_page - 1) // per_page)
    
    page = max(1, min(page, total_pages))
    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page

    return all_records[start_idx:end_idx], total_records, total_pages


def get_all_history(
    page: int = 1,
    per_page: int = 10,
    search_query: Optional[str] = None,
    user_email: Optional[str] = None,
    is_admin: bool = False
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Alias for get_all_predictions."""
    return get_all_predictions(
        page=page,
        per_page=per_page,
        search_query=search_query,
        user_email=user_email,
        is_admin=is_admin
    )
