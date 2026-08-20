"""Retinal Image Quality and Pre-Screening Assessment Service.

Performs non-destructive photometric and chromatic validation on fundus images,
checking resolution, contrast, luminance, file integrity, and retinal color profiles.
"""

import os
import logging
from typing import Dict, Any, Tuple
import numpy as np
from PIL import Image, ImageStat

logger = logging.getLogger(__name__)

MIN_WIDTH = 100
MIN_HEIGHT = 100
MAX_IMAGE_SIZE_BYTES = 32 * 1024 * 1024  # 32MB


def assess_image_quality(image_path: str) -> Dict[str, Any]:
    """Validates image integrity, dimensions, contrast, brightness, and fundus characteristics.
    
    Returns a dictionary with validation status, metrics, and explanatory messages.
    """
    if not os.path.exists(image_path):
        return {
            "is_valid": False,
            "quality_grade": "Failed",
            "message": "Image file does not exist on disk.",
            "metrics": {}
        }

    file_size = os.path.getsize(image_path)
    if file_size == 0:
        return {
            "is_valid": False,
            "quality_grade": "Failed",
            "message": "Image file is empty (0 bytes).",
            "metrics": {"file_size_bytes": 0}
        }

    if file_size > MAX_IMAGE_SIZE_BYTES:
        return {
            "is_valid": False,
            "quality_grade": "Failed",
            "message": f"Image file exceeds maximum allowable size ({MAX_IMAGE_SIZE_BYTES // (1024*1024)}MB).",
            "metrics": {"file_size_bytes": file_size}
        }

    try:
        with Image.open(image_path) as img:
            img.verify()
    except Exception as e:
        return {
            "is_valid": False,
            "quality_grade": "Corrupted",
            "message": f"Corrupted or unreadable image file: {str(e)}",
            "metrics": {}
        }

    try:
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            width, height = rgb_img.size
            
            if width < MIN_WIDTH or height < MIN_HEIGHT:
                return {
                    "is_valid": False,
                    "quality_grade": "Too Small",
                    "message": f"Image dimensions ({width}x{height}) are too small for diagnostic feature extraction (Minimum {MIN_WIDTH}x{MIN_HEIGHT}).",
                    "metrics": {"width": width, "height": height}
                }

            arr = np.array(rgb_img, dtype=np.float32)
            
            # Check for pure blank or zero-variance image
            variance = float(np.var(arr))
            if variance < 1e-4:
                return {
                    "is_valid": False,
                    "quality_grade": "Blank",
                    "message": "Image is blank with zero visual variance.",
                    "metrics": {"width": width, "height": height, "variance": 0.0}
                }

            # Luminance & Contrast analysis
            r_mean = float(np.mean(arr[:, :, 0]))
            g_mean = float(np.mean(arr[:, :, 1]))
            b_mean = float(np.mean(arr[:, :, 2]))
            
            # Standard relative luminance
            luminance = 0.299 * r_mean + 0.587 * g_mean + 0.114 * b_mean
            std_contrast = float(np.std(arr))

            # Fundus chromatic heuristic:
            # Retinal fundus photographs are predominantly reddish/orange with R >= B in vascularized retina
            fundus_color_profile = bool(r_mean > b_mean * 0.8 and r_mean > 15.0)

            # Determine quality tier
            is_acceptable = True
            quality_notes = []

            if luminance < 20.0:
                quality_grade = "Low Exposure"
                quality_notes.append("Image appears underexposed/dark.")
            elif luminance > 235.0:
                quality_grade = "High Exposure"
                quality_notes.append("Image appears overexposed/washed out.")
            elif std_contrast < 15.0:
                quality_grade = "Low Contrast"
                quality_notes.append("Low local contrast detected.")
            else:
                quality_grade = "High Quality" if std_contrast > 35.0 else "Adequate"

            if not fundus_color_profile:
                quality_notes.append("Atypical color profile for standard fundus photograph.")

            status_msg = "Image passed quality checks." if is_acceptable else "Image quality warning."
            if quality_notes:
                status_msg += " (" + ", ".join(quality_notes) + ")"

            return {
                "is_valid": is_acceptable,
                "quality_grade": quality_grade,
                "message": status_msg,
                "metrics": {
                    "width": width,
                    "height": height,
                    "file_size_kb": round(file_size / 1024.0, 1),
                    "mean_luminance": round(luminance, 2),
                    "contrast_index": round(std_contrast, 2),
                    "rgb_means": [round(r_mean, 1), round(g_mean, 1), round(b_mean, 1)],
                    "fundus_profile_match": fundus_color_profile
                }
            }
    except Exception as e:
        logger.warning(f"Error evaluating image quality: {e}")
        return {
            "is_valid": False,
            "quality_grade": "Evaluation Error",
            "message": f"Failed to compute quality statistics: {str(e)}",
            "metrics": {}
        }
