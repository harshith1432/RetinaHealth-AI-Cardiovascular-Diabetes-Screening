"""Retinal Image Processing and Deep Learning Feature Extraction Service.

Handles image validation, standard MobileNet/Inception preprocessing,
TensorFlow frozen graph inference, 2048-d bottleneck extraction,
and 5-stage Diabetic Retinopathy clinical classification.
"""

import os
import logging
from typing import Dict, Any, Tuple, Optional
import numpy as np
from PIL import Image

from services.dr_torch_model import TorchDRModel

# Suppress TF verbose logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow.compat.v1 as tf
tf.compat.v1.disable_v2_behavior()


logger = logging.getLogger(__name__)

# Standard Diabetic Retinopathy 5-stage clinical classification
RETINOPATHY_LABELS: Dict[int, Dict[str, str]] = {
    0: {
        "name": "No Diabetic Retinopathy (Normal Retina)",
        "short": "Normal",
        "description": "No microaneurysms or retinal vascular abnormalities detected."
    },
    1: {
        "name": "Mild Non-Proliferative Retinopathy",
        "short": "Mild NPDR",
        "description": "Microaneurysms only; early retinal microvascular changes."
    },
    2: {
        "name": "Moderate Non-Proliferative Retinopathy",
        "short": "Moderate NPDR",
        "description": "More than just microaneurysms but less than severe NPDR; dot-and-blot hemorrhages."
    },
    3: {
        "name": "Severe Non-Proliferative Retinopathy",
        "short": "Severe NPDR",
        "description": "Extensive intraretinal hemorrhages in 4 quadrants or venous beading in 2+ quadrants."
    },
    4: {
        "name": "Proliferative Diabetic Retinopathy",
        "short": "PDR",
        "description": "Neovascularization and/or vitreous/preretinal hemorrhage."
    }
}


class RetinalModelManager:
    """Manages TensorFlow graph and session lifecycle for inference."""
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(RetinalModelManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_path: str = "retrained_graph.pb"):
        if getattr(self, "_initialized", False):
            return

        self.model_path = model_path
        self.graph = None
        self.session = None
        self.input_tensor = None
        self.output_tensor = None
        self.bottleneck_tensor = None

        self._load_model()
        self._initialized = True

    def _load_model(self):
        if not os.path.exists(self.model_path):
            logger.error(f"Retinal model file not found at: {self.model_path}")
            raise FileNotFoundError(f"Retinal model file not found at: {self.model_path}")

        logger.info(f"Loading TensorFlow graph from {self.model_path}...")
        self.graph = tf.compat.v1.Graph()
        graph_def = tf.compat.v1.GraphDef()
        with open(self.model_path, "rb") as f:
            graph_def.ParseFromString(f.read())

        with self.graph.as_default():
            tf.compat.v1.import_graph_def(graph_def)
            self.input_tensor = self.graph.get_tensor_by_name("import/Mul:0")
            self.output_tensor = self.graph.get_tensor_by_name("import/final_result:0")
            
            # Check for bottleneck feature tensor and explainability tensors
            try:
                self.bottleneck_tensor = self.graph.get_tensor_by_name("import/pool_3/_reshape:0")
            except KeyError:
                logger.warning("Bottleneck tensor 'import/pool_3/_reshape:0' not found. Fallback to final output.")
                self.bottleneck_tensor = self.output_tensor

            try:
                self.conv_tensor = self.graph.get_tensor_by_name("import/mixed_10/join:0")
                self.weights_tensor = self.graph.get_tensor_by_name("import/final_training_ops/weights/final_weights:0")
                self.supports_cam = True
            except KeyError:
                logger.warning("CAM conv tensors not found. Explainability fallback enabled.")
                self.conv_tensor = None
                self.weights_tensor = None
                self.supports_cam = False

            config = tf.ConfigProto()
            config.gpu_options.allow_growth = True
            self.session = tf.Session(graph=self.graph, config=config)

        logger.info("TensorFlow retinal graph loaded successfully.")

    def run_inference(self, preprocessed_tensor: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Runs inference on preprocessed image tensor (1, 299, 299, 3)."""
        if self.session is None:
            raise RuntimeError("Retinal model session is not initialized.")

        probs, feats = self.session.run(
            [self.output_tensor, self.bottleneck_tensor],
            feed_dict={self.input_tensor: preprocessed_tensor}
        )
        return np.squeeze(probs), np.squeeze(feats)

    def extract_cam(self, preprocessed_tensor: np.ndarray, target_class: int) -> Optional[np.ndarray]:
        """Computes Class Activation Map (CAM) for the target class."""
        if not self.supports_cam or self.session is None:
            return None

        conv_maps, weights = self.session.run(
            [self.conv_tensor, self.weights_tensor],
            feed_dict={self.input_tensor: preprocessed_tensor}
        )
        # conv_maps: (1, 8, 8, 2048), weights: (2048, 5)
        # Spatial dot-product for target class
        cam = np.dot(conv_maps[0], weights[:, target_class])
        cam = np.maximum(cam, 0)  # ReLU
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam_norm = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam)
        return cam_norm


def validate_image_file(file_path_or_storage) -> Tuple[bool, Optional[str]]:
    """Validates whether the uploaded file is a valid image."""
    try:
        if isinstance(file_path_or_storage, str):
            if not os.path.exists(file_path_or_storage):
                return False, f"File does not exist: {file_path_or_storage}"
            with Image.open(file_path_or_storage) as img:
                img.verify()
        else:
            # FileStorage object
            with Image.open(file_path_or_storage) as img:
                img.verify()
            file_path_or_storage.seek(0)
        return True, None
    except Exception as e:
        return False, f"Invalid or corrupted image file: {str(e)}"


def preprocess_retinal_image(
    image_path: str,
    input_height: int = 299,
    input_width: int = 299,
    input_mean: float = 128.0,
    input_std: float = 128.0
) -> np.ndarray:
    """Standardizes fundus image for MobileNet/Inception input."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        resized_img = rgb_img.resize((input_width, input_height), Image.Resampling.BILINEAR)
        img_arr = np.array(resized_img, dtype=np.float32)
        # Normalization matching MobileNet/Inception retrain formula
        normalized = (img_arr - input_mean) / input_std
        # Expand dims for batch size 1 -> (1, 299, 299, 3)
        return np.expand_dims(normalized, axis=0)


def generate_cam_overlay(
    image_path: str,
    cam_map: np.ndarray,
    output_path: str,
    alpha: float = 0.45
) -> str:
    """Resizes CAM heatmap, applies JET colormap, and blends with the original fundus image."""
    with Image.open(image_path) as img:
        orig_rgb = img.convert("RGB")
        w, h = orig_rgb.size

        # Upsample CAM map to original image resolution
        cam_img = Image.fromarray((cam_map * 255.0).astype(np.uint8), mode="L")
        cam_resized = cam_img.resize((w, h), Image.Resampling.BICUBIC)
        cam_arr = np.array(cam_resized, dtype=np.float32) / 255.0

        # Create JET colormap RGB array
        # Blue (0) -> Cyan (0.25) -> Green (0.5) -> Yellow (0.75) -> Red (1.0)
        jet_r = np.clip(1.5 - np.abs(4.0 * cam_arr - 3.0), 0.0, 1.0)
        jet_g = np.clip(1.5 - np.abs(4.0 * cam_arr - 2.0), 0.0, 1.0)
        jet_b = np.clip(1.5 - np.abs(4.0 * cam_arr - 1.0), 0.0, 1.0)
        jet_rgb = np.stack([jet_r * 255.0, jet_g * 255.0, jet_b * 255.0], axis=-1)

        orig_arr = np.array(orig_rgb, dtype=np.float32)
        blended = (1.0 - alpha) * orig_arr + alpha * jet_rgb
        blended = np.clip(blended, 0, 255).astype(np.uint8)

        out_img = Image.fromarray(blended)
        out_img.save(output_path, quality=92)
        return output_path


def save_standardized_preprocessed_image(
    image_path: str,
    output_path: str,
    target_size: Tuple[int, int] = (299, 299)
) -> str:
    """Saves standardized preprocessed image for transparent UI pipeline inspection."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        resized = rgb_img.resize(target_size, Image.Resampling.BILINEAR)
        resized.save(output_path, quality=90)
        return output_path


def analyze_retinal_image(
    image_path: str,
    model_path: str = "retrained_graph.pb",
    output_dir: Optional[str] = None
) -> Dict[str, Any]:
    """Processes retinal image, extracts features, class probabilities, and CAM explainability."""
    is_valid, err = validate_image_file(image_path)
    if not is_valid:
        raise ValueError(err)

    preprocessed_tensor = preprocess_retinal_image(image_path)
    model_mgr = RetinalModelManager(model_path=model_path)
    # The Inception graph still supplies the 2048-d feature vector used by the risk models.
    probs, feature_vector = model_mgr.run_inference(preprocessed_tensor)

    # DR grade comes from the fine-tuned model when one is active (see train_dr_model.py).
    torch_cam = None
    torch_model = TorchDRModel.get()
    if torch_model is not None:
        probs, torch_cam = torch_model.predict(image_path)

    predicted_class = int(np.argmax(probs))
    confidence = float(probs[predicted_class])
    
    # Continuous Retinopathy Severity Score (0.0 to 1.0)
    expected_grade = float(sum(i * float(p) for i, p in enumerate(probs)))
    severity_score = expected_grade / 4.0

    class_probs = {
        i: {
            "label": RETINOPATHY_LABELS[i]["name"],
            "short": RETINOPATHY_LABELS[i]["short"],
            "probability": round(float(probs[i]) * 100, 2)
        }
        for i in range(len(probs))
    }

    # Extract CAM attention map
    cam_path = None
    prep_path = None
    if torch_cam is not None:
        cam_norm = torch_cam
    else:
        cam_norm = model_mgr.extract_cam(preprocessed_tensor, target_class=predicted_class)
    
    if output_dir and os.path.exists(output_dir):
        # Save preprocessed intermediate image
        prep_path = os.path.join(output_dir, "preprocessed_image.jpg")
        save_standardized_preprocessed_image(image_path, prep_path)

        # Save CAM overlay if available
        if cam_norm is not None:
            cam_path = os.path.join(output_dir, "attention_image.jpg")
            generate_cam_overlay(image_path, cam_norm, cam_path)

    return {
        "predicted_class": predicted_class,
        "class_label": RETINOPATHY_LABELS[predicted_class]["name"],
        "class_short": RETINOPATHY_LABELS[predicted_class]["short"],
        "description": RETINOPATHY_LABELS[predicted_class]["description"],
        "confidence": round(confidence * 100, 2),
        "expected_grade": round(expected_grade, 2),
        "severity_score": round(severity_score, 4),
        "class_probabilities": class_probs,
        "feature_vector": feature_vector,  # 2048-d
        "feature_dim": len(feature_vector),
        "has_explainability": cam_norm is not None,
        "cam_image_path": cam_path,
        "preprocessed_image_path": prep_path
    }
