"""Retinal Image Clustering and Segmentation Service.

Implements Expectation-Maximization (EM) Gaussian Mixture and Fuzzy C-Means clustering
for fundus lesion and retinal feature segmentation.
"""

import os
import logging
from typing import Dict, Any, Tuple, Optional
import numpy as np
from PIL import Image, ImageFilter
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def segment_and_cluster_image(
    image_path: str,
    output_dir: str,
    n_clusters: int = 3,
    max_dimension: int = 250
) -> Dict[str, str]:
    """Performs EM / clustering segmentation on fundus image and saves visualization plots.

    Args:
        image_path: Absolute or relative path to input image.
        output_dir: Directory where generated image artifacts will be saved.
        n_clusters: Number of clusters (k) for segmentation (default: 3).
        max_dimension: Max image width/height for fast segmentation convergence.

    Returns:
        Dictionary containing relative/static paths to original and clustered images.
    """
    os.makedirs(output_dir, exist_ok=True)
    orig_output_path = os.path.join(output_dir, "orig_image.jpg")
    em_output_path = os.path.join(output_dir, "em_image.jpg")

    try:
        # Load and resize for fast and stable clustering
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            
            # Save normalized original image for preview
            rgb_img.save(orig_output_path, "JPEG", quality=90)

            # Downsample for segmentation computation
            w, h = rgb_img.size
            scaling = min(max_dimension / float(w), max_dimension / float(h), 1.0)
            small_w, small_h = max(32, int(w * scaling)), max(32, int(h * scaling))
            small_img = rgb_img.resize((small_w, small_h), Image.Resampling.BILINEAR)
            
            # Gentle blur to reduce sensor noise
            filtered = small_img.filter(ImageFilter.GaussianBlur(radius=1.0))
            
            img_arr = np.array(filtered, dtype=np.float32) / 255.0
            h_s, w_s, c = img_arr.shape
            pixels = img_arr.reshape(-1, c)

            # EM Gaussian Mixture Model clustering with KMeans initialization
            k = max(2, min(int(n_clusters), 8))
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="full",
                init_params="kmeans",
                max_iter=50,
                random_state=42
            )
            gmm.fit(pixels)
            labels = gmm.predict(pixels)
            means = gmm.means_

            # Reconstruct clustered image using cluster mean RGB colors
            clustered_pixels = means[labels]
            clustered_img_arr = (clustered_pixels.reshape(h_s, w_s, c) * 255.0).clip(0, 255).astype(np.uint8)
            clustered_img = Image.fromarray(clustered_img_arr)

            # Save clustered segmentation image
            clustered_img.save(em_output_path, "JPEG", quality=90)

            return {
                "orig_image": "images/orig_image.jpg",
                "em_image": "images/em_image.jpg",
                "clusters": k,
                "status": "success"
            }

    except Exception as e:
        logger.error(f"Clustering error: {str(e)}", exc_info=True)
        # Fallback: Copy original as clustered image so pipeline doesn't break
        try:
            with Image.open(image_path) as fallback_img:
                fallback_img.convert("RGB").save(em_output_path, "JPEG")
        except Exception:
            pass

        return {
            "orig_image": "images/orig_image.jpg",
            "em_image": "images/em_image.jpg",
            "clusters": n_clusters,
            "status": "fallback"
        }
