import datetime
from dateutil.relativedelta import relativedelta
import os
import math
import numpy as np
from numpy.random import randint, random
import scipy.stats
from scipy.cluster.vq import kmeans2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
from flask import url_for, current_app
from services.clustering_service import segment_and_cluster_image


def read_img(filename, size=(0.5, 0.5)):
    """Reads and resizes input image safely."""
    with Image.open(filename) as pil_img:
        rgb = pil_img.convert("RGB")
        w, h = rgb.size
        small_w = max(32, int(w * size[0]))
        small_h = max(32, int(h * size[1]))
        small = rgb.resize((small_w, small_h), Image.Resampling.BILINEAR)
        blur = small.filter(ImageFilter.GaussianBlur(radius=1.0))
        return np.array(small, dtype=np.uint8), np.array(blur, dtype=np.uint8)


def flatten_img(img_3d):
    x, y, z = img_3d.shape
    img_2d = img_3d.reshape(x * y, z)
    img_2d = np.array(img_2d, dtype=float)
    return img_2d


def recover_img(img_2d, X, Y, Z):
    if np.max(img_2d) <= 1.0:
        img_2d = img_2d * 255.0
    img_2d = np.clip(img_2d, 0, 255).astype(np.uint8)
    return img_2d.reshape(X, Y, Z)


def initialization(img, k):
    """Initializes GMM parameters using KMeans with regularized covariances."""
    means, labels = kmeans2(img, k, minit='points')
    means = np.array(means, dtype=float)
    cov = []
    for i in range(k):
        cluster_pts = img[labels == i]
        if len(cluster_pts) > 1:
            c = np.cov(cluster_pts.T)
            # Regularize covariance to ensure positive definiteness
            c = c + np.eye(c.shape[0]) * 1e-2
        else:
            c = np.eye(img.shape[1]) * 1.0
        cov.append(c)
    cov = np.array(cov)
    pis = np.array([max(1e-4, np.sum(labels == i) / len(labels)) for i in range(k)])
    pis = pis / np.sum(pis)
    return means, cov, pis


def update_responsibility(img, means, cov, pis, k):
    responsibilities = []
    for j in range(k):
        # Ensure covariance matrix is strictly symmetric and positive definite
        cj = cov[j] + np.eye(cov[j].shape[0]) * 1e-3
        try:
            p = pis[j] * scipy.stats.multivariate_normal.pdf(img, mean=means[j], cov=cj, allow_singular=True)
        except Exception:
            p = np.ones(img.shape[0]) * (1.0 / k)
        responsibilities.append(p)

    responsibilities = np.array(responsibilities).T
    norm = np.sum(responsibilities, axis=1, keepdims=True)
    norm[norm == 0] = 1e-12
    responsibilities = responsibilities / norm
    return responsibilities


def update_pis(responsibilities):
    pis = np.sum(responsibilities, axis=0) / max(1, responsibilities.shape[0])
    pis = np.maximum(pis, 1e-4)
    return pis / np.sum(pis)


def update_means(img, responsibilities):
    means = []
    class_n = responsibilities.shape[1]
    for j in range(class_n):
        denom = max(1e-8, np.sum(responsibilities[:, j]))
        weight = responsibilities[:, j] / denom
        means_j = weight.dot(img)
        means.append(means_j)
    return np.array(means)


def update_covariance(img, responsibilities, means):
    cov = []
    class_n = responsibilities.shape[1]
    dim = img.shape[1]
    for j in range(class_n):
        denom = max(1e-8, np.sum(responsibilities[:, j]))
        diff = img - means[j]
        weight = responsibilities[:, j]
        cov_j = np.dot(diff.T, diff * weight[:, np.newaxis]) / denom
        # Positive definite regularization
        cov_j = cov_j + np.eye(dim) * 1e-3
        cov.append(cov_j)
    return np.array(cov)


def update_labels(responsibilities):
    return np.argmax(responsibilities, axis=1)


def update_loglikelihood(img, means, cov, pis, k):
    try:
        pdf = np.array([pis[j] * scipy.stats.multivariate_normal.pdf(img, mean=means[j], cov=cov[j] + np.eye(cov[j].shape[0])*1e-3, allow_singular=True) for j in range(k)])
        log_ll = np.log(np.maximum(np.sum(pdf, axis=0), 1e-12))
        return float(np.sum(log_ll))
    except Exception:
        return 0.0


def EM_cluster(img, k, error=0.01, iter_n=15):
    cnt = 0
    means, cov, pis = initialization(img, k)
    likelihood = -1e12
    responsibilities = update_responsibility(img, means, cov, pis, k)

    while cnt < iter_n:
        cnt += 1
        labels = update_labels(responsibilities)
        responsibilities = update_responsibility(img, means, cov, pis, k)
        means = update_means(img, responsibilities)
        cov = update_covariance(img, responsibilities, means)
        pis = update_pis(responsibilities)
        new_likelihood = update_loglikelihood(img, means, cov, pis, k)
        if abs(new_likelihood - likelihood) < error:
            break
        likelihood = new_likelihood

    labels = update_labels(responsibilities)
    return labels, means, cov, pis, [likelihood], [means]


def plot_cluster_img(filename, k):
    """Generates original and clustered retinal images using robust headless segmentation."""
    try:
        target_dir = os.path.join(current_app.root_path, 'static', 'images')
        os.makedirs(target_dir, exist_ok=True)

        # Execute robust GMM segmentation
        result = segment_and_cluster_image(
            image_path=filename,
            output_dir=target_dir,
            n_clusters=int(k)
        )
        print(f"Saved original and clustered image successfully: {result}")
        return result
    except Exception as ex:
        print(f"Fallback clustering error: {ex}")
        try:
            # Fallback direct copy
            with Image.open(filename) as img:
                rgb = img.convert("RGB")
                target_dir = os.path.join(current_app.root_path, 'static', 'images')
                rgb.save(os.path.join(target_dir, 'orig_image.jpg'), "JPEG")
                rgb.save(os.path.join(target_dir, 'em_image.jpg'), "JPEG")
        except Exception:
            pass