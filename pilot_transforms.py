"""Fixed grayscale image operations for the TextZoom diagnostic pilot."""

import cv2
import numpy as np


def contrast(gray):
    """Enhance local contrast, using four horizontal and two vertical tiles."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 2)).apply(gray)


def denoise(gray):
    """Smooth weak intensity variations while preserving character edges."""
    return cv2.bilateralFilter(gray, d=5, sigmaColor=18, sigmaSpace=2)


def _correction_angle(gray):
    height, width = gray.shape
    if min(height, width) < 5:
        return 0

    # Horizontal derivatives highlight the sides of letters with either polarity.
    edges = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    edges[:, [0, -1]] = 0
    if not edges.any():
        return 0

    # Padding keeps every trial rotation in the frame while measuring row sums.
    pad = int(np.ceil(0.06 * (width + height))) + 2
    edges = np.pad(edges, pad)
    rows, cols = edges.shape
    center = ((cols - 1) / 2, (rows - 1) / 2)

    def score(edge_map):
        profile = edge_map.sum(axis=1, dtype=np.float64)
        return np.square(profile).sum()

    original_score = score(edges)
    best_score = original_score
    best_angle = 0
    for angle in (-2, 2, -4, 4, -6, 6):
        matrix = cv2.getRotationMatrix2D(center, angle, 1)
        rotated = cv2.warpAffine(edges, matrix, (cols, rows))
        candidate = score(rotated)
        if candidate > best_score:
            best_angle, best_score = angle, candidate
    return best_angle if best_score > 1.05 * original_score else 0


def deskew(gray):
    """Apply a correction only when it concentrates the letter edges in rows."""
    angle = _correction_angle(gray)
    if angle == 0:
        return gray
    height, width = gray.shape
    center = ((width - 1) / 2, (height - 1) / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1)
    return cv2.warpAffine(
        gray, matrix, (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
