"""Shared helpers for the workshop scripts."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

IMAGE_FILE = Path(__file__).parent / "IMG_1843.jpg"
VIDEO_FILE = Path(__file__).parent / "IMG_1844.mp4"
# Photo and video are shrunk to this width, so settings found on the photo (radii, kernel size)
# mean the same thing on every video frame.
PROC_WIDTH = 540
MAX_CIRCLES_DRAWN = 20

THRESHOLDS_FILE = Path(__file__).parent / "thresholds.csv"
BLUR_FILE = Path(__file__).parent / "blur.csv"
CANNY_FILE = Path(__file__).parent / "canny.csv"
HOUGH_FILE = Path(__file__).parent / "hough.csv"
CHANNELS = ("R", "G", "B")
DEFAULT_THRESHOLDS = {ch: (0, 255) for ch in CHANNELS}


def image_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(IMAGE_FILE), help=f"photo to work on (default {IMAGE_FILE.name})")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inline", action="store_true", help="show the result without desktop windows")
    mode.add_argument("--widgets", action="store_true", help="display interactive notebook controls")
    return parser


def show_images(left, left_title, right, right_title):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for ax, image, title in zip(axes, (left, right), (left_title, right_title)):
        if image.ndim == 2:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
    return fig


def resize_to_width(img, width=PROC_WIDTH):
    h, w = img.shape[:2]
    if w == width:
        return img
    return cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def load_image(path):
    """Read the photo (OpenCV applies the EXIF rotation) and shrink it to PROC_WIDTH."""
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"Cannot read the image {path}")
    return resize_to_width(img)


def save_thresholds(thresholds, path=THRESHOLDS_FILE):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["channel", "min", "max"])
        for ch in CHANNELS:
            writer.writerow([ch, *thresholds[ch]])


def load_thresholds(path=THRESHOLDS_FILE):
    """Return {"R": (min, max), ...} or None if the file does not exist."""
    if not Path(path).exists():
        return None
    with open(path, newline="") as f:
        return {row["channel"]: (int(row["min"]), int(row["max"])) for row in csv.DictReader(f)}


def threshold_mask(frame_bgr, thresholds):
    """255 where all three channels are inside their [min, max] range, else 0."""
    lower = np.array([thresholds[ch][0] for ch in reversed(CHANNELS)], dtype=np.uint8)
    upper = np.array([thresholds[ch][1] for ch in reversed(CHANNELS)], dtype=np.uint8)
    return cv2.inRange(frame_bgr, lower, upper)


def to_gray(frame_bgr, thresholds):
    """Steps 1-2 of the pipeline: keep pixels inside the thresholds, then make them grayscale."""
    mask = threshold_mask(frame_bgr, thresholds)
    return cv2.cvtColor(cv2.bitwise_and(frame_bgr, frame_bgr, mask=mask), cv2.COLOR_BGR2GRAY)


def gaussian_blur(gray, ksize, sigma):
    """Gaussian blur; ksize is forced odd, sigma 0 lets OpenCV derive it from ksize."""
    ksize = max(1, ksize) | 1
    if ksize == 1:
        return gray.copy()
    return cv2.GaussianBlur(gray, (ksize, ksize), sigma)


def save_values(path, values):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(values))
        writer.writerow(list(values.values()))


def load_values(path, defaults):
    """Return {name: int} read from a one-row csv, or the defaults if the file does not exist."""
    if not Path(path).exists():
        return dict(defaults)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    return {k: int(row[k]) for k in defaults}


def load_thresholds_or_exit():
    thresholds = load_thresholds()
    if thresholds is None:
        raise SystemExit(f"{THRESHOLDS_FILE.name} not found. Run 01_color_threshold.py and press 's' first.")
    return thresholds


def label(img, text, org, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


def find_circles(blurred, param1, param2, min_r, max_r, min_dist):
    """Return an (N, 3) array of (x, y, radius), strongest first, or an empty array."""
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=max(1, min_dist),
        param1=max(1, param1),
        param2=max(1, param2),
        minRadius=min_r,
        maxRadius=max_r,
    )
    return np.empty((0, 3)) if circles is None else circles[0]


def draw_circles(img, circles):
    for x, y, r in np.round(circles[:MAX_CIRCLES_DRAWN]).astype(int):
        cv2.circle(img, (x, y), r, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(img, (x, y), 3, (0, 0, 255), -1, cv2.LINE_AA)
