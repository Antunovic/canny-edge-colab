"""Step 6: run the circle detection on the video with the settings found on the photo in steps 1-5.

Reads thresholds.csv, blur.csv and hough.csv, shrinks every frame to the same width as the photo,
and draws the detected circles. The video plays once.
  --video FILE   video to process (default IMG_1844.mp4)
  --save FILE    also write the annotated video to FILE (.mp4)
  --no-display   do not open a window (use with --save)
  q / Esc = quit
"""
import argparse

import cv2
import numpy as np

from common import (
    BLUR_FILE,
    HOUGH_FILE,
    VIDEO_FILE,
    draw_circles,
    find_circles,
    gaussian_blur,
    label,
    load_thresholds_or_exit,
    load_values,
    resize_to_width,
    to_gray,
)

WINDOW = "Hough circles on video"
BLUR_DEFAULTS = {"ksize": 5, "sigma_x10": 0}
HOUGH_KEYS = {"param1": 0, "param2": 0, "min_r": 0, "max_r": 0, "min_dist": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=str(VIDEO_FILE))
    parser.add_argument("--save")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    thresholds = load_thresholds_or_exit()
    blur = load_values(BLUR_FILE, BLUR_DEFAULTS)
    if not HOUGH_FILE.exists():
        raise SystemExit(f"{HOUGH_FILE.name} not found. Run 05_hough_circles.py and press 's' first.")
    hough = load_values(HOUGH_FILE, HOUGH_KEYS)
    print("Settings:", thresholds, blur, hough)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open the video {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None
    counts = []
    while True:
        ok, raw = cap.read()
        if not ok:
            break
        frame = resize_to_width(raw)

        blurred = gaussian_blur(to_gray(frame, thresholds), blur["ksize"], blur["sigma_x10"] / 10)
        circles = find_circles(blurred, **hough)
        counts.append(len(circles))

        draw_circles(frame, circles)
        label(frame, f"Frame {len(counts)}/{total}   circles: {len(circles)}", (10, 25))

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    cap.release()
                    raise SystemExit(f"Cannot write the video {args.save}")
            writer.write(frame)

        if not args.no_display:
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF in (ord("q"), 27):
                break

    cap.release()
    if writer:
        writer.release()
        print("Saved", args.save)
    if not args.no_display:
        cv2.destroyAllWindows()

    if counts:
        values, freq = np.unique(counts, return_counts=True)
        print(f"{len(counts)} frames, circles per frame: min {min(counts)}, max {max(counts)}, "
              f"most common {values[np.argmax(freq)]}")


if __name__ == "__main__":
    main()
