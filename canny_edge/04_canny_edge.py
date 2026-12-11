"""Step 4: Canny edge detector on the blurred photo.

Left: blurred grayscale image (steps 1-3, settings from blur.csv). Right: detected edges.
Sliders: lower and higher hysteresis threshold.
  - gradient above higher  -> definitely an edge
  - gradient below lower   -> not an edge
  - in between             -> edge only if connected to a definite edge
  s = save thresholds to canny.csv     q / Esc = quit
"""
import cv2
import numpy as np

from common import (
    BLUR_FILE,
    CANNY_FILE,
    gaussian_blur,
    image_parser,
    label,
    load_thresholds_or_exit,
    load_values,
    load_image,
    save_values,
    show_images,
    to_gray,
)

WINDOW = "Canny edge detector"
BLUR_DEFAULTS = {"ksize": 5, "sigma_x10": 0}
CANNY_DEFAULTS = {"low": 50, "high": 150}


def show_notebook(blurred, kernel, saved):
    from notebook_ui import ImagePair, slider, tune

    controls = {"thresholds": slider("Lower / higher", (saved["low"], saved["high"]), 0, 255)}
    view = ImagePair(blurred, f"Blurred (kernel={kernel})")

    def preview(settings):
        low, high = settings["thresholds"]
        view.update(cv2.Canny(blurred, low, high), f"Canny edges: {low} / {high}")

    def save(settings):
        low, high = settings["thresholds"]
        save_values(CANNY_FILE, {"low": low, "high": high})

    tune(controls, preview, save, [view.widget])


def main():
    parser = image_parser()
    parser.add_argument("--low", type=int)
    parser.add_argument("--high", type=int)
    args = parser.parse_args()
    thresholds = load_thresholds_or_exit()
    blur = load_values(BLUR_FILE, BLUR_DEFAULTS)
    saved = load_values(CANNY_FILE, CANNY_DEFAULTS)

    blurred = gaussian_blur(to_gray(load_image(args.image), thresholds), blur["ksize"], blur["sigma_x10"] / 10)
    if args.widgets:
        show_notebook(blurred, blur["ksize"] | 1, saved)
        return

    if args.inline:
        import matplotlib.pyplot as plt

        low = saved["low"] if args.low is None else args.low
        high = saved["high"] if args.high is None else args.high
        if not 0 <= low <= high <= 255:
            parser.error("Canny thresholds must satisfy 0 <= low <= high <= 255")
        edges = cv2.Canny(blurred, low, high)
        save_values(CANNY_FILE, {"low": low, "high": high})
        show_images(blurred, f"Blurred (kernel={blur['ksize'] | 1})", edges, f"Canny: {low} / {high}")
        plt.show()
        return

    cv2.namedWindow(WINDOW)
    cv2.createTrackbar("lower", WINDOW, saved["low"], 255, lambda v: None)
    cv2.createTrackbar("higher", WINDOW, saved["high"], 255, lambda v: None)

    status = ""
    while True:
        low = cv2.getTrackbarPos("lower", WINDOW)
        high = cv2.getTrackbarPos("higher", WINDOW)
        if low > high:
            # Keep lower <= higher by pushing the other handle along with the one being dragged.
            if low != saved["low"]:
                high = low
                cv2.setTrackbarPos("higher", WINDOW, high)
            else:
                low = high
                cv2.setTrackbarPos("lower", WINDOW, low)
        saved["low"], saved["high"] = low, high

        edges = cv2.Canny(blurred, low, high)

        left = cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)
        right = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        label(left, f"Blurred (kernel={blur['ksize'] | 1})", (10, 25))
        label(right, f"Canny  lower={low}  higher={high}", (10, 25))
        label(left, "s = save   q = quit", (10, left.shape[0] - 15))
        if status:
            label(right, status, (10, right.shape[0] - 15), (0, 255, 0))

        cv2.imshow(WINDOW, np.hstack([left, right]))

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            save_values(CANNY_FILE, {"low": low, "high": high})
            status = f"Saved to {CANNY_FILE.name}"
            print("Saved:", low, high)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
