"""Step 5: Hough circle transform on the blurred photo. Find the settings for the coins here.

Left: the photo with the detected circles. Right: edge map OpenCV's Hough transform works on.
Sliders:
  param1  - higher Canny threshold used inside HoughCircles (lower one is param1 / 2); starts from canny.csv
  param2  - accumulator threshold: lower finds more circles (and false ones), higher keeps only strong ones
  min/max radius, min dist - allowed circle radii and the minimum distance between two centers (pixels)
  s = save settings to hough.csv     q / Esc = quit
"""
import cv2
import numpy as np

from common import (
    BLUR_FILE,
    CANNY_FILE,
    HOUGH_FILE,
    draw_circles,
    find_circles,
    gaussian_blur,
    image_parser,
    label,
    load_image,
    load_thresholds_or_exit,
    load_values,
    save_values,
    show_images,
    to_gray,
)

WINDOW = "Hough circles"
BLUR_DEFAULTS = {"ksize": 5, "sigma_x10": 0}
CANNY_DEFAULTS = {"low": 50, "high": 150}


def show_notebook(image, blurred, saved):
    import ipywidgets as widgets

    from notebook_ui import ImagePair, slider, tune

    controls = {
        "param1": slider("Canny high", max(1, saved["param1"]), 1, 255),
        "param2": slider("Vote threshold", saved["param2"], 1, 200),
        "radii": slider("Radius range (px)", (saved["min_r"], saved["max_r"]), 0, 300),
        "min_dist": slider("Center spacing (px)", saved["min_dist"], 1, 300),
    }
    use_canny = widgets.Button(description="Use step 4 high", tooltip="Load the saved high threshold from step 4",
                               layout=widgets.Layout(width="140px"))
    use_canny.on_click(lambda _: setattr(controls["param1"], "value",
                                         max(1, load_values(CANNY_FILE, CANNY_DEFAULTS)["high"])))
    view = ImagePair(image, "Photo")

    def hough_settings(settings):
        min_r, max_r = settings["radii"]
        return {"param1": settings["param1"], "param2": settings["param2"],
                "min_r": min_r, "max_r": max_r, "min_dist": settings["min_dist"]}

    def preview(settings):
        params = hough_settings(settings)
        circles = find_circles(blurred, **params)
        left = image.copy()
        draw_circles(left, circles)
        param1 = params["param1"]
        edges = cv2.Canny(blurred, param1 / 2, param1)
        view.update_left(left, f"Circles found: {len(circles)}")
        view.update(edges, f"Hough edge map (Canny {param1 / 2:g} / {param1})")

    tune(controls, preview, lambda values: save_values(HOUGH_FILE, hough_settings(values)),
         [view.widget], extra=[use_canny])


def main():
    parser = image_parser()
    for name in ("param1", "param2", "min-r", "max-r", "min-dist"):
        parser.add_argument(f"--{name}", type=int)
    args = parser.parse_args()
    thresholds = load_thresholds_or_exit()
    blur = load_values(BLUR_FILE, BLUR_DEFAULTS)
    canny = load_values(CANNY_FILE, CANNY_DEFAULTS)
    saved = load_values(HOUGH_FILE, {"param1": canny["high"], "param2": 30, "min_r": 10, "max_r": 150, "min_dist": 40})

    image = load_image(args.image)
    blurred = gaussian_blur(to_gray(image, thresholds), blur["ksize"], blur["sigma_x10"] / 10)
    if args.widgets:
        show_notebook(image, blurred, saved)
        return

    if args.inline:
        import matplotlib.pyplot as plt

        for key in saved:
            value = getattr(args, key)
            if value is not None:
                saved[key] = value
        if not (1 <= saved["param1"] <= 255 and saved["param2"] >= 1
                and 0 <= saved["min_r"] <= saved["max_r"] and saved["min_dist"] >= 1):
            parser.error("use param1 in 1–255, positive param2 and min-dist, and 0 <= min-r <= max-r")
        circles = find_circles(blurred, **saved)
        param1 = saved["param1"]
        edges = cv2.Canny(blurred, param1 / 2, param1)
        draw_circles(image, circles)
        save_values(HOUGH_FILE, saved)
        show_images(image, f"Circles found: {len(circles)}", edges, f"Hough edge map (Canny {param1 / 2:g} / {param1})")
        plt.show()
        return

    cv2.namedWindow(WINDOW)
    for name, key, top in [
        ("param1 (canny)", "param1", 255),
        ("param2 (votes)", "param2", 200),
        ("min radius", "min_r", 300),
        ("max radius", "max_r", 300),
        ("min dist", "min_dist", 300),
    ]:
        cv2.createTrackbar(name, WINDOW, min(saved[key], top), top, lambda v: None)

    status = ""
    while True:
        param1 = max(1, cv2.getTrackbarPos("param1 (canny)", WINDOW))
        param2 = max(1, cv2.getTrackbarPos("param2 (votes)", WINDOW))
        min_r = cv2.getTrackbarPos("min radius", WINDOW)
        max_r = max(min_r, cv2.getTrackbarPos("max radius", WINDOW))
        min_dist = cv2.getTrackbarPos("min dist", WINDOW)

        circles = find_circles(blurred, param1, param2, min_r, max_r, min_dist)
        edges = cv2.Canny(blurred, param1 / 2, param1)

        left = image.copy()
        draw_circles(left, circles)
        right = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        label(left, f"Circles found: {len(circles)}", (10, 25))
        label(right, f"Edges  Canny {param1 // 2} / {param1}", (10, 25))
        label(left, "s = save   q = quit", (10, left.shape[0] - 15))
        if status:
            label(right, status, (10, right.shape[0] - 15), (0, 255, 0))

        cv2.imshow(WINDOW, np.hstack([left, right]))

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            save_values(HOUGH_FILE, {"param1": param1, "param2": param2, "min_r": min_r,
                                     "max_r": max_r, "min_dist": min_dist})
            status = f"Saved to {HOUGH_FILE.name}"
            print("Saved:", param1, param2, min_r, max_r, min_dist)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
