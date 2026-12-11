"""Step 2: look at the thresholded image as a function of position, brightness(x, y).

Left: the photo. Right: pixels inside the thresholds from thresholds.csv.
  SPACE = make the thresholded photo grayscale and plot it in 3D     q / Esc = quit
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import (
    THRESHOLDS_FILE,
    image_parser,
    load_image,
    load_thresholds,
    show_images,
    threshold_mask,
)

WINDOW = "Threshold + capture"
FIGURE = "Grayscale thresholded image as a function of position"
SURFACE_WIDTH = 64  # the image is shrunk to this width, so the 3D plot stays fast


def make_figure(frame_bgr, *, figsize=(9, 7)):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    surface_size = (SURFACE_WIDTH, round(SURFACE_WIDTH * gray.shape[0] / gray.shape[1]))
    small = cv2.resize(gray, surface_size, interpolation=cv2.INTER_AREA).astype(float)
    h, w = small.shape
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))

    fig = plt.figure(FIGURE, figsize=figsize)
    ax = fig.add_subplot(projection="3d")
    surface = ax.plot_surface(xs, ys, small, cmap="turbo", vmin=0, vmax=255, linewidth=0, antialiased=False)
    fig.colorbar(surface, ax=ax, shrink=0.6, pad=0.1, label="brightness")
    ax.set_xlabel("x (pixel)")
    ax.set_ylabel("y (pixel)")
    ax.set_zlabel("brightness (0-255)")
    ax.set_zlim(0, 255)
    ax.invert_yaxis()  # image coordinates: y grows downward
    ax.set_title("brightness(x, y)")
    fig.tight_layout()
    return fig


def label(img, text, org):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def show_notebook(image, result):
    import ipywidgets as widgets
    from IPython.display import display

    from notebook_ui import ImagePair, figure_canvas

    view = ImagePair(image, "Photo")
    view.update(result, "Thresholded photo")
    plt.close(FIGURE)
    with plt.ioff():
        canvas = figure_canvas(make_figure(result, figsize=(6, 4.7)))
    display(widgets.VBox([view.widget, widgets.HTML("Drag the 3D plot to rotate it."), canvas]))


def main():
    args = image_parser().parse_args()
    thresholds = load_thresholds()
    if thresholds is None:
        raise SystemExit(f"{THRESHOLDS_FILE.name} not found. Run 01_color_threshold.py and press 's' first.")

    image = load_image(args.image)
    mask = threshold_mask(image, thresholds)
    result = cv2.bitwise_and(image, image, mask=mask)
    if args.widgets:
        show_notebook(image, result)
        return

    if args.inline:
        show_images(image, "Photo", result, "Thresholded photo")
        make_figure(result)
        plt.show()
        return

    base = np.hstack([image, result])
    while True:
        view = base.copy()
        label(view, "SPACE = plot   q = quit", (10, view.shape[0] - 15))
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            fig = make_figure(result)
            plt.show(block=False)
            # Keep both windows responsive while the plot is open.
            while plt.fignum_exists(fig.number):
                plt.pause(0.05)
                cv2.waitKey(1)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
