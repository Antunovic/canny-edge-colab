"""Step 3: blur the grayscale thresholded photo with a Gaussian filter and watch it in 3D.

Top: grayscale image from steps 1-2 (left) and the same image after the blur (right).
Bottom: both as a surface, brightness(x, y). Rotating one rotates the other. A sharp coin edge is a
cliff; the blur turns it into a slope and flattens the small bumps (noise).
One slider: blur size (kernel, odd, in pixels). Sigma is derived from it by OpenCV.
  Save button / s = save to blur.csv     q / Esc = quit
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider

from common import (
    BLUR_FILE,
    gaussian_blur,
    image_parser,
    load_image,
    load_thresholds_or_exit,
    load_values,
    save_values,
    to_gray,
)

DEFAULTS = {"ksize": 5, "sigma_x10": 0}
FIGURE = "Gaussian blur"
MAX_KSIZE = 51
SURFACE_STEP = 6  # plot every 6th pixel so the 3D surface redraws quickly while the slider moves


def sigma_of(ksize):
    """The sigma OpenCV picks when sigma = 0."""
    return 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8


def draw_surface(ax, gray, title):
    ax.clear()
    small = gray[::SURFACE_STEP, ::SURFACE_STEP].astype(float)
    ys, xs = np.mgrid[0 : gray.shape[0] : SURFACE_STEP, 0 : gray.shape[1] : SURFACE_STEP]
    ax.plot_surface(xs[: small.shape[0], : small.shape[1]], ys[: small.shape[0], : small.shape[1]], small,
                    cmap="turbo", vmin=0, vmax=255, linewidth=0, antialiased=False)
    ax.set_zlim(0, 255)
    ax.invert_yaxis()  # image coordinates: y grows downward
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("brightness")
    ax.set_title(title)


def build_ui(gray, ksize, *, interactive=True, sigma=0, figsize=(12, 8)):
    """Return (fig, update, save). update(ksize) redraws the right half; save() writes blur.csv."""
    fig = plt.figure(FIGURE, figsize=figsize)
    ax_img_l = fig.add_subplot(2, 2, 1)
    ax_img_r = fig.add_subplot(2, 2, 2)
    ax_3d_l = fig.add_subplot(2, 2, 3, projection="3d")
    ax_3d_r = fig.add_subplot(2, 2, 4, projection="3d")
    fig.subplots_adjust(left=0.04, right=0.98, top=0.95, bottom=0.12 if interactive else 0.04,
                        hspace=0.12, wspace=0.05)

    ax_img_l.imshow(gray, cmap="gray", vmin=0, vmax=255)
    ax_img_l.set_title("Grayscale (steps 1-2)")
    draw_surface(ax_3d_l, gray, "brightness(x, y)")
    for ax in (ax_img_l, ax_img_r):
        ax.axis("off")

    state = {"ksize": ksize}

    def copy_view(source, target):
        roll = {"roll": source.roll} if hasattr(source, "roll") else {}
        target.view_init(source.elev, source.azim, **roll)

    def update(value):
        k = max(1, int(round(value))) | 1
        state["ksize"] = k
        blurred = gaussian_blur(gray, k, sigma)
        ax_img_r.clear()
        ax_img_r.imshow(blurred, cmap="gray", vmin=0, vmax=255)
        ax_img_r.axis("off")
        label = "no blur" if k == 1 else f"kernel={k}  sigma={sigma or sigma_of(k):.1f}"
        ax_img_r.set_title(f"Gaussian blur  {label}")
        draw_surface(ax_3d_r, blurred, f"after blur ({label})")
        copy_view(ax_3d_l, ax_3d_r)
        fig.canvas.draw_idle()

    def save(_event=None):
        save_values(BLUR_FILE, {"ksize": state["ksize"], "sigma_x10": round(sigma * 10)})
        fig.suptitle(f"Saved kernel={state['ksize']} to {BLUR_FILE.name}", color="green", fontsize=10, y=0.995)
        fig.canvas.draw_idle()
        print("Saved:", state["ksize"])

    # Keep the two surfaces looking from the same direction.
    def sync_view(event):
        if event.inaxes is ax_3d_l:
            copy_view(ax_3d_l, ax_3d_r)
            fig.canvas.draw_idle()
        elif event.inaxes is ax_3d_r:
            copy_view(ax_3d_r, ax_3d_l)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", lambda e: sync_view(e) if e.button == 1 else None)

    if not interactive:
        update(ksize)
        return fig, update, save

    slider = Slider(fig.add_axes([0.2, 0.04, 0.5, 0.03]), "blur (kernel)", 1, MAX_KSIZE,
                    valinit=ksize, valstep=2)
    slider.on_changed(update)
    button = Button(fig.add_axes([0.78, 0.03, 0.1, 0.05]), "Save")
    button.on_clicked(save)

    def on_key(event):
        if event.key == "s":
            save()
        elif event.key in ("q", "escape"):
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig._widgets = (slider, button)  # keep references so the widgets stay responsive
    update(ksize)
    return fig, update, save


def show_notebook(gray, ksize, sigma_x10):
    import ipywidgets as widgets

    from notebook_ui import figure_canvas, slider, tune

    plt.close(FIGURE)
    with plt.ioff():
        fig, update, _ = build_ui(gray, ksize, interactive=False, sigma=sigma_x10 / 10, figsize=(7.2, 5.8))
    controls = {"ksize": slider("Kernel (pixels)", ksize, 1, MAX_KSIZE, step=2)}

    def save(settings):
        save_values(BLUR_FILE, {**settings, "sigma_x10": sigma_x10})

    tune(controls, lambda values: update(values["ksize"]), save,
         [widgets.HTML("Drag either 3D plot to rotate both."), figure_canvas(fig)])


def main():
    parser = image_parser()
    parser.add_argument("--ksize", type=int, choices=range(1, MAX_KSIZE + 1, 2), help="odd kernel size")
    args = parser.parse_args()
    thresholds = load_thresholds_or_exit()
    saved = load_values(BLUR_FILE, DEFAULTS)
    gray = to_gray(load_image(args.image), thresholds)
    ksize = min(MAX_KSIZE, max(1, args.ksize or saved["ksize"]) | 1)
    if args.widgets:
        show_notebook(gray, ksize, saved["sigma_x10"])
        return
    elif args.inline:
        _, _, save = build_ui(gray, ksize, interactive=False, sigma=saved["sigma_x10"] / 10)
        save()
    else:
        build_ui(gray, ksize)
    plt.show()


if __name__ == "__main__":
    main()
