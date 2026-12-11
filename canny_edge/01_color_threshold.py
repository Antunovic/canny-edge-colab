"""Step 1: find the RGB ranges that isolate the coins in the photo (IMG_1843.jpg).

Top: the photo (left) and only the pixels inside all three ranges (right).
Bottom: one bar per channel with two handles (min and max). Drag the handles with the mouse.
  s = save thresholds to thresholds.csv     q / Esc = quit
"""
import cv2
import numpy as np

from common import (
    CHANNELS,
    DEFAULT_THRESHOLDS,
    THRESHOLDS_FILE,
    image_parser,
    load_image,
    load_thresholds,
    save_thresholds,
    show_images,
    threshold_mask,
)

WINDOW = "Color threshold"
ROW_HEIGHT = 50
TRACK_HEIGHT = 18
HANDLE_RADIUS = 11
LEFT_MARGIN = 50
RIGHT_MARGIN = 110
BGR_INDEX = {"R": 2, "G": 1, "B": 0}
LABEL_COLOR = {"R": (80, 80, 255), "G": (80, 255, 80), "B": (255, 120, 80)}


class RangeSlider:
    """A bar from 0 to 255 with a draggable min handle and max handle."""

    def __init__(self, channel, lo, hi):
        self.channel, self.lo, self.hi = channel, lo, hi
        self.x0 = self.x1 = self.y = 0
        self.active = None  # "lo" or "hi" while a handle is being dragged

    def place(self, x0, x1, y):
        self.x0, self.x1, self.y = x0, x1, y

    def x_of(self, value):
        return int(round(self.x0 + value / 255 * (self.x1 - self.x0)))

    def value_at(self, x):
        return int(round(np.clip((x - self.x0) / (self.x1 - self.x0) * 255, 0, 255)))

    def press(self, x, y):
        if abs(y - self.y) > ROW_HEIGHT // 2:
            return False
        v = self.value_at(x)
        if self.lo == self.hi:
            self.active = "hi" if v > self.hi else "lo"
        else:
            self.active = "lo" if abs(v - self.lo) <= abs(v - self.hi) else "hi"
        self.drag(x)
        return True

    def drag(self, x):
        v = self.value_at(x)
        if self.active == "lo":
            self.lo = min(v, self.hi)
        elif self.active == "hi":
            self.hi = max(v, self.lo)


def on_mouse(event, x, y, flags, sliders):
    if event == cv2.EVENT_LBUTTONDOWN:
        for s in sliders:
            if s.press(x, y):
                break
    elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
        for s in sliders:
            if s.active:
                s.drag(x)
    elif event == cv2.EVENT_LBUTTONUP:
        for s in sliders:
            s.active = None


def draw_panel(sliders, width, top):
    """Draw all sliders on a panel whose first row starts at window y = top."""
    panel = np.full((len(sliders) * ROW_HEIGHT, width, 3), 40, np.uint8)
    for s in sliders:
        y = s.y - top
        n = s.x1 - s.x0 + 1
        values = np.round(np.linspace(0, 255, n)).astype(int)
        strip = np.zeros((TRACK_HEIGHT, n, 3), np.uint8)
        strip[:, :, BGR_INDEX[s.channel]] = values.astype(np.uint8)
        outside = (values < s.lo) | (values > s.hi)
        strip[:, outside] //= 4
        panel[y - TRACK_HEIGHT // 2 : y + TRACK_HEIGHT // 2, s.x0 : s.x1 + 1] = strip

        for v in (s.lo, s.hi):
            cv2.circle(panel, (s.x_of(v), y), HANDLE_RADIUS, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(panel, (s.x_of(v), y), HANDLE_RADIUS, (0, 0, 0), 2, cv2.LINE_AA)

        cv2.putText(panel, s.channel, (15, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    LABEL_COLOR[s.channel], 2, cv2.LINE_AA)
        cv2.putText(panel, f"{s.lo} - {s.hi}", (s.x1 + 25, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def label(img, text, org, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


def show_notebook(image):
    from notebook_ui import ImagePair, slider, tune

    saved = load_thresholds() or DEFAULT_THRESHOLDS
    controls = {ch: slider(ch, saved[ch], 0, 255) for ch in CHANNELS}
    view = ImagePair(image, "Photo")

    def preview(settings):
        mask = threshold_mask(image, settings)
        result = cv2.bitwise_and(image, image, mask=mask)
        kept = 100 * np.count_nonzero(mask) / mask.size
        view.update(result, f"Pixels in range: {kept:.1f}%")

    tune(controls, preview, save_thresholds, [view.widget])


def main():
    parser = image_parser()
    parser.add_argument("--rgb", nargs=6, type=int, metavar=("R_MIN", "R_MAX", "G_MIN", "G_MAX", "B_MIN", "B_MAX"))
    args = parser.parse_args()
    image = load_image(args.image)
    if args.widgets:
        show_notebook(image)
        return

    if args.inline:
        import matplotlib.pyplot as plt

        thresholds = load_thresholds() or DEFAULT_THRESHOLDS
        if args.rgb is not None:
            ranges = list(zip(args.rgb[::2], args.rgb[1::2]))
            if any(not 0 <= lo <= hi <= 255 for lo, hi in ranges):
                parser.error("each RGB range must satisfy 0 <= min <= max <= 255")
            thresholds = dict(zip(CHANNELS, ranges))
        mask = threshold_mask(image, thresholds)
        result = cv2.bitwise_and(image, image, mask=mask)
        save_thresholds(thresholds)
        kept = 100 * np.count_nonzero(mask) / mask.size
        show_images(image, "Photo", result, f"Pixels in range: {kept:.1f}%")
        plt.show()
        return

    height, width = image.shape[:2]
    sliders = [RangeSlider(ch, *DEFAULT_THRESHOLDS[ch]) for ch in CHANNELS]
    for i, s in enumerate(sliders):
        s.place(LEFT_MARGIN, 2 * width - RIGHT_MARGIN, height + i * ROW_HEIGHT + ROW_HEIGHT // 2)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse, sliders)

    status = ""
    while True:
        thresholds = {s.channel: (s.lo, s.hi) for s in sliders}
        mask = threshold_mask(image, thresholds)
        result = cv2.bitwise_and(image, image, mask=mask)
        frame = image.copy()

        label(frame, "Photo", (10, 25))
        label(result, f"Pixels in range: {100 * np.count_nonzero(mask) / mask.size:.1f}%", (10, 25))
        label(frame, "s = save   q = quit", (10, height - 15))
        if status:
            label(result, status, (10, height - 15), (0, 255, 0))

        video = np.hstack([frame, result])
        cv2.imshow(WINDOW, np.vstack([video, draw_panel(sliders, 2 * width, height)]))

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            save_thresholds(thresholds)
            status = f"Saved to {THRESHOLDS_FILE.name}"
            print("Saved:", thresholds)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
