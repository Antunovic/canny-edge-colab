"""Browser controls shared by the interactive lab steps."""
from html import escape

import cv2
import ipywidgets as widgets
from IPython.display import display


def slider(label, value, low, high, *, step=1):
    control = widgets.IntRangeSlider if isinstance(value, tuple) else widgets.IntSlider
    return control(description=label, value=value, min=low, max=high, step=step,
                   continuous_update=False, style={"description_width": "initial"},
                   layout=widgets.Layout(width="100%", max_width="520px"))


class ImagePair:
    def __init__(self, left, title):
        self.left_image = widgets.Image(format="png", layout=widgets.Layout(width="100%"))
        self.left_title = widgets.HTML()
        self.image = widgets.Image(format="png", layout=widgets.Layout(width="100%"))
        self.title = widgets.HTML()
        self.widget = widgets.HBox([
            widgets.VBox([self.left_title, self.left_image], layout=widgets.Layout(width="49%")),
            widgets.VBox([self.title, self.image], layout=widgets.Layout(width="49%")),
        ], layout=widgets.Layout(justify_content="space-between"))
        self.update_left(left, title)

    @staticmethod
    def encode(image):
        return cv2.imencode(".png", image)[1].tobytes()

    def update(self, right, title):
        self.image.value = self.encode(right)
        self.title.value = f"<b>{escape(title)}</b>"

    def update_left(self, left, title):
        self.left_image.value = self.encode(left)
        self.left_title.value = f"<b>{escape(title)}</b>"


def figure_canvas(fig):
    canvas = fig.canvas
    canvas.header_visible = False
    canvas.layout.max_width = "100%"
    return canvas


def tune(controls, preview, save, views, *, extra=()):
    apply = widgets.Button(description="Apply", button_style="primary")
    status = widgets.HTML("Adjust the sliders to preview. Apply to save.")

    def settings():
        return {key: control.value for key, control in controls.items()}

    def on_change(_change):
        preview(settings())
        status.value = "Preview only. Click Apply to save for the next step."

    def on_apply(_button):
        save(settings())
        status.value = "<b>Settings applied.</b> Saved for the later steps."

    preview(settings())
    for control in controls.values():
        control.observe(on_change, names="value")
    apply.on_click(on_apply)
    display(widgets.VBox([*controls.values(), *extra, widgets.HBox([apply, status]), *views]))
