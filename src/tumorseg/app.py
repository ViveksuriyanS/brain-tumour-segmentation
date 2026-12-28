"""Small local web app: upload the scans, see the predicted tumour, download the mask."""

import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from nibabel.filebasedimages import ImageFileError

from .data.io import save_label
from .engine.inference import load_model, predict_case, volumes_ml
from .visualisation import overlay

NOTE = (
    "**Research demo, not a medical device.** Do not use it for diagnosis or treatment. "
    "It only looks for the tumour type it was trained on, "
    "so an empty result does not mean a healthy scan."
)


def build_app(ckpt):
    # Uploaded scans and results stay in this folder, which is removed when the app is closed (Ctrl+C).
    folder = tempfile.TemporaryDirectory(prefix="tumorseg-", ignore_cleanup_errors=True)
    os.environ["GRADIO_TEMP_DIR"] = folder.name
    import gradio as gr

    model, cfg, stats, dev = load_model(ckpt)
    files = cfg["channels"] if cfg["layout"] == "brats" else ["scan"]

    def draw(state, z):
        if state is None:
            return None
        fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
        overlay(ax[0], state["img"], np.zeros_like(state["label"]), cfg, int(z), "Scan")
        overlay(ax[1], state["img"], state["label"], cfg, int(z), "Predicted tumour")
        fig.tight_layout()
        fig.canvas.draw()
        out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return out

    def run(*paths):
        if any(p is None for p in paths):
            raise gr.Error(f"Please upload every scan: {', '.join(files)}")
        try:
            label, img, spacing, ref = predict_case(model, cfg, stats, dev, list(paths), tta=dev != "cpu")
        except (ValueError, OSError, EOFError, ImageFileError) as e:  # not a scan, or a damaged one
            raise gr.Error(str(e)) from e
        z = int(np.argmax((label > 0).sum((0, 1)))) if label.any() else label.shape[2] // 2
        state = dict(img=img[-1], label=label)
        mask = Path(tempfile.mkdtemp(dir=folder.name)) / "prediction.nii.gz"
        save_label(label, ref, mask)
        table = [[k, round(v, 1)] for k, v in volumes_ml(label, cfg, spacing).items()]
        return state, gr.Slider(0, label.shape[2] - 1, value=z, step=1), draw(state, z), table, str(mask)

    with gr.Blocks(title="Tumour segmentation", analytics_enabled=False) as app:
        gr.Markdown(f"# Tumour segmentation: {cfg.get('name', '')}\n{NOTE}")
        state = gr.State()
        with gr.Row():
            inputs = [gr.File(label=f"{c} (.nii.gz)", type="filepath") for c in files]
        go = gr.Button("Find tumour", variant="primary")
        view = gr.Image(label="Slice", type="numpy")
        z = gr.Slider(0, 1, value=0, step=1, label="Slice number")
        with gr.Row():
            table = gr.Dataframe(headers=["Region", "Volume (ml)"], label="Predicted volume")
            mask = gr.File(label="Download mask")
        go.click(run, inputs, [state, z, view, table, mask], api_name="predict")
        z.release(draw, [state, z], view)
    app.scan_folder = folder  # keeps the folder alive as long as the app
    return app
