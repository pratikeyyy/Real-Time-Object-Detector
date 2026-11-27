"""
app.py — Web demo for Real-Time Object Detector (Gradio).

Upload an image (or a short video) and get YOLOv8n detections drawn on it.

HONEST LABEL: this demo runs a PRETRAINED YOLOv8n model (COCO 80 generic
classes: person, car, bus, dog, ...). There is NO custom training here and
NO helmet / PPE / safety-gear model. It detects everyday objects only.

Lightweight by design so it runs on a free CPU tier:
  * smallest YOLOv8 model (yolov8n, ~6 MB weights)
  * CPU only, images resized to max 640 px on the long side
  * video: frames are sampled (not every frame) and capped, output is short
"""

import os
import tempfile

# httpx (used by Gradio) crashes while parsing bracketed IPv6 entries in
# NO_PROXY, e.g. [fd8b:...] (raises "Invalid port: ':1]'"), and without a
# localhost bypass Gradio's own startup check gets sent to the proxy and
# fails. Drop only the bracketed entries; localhost/127.0.0.1 bypasses stay.
for _key in ("NO_PROXY", "no_proxy"):
    _val = os.environ.get(_key)
    if _val:
        os.environ[_key] = ",".join(e for e in _val.split(",") if "[" not in e)

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

MODEL_NAME = os.environ.get("YOLO_WEIGHTS", "yolov8n.pt")
MAX_IMAGE_SIDE = 640          # resize images so CPU inference stays fast
MAX_VIDEO_FRAMES = 60         # sampled frames per video (keeps CPU + time low)
VIDEO_SAMPLE_EVERY = 3        # take every 3rd frame
VIDEO_OUT_FPS = 10

_model = None


def get_model():
    """Load YOLOv8n once (weights auto-download ~6 MB on first run)."""
    global _model
    if _model is None:
        _model = YOLO(MODEL_NAME)
    return _model


def _resize_for_cpu(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, MAX_IMAGE_SIDE / max(h, w))
    if scale < 1.0:
        image = cv2.resize(
            image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    return image


def detect_image(image: np.ndarray, conf: float):
    """Run detection on an uploaded image. Returns annotated image + table."""
    if image is None:
        return None, "Upload an image first."
    model = get_model()
    image = _resize_for_cpu(image)
    results = model.predict(source=image, conf=conf, imgsz=MAX_IMAGE_SIDE,
                            device="cpu", verbose=False)
    result = results[0]
    # plot() returns BGR numpy array with boxes + labels drawn
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return annotated_rgb, "No objects detected. Try lowering the confidence threshold."
    rows = []
    for box in boxes:
        cls_id = int(box.cls.item())
        rows.append([
            model.names[cls_id],
            f"{float(box.conf.item()):.2f}",
            ", ".join(str(int(v)) for v in box.xyxy[0].tolist()),
        ])
    summary = f"{len(rows)} object(s) detected."
    return annotated_rgb, summary


def detect_video(video_path: str, conf: float):
    """Run detection on a short uploaded video. Returns annotated video path."""
    if not video_path:
        return None, "Upload a video first."
    model = get_model()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Could not open that video file."
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, MAX_IMAGE_SIDE / max(width, height))
    out_w, out_h = max(2, int(width * scale)), max(2, int(height * scale))
    if out_w % 2:
        out_w += 1
    if out_h % 2:
        out_h += 1

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_path = tmp.name
    tmp.close()
    writer = cv2.VideoWriter(
        tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_OUT_FPS, (out_w, out_h)
    )
    kept = 0
    idx = 0
    try:
        while kept < MAX_VIDEO_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % VIDEO_SAMPLE_EVERY != 0:
                continue
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            results = model.predict(source=frame, conf=conf, imgsz=MAX_IMAGE_SIDE,
                                    device="cpu", verbose=False)
            writer.write(results[0].plot())
            kept += 1
    finally:
        cap.release()
        writer.release()
    if kept == 0:
        return None, "No frames could be read from that video."
    note = (f"Processed {kept} sampled frames (every {VIDEO_SAMPLE_EVERY}rd frame, "
            f"max {MAX_VIDEO_FRAMES}). This is per-frame detection, not tracking.")
    return tmp_path, note


DESCRIPTION = """\
### Pretrained YOLOv8 generic object detection demo

Upload an image (or a short video) and the model draws boxes around the
everyday objects it recognises — person, car, bus, dog, chair, and 75 other
COCO classes.

**What this is NOT:** there is **no custom helmet / PPE / safety-gear
training** in this project. It cannot tell whether someone is wearing a
helmet or a safety jacket — it only detects the 80 everyday COCO classes
from the pretrained YOLOv8n model.
"""

with gr.Blocks(title="Real-Time Object Detector — Web Demo") as demo:
    gr.Markdown("# Real-Time Object Detector — Web Demo")
    gr.Markdown(DESCRIPTION)

    with gr.Tab("Image"):
        with gr.Row():
            img_in = gr.Image(label="Upload an image", type="numpy")
            img_out = gr.Image(label="Detections")
        conf_img = gr.Slider(0.05, 0.95, value=0.30, step=0.05,
                             label="Confidence threshold")
        img_btn = gr.Button("Detect objects", variant="primary")
        img_summary = gr.Textbox(label="Result", interactive=False)
        img_btn.click(detect_image, inputs=[img_in, conf_img],
                      outputs=[img_out, img_summary])
        # Example image ships in the repo when present (it is a binary file,
        # so it travels with the repo/Space upload, not the text snapshot).
        if os.path.exists("examples/bus.jpg"):
            gr.Examples(examples=[["examples/bus.jpg", 0.30]],
                        inputs=[img_in, conf_img],
                        label="Try an example (bus street scene)")

    with gr.Tab("Video (short clips)"):
        with gr.Row():
            vid_in = gr.Video(label="Upload a short video (a few seconds works best)")
            vid_out = gr.Video(label="Detections")
        conf_vid = gr.Slider(0.05, 0.95, value=0.30, step=0.05,
                             label="Confidence threshold")
        vid_btn = gr.Button("Detect objects in video", variant="primary")
        vid_note = gr.Textbox(label="Result", interactive=False)
        vid_btn.click(detect_video, inputs=[vid_in, conf_vid],
                      outputs=[vid_out, vid_note])
        gr.Markdown("Video is sampled (every 3rd frame, max 60 frames) so it "
                    "finishes in reasonable time on a free CPU tier.")

    gr.Markdown("Model: **YOLOv8n** (nano, pretrained on COCO) · Runs on CPU · "
                "Original webcam app: `main.py` in this repo.")

if __name__ == "__main__":
    # No telemetry / version-check request at startup (also avoids a
    # network call that can fail behind sandboxed egress proxies).
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    port = int(os.environ.get("PORT", "7860"))
    demo.launch(server_name="0.0.0.0", server_port=port)
