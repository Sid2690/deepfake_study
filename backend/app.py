"""Gradio inference API for the Deepfake Study video face swap (CPU, InsightFace inswapper_128).

The static GitHub Pages UI uploads a source image and a target video, calls
`predict`, and renders the result video from the JSON payload; the Blocks UI
below is a readable fallback for anyone opening the temporary tunnel directly.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import gradio as gr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cv2  # noqa: E402

from swap import (  # noqa: E402
    MAX_FRAMES,
    MAX_IMAGE_BYTES,
    MAX_VIDEO_BYTES,
    SwapInputError,
    load_models,
    swap_video,
)

CUSTOM_CSS = """
:root { --paper: #f7f8fa; --surface: #ffffff; --ink: #20242a; --muted: #777e88; --line: #e5e8ed; --accent: #526276; --accent-soft: #eef1f5; }
body, .gradio-container { background: var(--paper) !important; color: var(--ink) !important; }
.gradio-container { max-width: 1120px !important; margin: 0 auto !important; padding: 30px 26px 56px !important; }
footer { display: none !important; }
#app-shell { gap: 24px; }
.app-header { display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid var(--line); padding: 2px 0 20px; margin-bottom: 34px; }
.brand-lockup { display:flex; align-items:center; gap:11px; }
.brand-glyph { width:34px; height:34px; display:grid; place-items:center; border:1px solid #d3d9e1; border-radius:9px; color:var(--accent); font:700 17px Georgia,serif; }
.brand-name { font:600 15px/1.2 system-ui,sans-serif; letter-spacing:-.02em; }
.header-meta { color:var(--muted); font-size:12px; letter-spacing:.02em; }
.page-intro { margin: 0 0 25px; }
.eyebrow { text-transform:uppercase; letter-spacing:.14em; font-size:10px; font-weight:700; color:var(--accent); margin:0 0 10px; }
.page-title { font:500 clamp(30px,4vw,42px)/1.08 Georgia,'Times New Roman',serif; letter-spacing:-.035em; margin:0 0 10px; color:var(--ink); }
.page-copy { color:var(--muted); font-size:14px; line-height:1.6; margin:0; max-width:620px; }
.workspace { border:1px solid var(--line) !important; border-radius:14px !important; background:var(--surface) !important; padding:20px !important; box-shadow:0 6px 24px rgba(25,35,25,.035); }
button { min-height:40px !important; font-size:13px !important; }
button.primary { background:#343b46 !important; border:1px solid #343b46 !important; border-radius:6px !important; color:white !important; font-weight:550 !important; box-shadow:none !important; }
.output-shell { min-height:310px; border:1px solid var(--line); background:#fff; border-radius:14px; padding:20px; }
.result-note { color:#959a93; font-size:10px; line-height:1.5; margin-top:16px; padding-top:12px; border-top:1px solid var(--line); }
"""

_WARM_LOCK = threading.Lock()
_WARM = False


def warm_up() -> bool:
    """Load both models (about 830 MB) before the first visitor arrives."""
    global _WARM
    with _WARM_LOCK:
        if not _WARM:
            print("Loading face-swap models…", flush=True)
            load_models()
            _WARM = True
            print("Face-swap models ready.", flush=True)
    return _WARM


QUALITY_CHOICES = ["Best", "Balanced", "Fastest"]
SAMPLING_CHOICES = ["All frames", "Every 2nd frame", "Every 3rd frame"]
QUALITY_MAP = {"Best": 1, "Balanced": None, "Fastest": 16}  # None = server default
STEP_MAP = {"All frames": 1, "Every 2nd frame": 2, "Every 3rd frame": 3}


def predict(source_image, target_video, quality_mode, sample_mode, progress=gr.Progress()):
    """Swap the face from the source image onto every face in the video."""
    if source_image is None:
        raise gr.Error("Upload a source image first.")
    if target_video is None:
        raise gr.Error("Upload a target video first.")
    det_every = QUALITY_MAP.get(quality_mode, None)
    frame_step = STEP_MAP.get(sample_mode, 1)

    if isinstance(source_image, dict):  # gr.Image could hand back a file dict in some modes
        image_path = source_image.get("path")
        if image_path and os.path.getsize(image_path) > MAX_IMAGE_BYTES:
            raise gr.Error("The source image exceeds the 15 MB limit.")
        bgr = cv2.imread(image_path)
        if bgr is None:
            raise gr.Error("The source image could not be decoded.")
    else:
        bgr = cv2.cvtColor(source_image, cv2.COLOR_RGB2BGR)
    video_file = target_video.get("path") if isinstance(target_video, dict) else target_video
    if not video_file or not os.path.isfile(str(video_file)):
        raise gr.Error("The uploaded video could not be found on the server.")
    if os.path.getsize(str(video_file)) > MAX_VIDEO_BYTES:
        raise gr.Error("The video exceeds the 90 MB upload limit (Cloudflare tunnel cap).")

    def _cb(fraction, done, total):
        progress(min(0.99, float(fraction)), desc=f"Swapping faces — frame {done} / {total}")

    t0 = time.perf_counter()
    try:
        payload, out_path = swap_video(
            bgr, str(video_file), progress_cb=_cb,
            det_every=det_every, frame_step=frame_step,
        )
    except SwapInputError as exc:
        raise gr.Error(str(exc)) from exc
    payload["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out_path, payload


with gr.Blocks(title="Deepfake Study — Face Swap", css=CUSTOM_CSS, theme=gr.themes.Base()) as demo:
    gr.HTML(
        """
        <header class="app-header">
          <div class="brand-lockup"><div class="brand-glyph">D</div><div class="brand-name">Deepfake Study</div></div>
          <div class="header-meta">Video face swap · InsightFace inswapper_128 · CPU</div>
        </header>
        <section class="page-intro">
          <p class="eyebrow">A synthetic-media study</p>
          <h1 class="page-title">Swap a face onto a video</h1>
          <p class="page-copy">Upload a reference photo and a short clip. InsightFace finds every face in every frame and rebuilds them with the reference identity. Runs on a temporary Actions server — upload only media you have consent to use, and label the result as synthetic.</p>
        </section>
        """
    )

    with gr.Row(elem_id="app-shell", equal_height=True):
        with gr.Column(scale=6, min_width=320):
            with gr.Group(elem_classes=["workspace"]):
                src = gr.Image(label="Source image (the identity to apply)", type="numpy")
                vid = gr.Video(label="Target video (MP4 or AVI, 90 MB / 3,600 frames max)")
                quality = gr.Radio(
                    QUALITY_CHOICES,
                    value="Balanced",
                    label="Detection quality — full face detection frequency",
                    info="Best re-detects every frame (~1 s/frame). Balanced tracks landmarks and re-detects every 8th (~0.3–0.5 s/frame). Fastest re-detects every 16th.",
                )
                sampling = gr.Radio(
                    SAMPLING_CHOICES,
                    value="All frames",
                    label="Frame sampling — process every Nth frame",
                    info="Each step divides processing time; output duration is preserved by lowering fps. All frames keeps full smoothness.",
                )
                with gr.Row():
                    btn = gr.Button("Swap faces", variant="primary", scale=3)
                    clr = gr.Button("Clear", variant="secondary", scale=1)
        with gr.Column(scale=5, min_width=300):
            out_video = gr.Video(label="Swapped video")
            status = gr.JSON(label="Status data", visible=False)

    btn.click(predict, inputs=[src, vid, quality, sampling], outputs=[out_video, status])
    clr.click(lambda: (None, None, "Balanced", "All frames", None, None), outputs=[src, vid, quality, sampling, out_video, status])

    gr.HTML(
        f"<div class='result-note'>Study deployment of the InsightFace video face swap. Caps per job: "
        f"{MAX_FRAMES} frames, 90 MB video, 15 MB image. Time depends on the quality and sampling settings.</div>"
    )


if __name__ == "__main__":
    # Load the models in the background so the HTTP port opens immediately —
    # the workflow's readiness probe (and the tunnel) then succeed even while
    # the 1.1 GB of weights are still loading. Requests that arrive early
    # simply wait on the loader lock inside swap_video.
    if os.environ.get("SKIP_WARMUP", "") not in {"1", "true", "yes"}:
        def _warm():
            try:
                warm_up()
            except Exception as exc:  # keep the UI up even if the weights are missing
                print(f"Warm-up failed: {exc}", flush=True)

        threading.Thread(target=_warm, name="model-warmup", daemon=True).start()
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
