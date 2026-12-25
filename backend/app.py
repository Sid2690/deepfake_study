"""Gradio inference API for the Deepfake Study video face swap (CPU, InsightFace inswapper_128).

The static GitHub Pages UI uploads a source image and a target video, calls
`predict`, and renders the result video from the JSON payload; the Blocks UI
below is a readable fallback for anyone opening the temporary tunnel directly.
"""
import hmac
import json
import os
import sys
import threading
import time
from pathlib import Path

import gradio as gr
from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse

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

# ---------------------------------------------------------------------------
# Job store. A swap can run for many minutes, so its state lives server-side
# under a client-generated id. The Pages UI saves that id in localStorage and
# polls /api/job/{id}; if the tab is closed and reopened (or the page reloads)
# the job is picked up where it left off. When the 6-hour server rotates, the
# in-memory store is gone with it — the UI then reports "server restarted".
# ---------------------------------------------------------------------------
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
JOB_TTL = 6 * 3600


def _job_put(job_id: str, **fields) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job.update(fields)


def _job_get(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def predict(source_image, target_video, quality_mode, sample_mode, job_id="", progress=gr.Progress()):
    """Swap the face from the source image onto every face in the video."""
    if source_image is None:
        raise gr.Error("Upload a source image first.")
    if target_video is None:
        raise gr.Error("Upload a target video first.")
    det_every = QUALITY_MAP.get(quality_mode, None)
    frame_step = STEP_MAP.get(sample_mode, 1)
    job_id = (job_id or "").strip() or f"blocks-{int(time.time() * 1000)}"

    with _JOBS_LOCK:
        # Bound the store: a public server can accumulate jobs for hours.
        if len(_JOBS) > 500:
            finished = sorted(
                (j for j in _JOBS.values() if j.get("status") in ("done", "error")),
                key=lambda j: j.get("finished_at") or 0,
            )
            for old in finished[: len(_JOBS) - 500]:
                _JOBS.pop(old["job_id"], None)
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "progress": 0.0,
            "desc": "Starting…",
            "payload": None,
            "error": None,
            "quality": quality_mode,
            "sampling": sample_mode,
            "started_at": time.time(),
            "finished_at": None,
        }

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
        _job_put(
            job_id,
            progress=min(0.99, float(fraction)),
            desc=f"Frame {done} / {total}",
            frames_done=done,
            frames_total=total,
        )

    t0 = time.perf_counter()
    try:
        payload, out_path = swap_video(
            bgr, str(video_file), progress_cb=_cb,
            det_every=det_every, frame_step=frame_step,
        )
    except SwapInputError as exc:
        _job_put(job_id, status="error", error=str(exc), finished_at=time.time())
        raise gr.Error(str(exc)) from exc
    except Exception as exc:  # never leave the UI polling a zombie job
        _job_put(job_id, status="error", error=str(exc), finished_at=time.time())
        raise
    payload["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    _job_put(
        job_id,
        status="done",
        progress=1.0,
        desc="Complete",
        payload=payload,
        video_path=out_path,
        finished_at=time.time(),
    )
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
                job_id_box = gr.Textbox(value="", visible=False, label="job id")
        with gr.Column(scale=5, min_width=300):
            out_video = gr.Video(label="Swapped video")
            status = gr.JSON(label="Status data", visible=False)

    btn.click(predict, inputs=[src, vid, quality, sampling, job_id_box], outputs=[out_video, status])
    clr.click(lambda: (None, None, "Balanced", "All frames", "", None, None), outputs=[src, vid, quality, sampling, job_id_box, out_video, status])

    gr.HTML(
        f"<div class='result-note'>Study deployment of the InsightFace video face swap. Caps per job: "
        f"{MAX_FRAMES} frames, 90 MB video, 15 MB image. Time depends on the quality and sampling settings.</div>"
    )


# ---------------------------------------------------------------------------
# Password gate. The deployment owner sets the repository secret `security`
# (the workflow passes it through as the `security` environment variable).
# When set, every Gradio API call must carry the matching X-FaceSwap-Token
# header; the Pages UI asks the visitor for the password once per session and
# then sends it on every request. When the secret is absent the server is
# open, exactly as before.
#
# Gradio's `auth_dependency` guards the whole app (including /gradio_api and
# the result-file download). Custom routes must be added *after* launch()
# because launch() rebuilds the FastAPI app, and they are NOT covered by
# `auth_dependency` — so /healthz (readiness probe) and /api/deepfake-status
# (preflight: tells the UI a password is required) stay public, while the
# job/probe helpers check the same header token explicitly.
# ---------------------------------------------------------------------------
PASSWORD = os.environ.get("security", "").strip()


def _auth_dependency(request):
    if not PASSWORD:
        return "anonymous"
    token = request.headers.get("x-faceswap-token", "")
    return "visitor" if hmac.compare_digest(token, PASSWORD) else None


async def _require_token(request: Request):
    if PASSWORD and not hmac.compare_digest(
        request.headers.get("x-faceswap-token", ""), PASSWORD
    ):
        raise HTTPException(status_code=401, detail="Unauthorized")


def _gated():
    return [Depends(_require_token)] if PASSWORD else []


def _add_helper_routes(app) -> None:
    @app.get("/healthz")
    def _healthz():
        return {"ok": True, "password_required": bool(PASSWORD)}

    @app.get("/api/deepfake-status")
    def _server_status():
        """Public server metadata used by the Pages UI."""
        return {
            "password_required": bool(PASSWORD),
            "model": "inswapper_128 (buffalo_l)",
            "max_frames": MAX_FRAMES,
            "max_video_mb": MAX_VIDEO_BYTES // (1024 * 1024),
            "max_image_mb": MAX_IMAGE_BYTES // (1024 * 1024),
        }

    @app.get("/api/job/{job_id}", dependencies=_gated())
    def _job_status(job_id: str):
        """Poll a swap job's live state (survives page reloads)."""
        job = _job_get(job_id)
        if job is None:
            return JSONResponse({"status": "unknown", "job_id": job_id}, status_code=404)
        return job

    @app.post("/api/probe", dependencies=_gated())
    def _probe_video(video: dict):
        """Read a video's duration / fps / frame count so the UI can estimate.

        Only metadata is returned; the path must point at a real file that the
        upload endpoint just created.
        """
        path = str((video or {}).get("path") or "")
        if not path or ".." in path or not os.path.isfile(path):
            raise gr.Error("The uploaded video could not be found on the server.")
        cap = cv2.VideoCapture(path)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
        duration = round(frames / fps, 2) if fps > 0 and frames > 0 else 0.0
        return {
            "fps": round(fps, 3),
            "frames": frames,
            "duration_s": duration,
            "width": width,
            "height": height,
            "capped_frames": max(0, frames - MAX_FRAMES),
        }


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

    # swap.py writes finished videos under SWAP_OUTPUT_DIR; allow Gradio's
    # (auth-gated) file endpoint to serve exactly that folder so the Pages UI
    # can fetch results with the password header and play them from a blob.
    _results_dir = os.environ.get("SWAP_OUTPUT_DIR", "/tmp/swap-outputs")
    Path(_results_dir).mkdir(parents=True, exist_ok=True)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
        prevent_thread_lock=True,
        auth_dependency=_auth_dependency,
        allowed_paths=[_results_dir],
    )
    _add_helper_routes(demo.app)
    if PASSWORD:
        print("Password gate enabled (secret 'security').", flush=True)
    print(f"Gradio API listening on http://0.0.0.0:7860", flush=True)
    # launch() runs the server in a background thread; keep this process alive.
    threading.Event().wait()
