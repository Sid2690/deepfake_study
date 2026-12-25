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
import uuid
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
# Job store + queue scheduler. A swap can run for many minutes, so its state
# lives server-side under a client-generated id. The Pages UI polls
# /api/job/{id} / /api/jobs; closing the tab (or logging in from another
# device) re-attaches to the same server-side jobs. The most recently
# submitted job is the "featured" (last) job: after any login the UI shows
# it — running progress or finished result — until the user clears it.
# Finished jobs stay listed/downloadable for the whole 6-hour server
# session; clearing only unpins the featured job, it never deletes results.
# When the server rotates, the in-memory store is gone with it.
#
# Scheduling: the runner has 4 CPU cores and one swap already saturates
# them (ORT thread pool), so the default is SERIES (1 at a time — fastest
# total throughput, predictable ETAs, no oversubscription). The owner can
# switch to 2-at-a-time parallel from the UI; each job is then slower and
# total time is similar, but a short job can finish sooner alongside a
# long one. RAM is not the constraint (16 GB; models are loaded once and
# shared, each job streams frame-by-frame).
# ---------------------------------------------------------------------------
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
_FEATURED_JOB_ID = None
PER_FRAME_ESTIMATE_S = {"Best": 1.0, "Balanced": 0.4, "Fastest": 0.25}
MAX_PARALLEL = 2
try:
    _CONCURRENCY = max(1, min(MAX_PARALLEL, int(os.environ.get("JOB_CONCURRENCY", "1"))))
except ValueError:
    _CONCURRENCY = 1
_SCHED_COND = threading.Condition()
_SCHED_STARTED = False
_RUNNING_THREADS: dict[str, threading.Thread] = {}


class _JobCancelled(Exception):
    """Raised inside the swap progress callback when a cancel is requested."""


def _job_put(job_id: str, **fields) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job.update(fields)


def _job_get(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def _notify_scheduler() -> None:
    with _SCHED_COND:
        _SCHED_COND.notify_all()


def _prune_jobs_locked() -> None:
    if len(_JOBS) <= 500:
        return
    finished = sorted(
        (j for j in _JOBS.values() if j.get("status") in ("done", "error", "cancelled")),
        key=lambda j: j.get("finished_at") or 0,
    )
    for old in finished[: len(_JOBS) - 500]:
        if old["job_id"] != _FEATURED_JOB_ID:
            _JOBS.pop(old["job_id"], None)


def _register_job(job_id, quality, sampling, image_name="", video_name="",
                  estimate_s=None, status="queued", image_path=None, video_path=None):
    """Create a job record and make it the featured (last) job."""
    global _FEATURED_JOB_ID
    with _JOBS_LOCK:
        _prune_jobs_locked()
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": status,
            "progress": 0.0,
            "desc": "Queued" if status == "queued" else "Starting…",
            "payload": None,
            "error": None,
            "quality": quality,
            "sampling": sampling,
            "image_name": image_name or "",
            "video_name": video_name or "",
            "estimate_s": estimate_s,
            "queued_at": time.time(),
            "seq": time.time_ns(),
            "started_at": None,
            "finished_at": None,
            "cancel_requested": False,
            "frames_done": None,
            "frames_total": None,
            "video_path": None,
            "_image_path": image_path,
            "_video_path": video_path,
        }
        _FEATURED_JOB_ID = job_id
    return _job_get(job_id)


def _set_featured(job_id) -> None:
    global _FEATURED_JOB_ID
    with _JOBS_LOCK:
        _FEATURED_JOB_ID = job_id


def _featured():
    with _JOBS_LOCK:
        return _FEATURED_JOB_ID


def _estimate_seconds(frames, quality, sampling):
    if not frames:
        return None
    per_frame = PER_FRAME_ESTIMATE_S.get(quality, 0.4)
    step = STEP_MAP.get(sampling, 1)
    return round(min(int(frames), MAX_FRAMES) * per_frame / step, 1)


def _probe_frames(path):
    """fps/frames/duration/resolution of a server-side video file."""
    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {
        "fps": round(fps, 3),
        "frames": frames,
        "duration_s": round(frames / fps, 2) if fps > 0 and frames > 0 else 0.0,
        "width": width,
        "height": height,
        "capped_frames": max(0, frames - MAX_FRAMES),
    }


def _remaining_s(job, now) -> float:
    if job.get("status") == "running":
        p = float(job.get("progress") or 0.0)
        if job.get("started_at") and p > 0.03:
            return max(0.0, (now - job["started_at"]) * (1 - p) / p)
        return max(0.0, (job.get("estimate_s") or 0.0) * (1 - min(p, 0.99)))
    if job.get("status") == "queued":
        return float(job.get("estimate_s") or 0.0)
    return 0.0


def _job_summaries():
    """Newest-first job summaries with queue position and ETA-to-finish.

    ETAs simulate the worker slots: each running job frees its slot in
    `_remaining_s`; queued jobs are dealt onto the earliest-free slot in
    submission order, so `eta_s` answers "submitted now, done in ~eta_s".
    """
    with _JOBS_LOCK:
        jobs = [dict(j) for j in _JOBS.values()]

    now = time.time()
    slots = sorted(_remaining_s(j, now) for j in jobs if j.get("status") == "running")
    capacity = max(1, _CONCURRENCY)
    while len(slots) < capacity:
        slots.append(0.0)
    queued = sorted(
        (j for j in jobs if j.get("status") == "queued"),
        key=lambda j: j.get("seq") or 0,
    )
    for index, job in enumerate(queued):
        slot = min(range(len(slots)), key=lambda k: slots[k])
        job["starts_in_s"] = round(slots[slot], 1)
        job["eta_s"] = round(slots[slot] + _remaining_s(job, now), 1)
        job["queue_position"] = index + 1
        slots[slot] += _remaining_s(job, now)
    for job in jobs:
        if job.get("status") == "running":
            job["eta_s"] = round(_remaining_s(job, now), 1)
            job["queue_position"] = 0
            job["starts_in_s"] = 0
        elif job.get("status") != "queued":
            job["eta_s"] = 0
            job["queue_position"] = 0
            job["starts_in_s"] = 0

    summaries = []
    for job in sorted(jobs, key=lambda j: j.get("seq") or 0, reverse=True):
        summaries.append({
            "job_id": job["job_id"],
            "status": job.get("status"),
            "progress": job.get("progress") or 0.0,
            "desc": job.get("desc"),
            "quality": job.get("quality"),
            "sampling": job.get("sampling"),
            "image_name": job.get("image_name") or "",
            "video_name": job.get("video_name") or "",
            "created_at": job.get("queued_at"),
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
            "estimate_s": job.get("estimate_s"),
            "eta_s": job.get("eta_s"),
            "queue_position": job.get("queue_position"),
            "starts_in_s": job.get("starts_in_s"),
            "frames_done": job.get("frames_done"),
            "frames_total": job.get("frames_total"),
            "error": job.get("error"),
            "has_video": bool(job.get("video_path")),
            "video_path": job.get("video_path") if job.get("status") == "done" else None,
        })
    return summaries


def _execute_job(job_id, image_source, video_path, quality_mode, sample_mode, progress_fn=None):
    """Run one swap to completion, updating the job record throughout.

    On every exit path the store reflects the outcome (done / error /
    cancelled) — callers (scheduler thread or the Gradio wrapper) only
    decide how to surface raised exceptions. Cancellation is cooperative:
    the per-frame callback raises _JobCancelled, which swap_video lets
    propagate (its finally releases capture/writer).
    """
    det_every = QUALITY_MAP.get(quality_mode, None)
    frame_step = STEP_MAP.get(sample_mode, 1)
    current = _job_get(job_id) or {}
    _job_put(
        job_id,
        status="running",
        desc="Starting…",
        started_at=current.get("started_at") or time.time(),
    )

    def _fail(exc):
        _job_put(job_id, status="error", error=str(exc), finished_at=time.time())
        raise exc

    try:
        if current.get("cancel_requested"):
            raise _JobCancelled()
        if isinstance(image_source, dict):  # gr.Image file dict in some modes
            image_path = image_source.get("path")
        elif isinstance(image_source, str):
            image_path = image_source
        else:
            image_path = None
        if image_path is not None:
            if not os.path.isfile(image_path):
                raise ValueError("The uploaded image could not be found on the server.")
            if os.path.getsize(image_path) > MAX_IMAGE_BYTES:
                raise ValueError("The source image exceeds the 15 MB limit.")
            bgr = cv2.imread(image_path)
            if bgr is None:
                raise ValueError("The source image could not be decoded.")
        else:
            bgr = cv2.cvtColor(image_source, cv2.COLOR_RGB2BGR)
        if not video_path or not os.path.isfile(str(video_path)):
            raise ValueError("The uploaded video could not be found on the server.")
        if os.path.getsize(str(video_path)) > MAX_VIDEO_BYTES:
            raise ValueError("The video exceeds the 90 MB upload limit (Cloudflare tunnel cap).")
    except _JobCancelled:
        _job_put(job_id, status="cancelled", desc="Cancelled", error=None, finished_at=time.time())
        raise
    except Exception as exc:
        _fail(exc)

    def _cb(fraction, done, total):
        job = _job_get(job_id)
        if job is not None and job.get("cancel_requested"):
            raise _JobCancelled()
        _job_put(
            job_id,
            progress=min(0.99, float(fraction)),
            desc=f"Frame {done} / {total}",
            frames_done=done,
            frames_total=total,
        )
        if progress_fn:
            progress_fn(float(fraction), done, total)

    t0 = time.perf_counter()
    try:
        payload, out_path = swap_video(
            bgr, str(video_path), progress_cb=_cb,
            det_every=det_every, frame_step=frame_step,
        )
    except _JobCancelled:
        _job_put(job_id, status="cancelled", desc="Cancelled", error=None, finished_at=time.time())
        raise
    except SwapInputError as exc:
        _fail(exc)
    except Exception as exc:  # never leave a zombie "running" job behind
        _fail(exc)

    payload["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    payload["job_id"] = job_id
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


def _run_job_thread(job_id: str) -> None:
    job = _job_get(job_id)
    try:
        if job is not None:
            _execute_job(
                job_id,
                job.get("_image_path"),
                job.get("_video_path"),
                job.get("quality"),
                job.get("sampling"),
            )
    except _JobCancelled:
        pass  # store already updated by _execute_job
    except Exception as exc:  # store already updated; keep the scheduler alive
        print(f"Job {job_id} failed: {exc}", flush=True)
    finally:
        with _SCHED_COND:
            _RUNNING_THREADS.pop(job_id, None)
            _SCHED_COND.notify_all()


def _scheduler_loop() -> None:
    """Start queued jobs whenever a worker slot is free (see _CONCURRENCY)."""
    while True:
        to_start = None
        with _SCHED_COND:
            while to_start is None:
                with _JOBS_LOCK:
                    running = [j for j in _JOBS.values() if j.get("status") == "running"]
                    queued = sorted(
                        (j for j in _JOBS.values() if j.get("status") == "queued"),
                        key=lambda j: j.get("seq") or 0,
                    )
                    if queued and len(running) < _CONCURRENCY and len(_RUNNING_THREADS) < MAX_PARALLEL:
                        pick = queued[0]
                        pick["status"] = "running"
                        pick["started_at"] = time.time()
                        pick["desc"] = "Starting…"
                        to_start = pick["job_id"]
                if to_start is None:
                    _SCHED_COND.wait(timeout=2)
        worker = threading.Thread(
            target=_run_job_thread, args=(to_start,),
            name=f"job-{to_start[:8]}", daemon=True,
        )
        _RUNNING_THREADS[to_start] = worker
        worker.start()


def _ensure_scheduler() -> None:
    global _SCHED_STARTED
    if _SCHED_STARTED:
        return
    _SCHED_STARTED = True
    threading.Thread(target=_scheduler_loop, name="job-scheduler", daemon=True).start()


def predict(source_image, target_video, quality_mode, sample_mode, job_id="", progress=gr.Progress()):
    """Gradio Blocks/API wrapper: run the same job immediately.

    The Pages UI normally submits via /api/submit (queued + schedulable);
    this path remains for the Blocks fallback UI and direct API callers.
    """
    if source_image is None:
        raise gr.Error("Upload a source image first.")
    if target_video is None:
        raise gr.Error("Upload a target video first.")
    job_id = (job_id or "").strip() or f"blocks-{int(time.time() * 1000)}"
    video_file = target_video.get("path") if isinstance(target_video, dict) else target_video
    image_name = ""
    if isinstance(source_image, dict):
        image_name = os.path.basename(str(source_image.get("path") or ""))
    elif isinstance(source_image, str):
        image_name = os.path.basename(source_image)
    _register_job(
        job_id, quality_mode, sample_mode,
        image_name=image_name,
        video_name=os.path.basename(str(video_file or "")),
        status="running",
    )
    _job_put(job_id, started_at=time.time())

    def _progress(fraction, done, total):
        progress(min(0.99, fraction), desc=f"Swapping faces — frame {done} / {total}")

    try:
        return _execute_job(
            job_id, source_image, video_file, quality_mode, sample_mode,
            progress_fn=_progress,
        )
    except _JobCancelled as exc:
        raise gr.Error("Job cancelled.") from exc
    except (SwapInputError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc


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
            "concurrency": _CONCURRENCY,
            "max_parallel": MAX_PARALLEL,
        }

    @app.get("/api/jobs", dependencies=_gated())
    def _jobs_list():
        """All jobs this server session (newest first) + featured pointer."""
        summaries = _job_summaries()
        return {
            "jobs": summaries,
            "featured_job_id": _featured(),
            "concurrency": _CONCURRENCY,
            "running": sum(1 for j in summaries if j["status"] == "running"),
            "queued": sum(1 for j in summaries if j["status"] == "queued"),
        }

    @app.post("/api/submit", dependencies=_gated())
    def _submit_job(payload: dict):
        """Queue a swap. Body: {job_id?, image_path, video_path, quality,
        sampling, image_name?, video_name?} — paths are the ones returned
        by /gradio_api/upload. Returns the job summary (queued + ETA)."""
        payload = payload or {}
        image_path = str(payload.get("image_path") or "")
        video_path = str(payload.get("video_path") or "")
        for label, path in (("image", image_path), ("video", video_path)):
            if not path or ".." in path or not os.path.isfile(path):
                raise HTTPException(status_code=400, detail=f"The uploaded {label} could not be found on the server.")
        if os.path.getsize(image_path) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=400, detail="The source image exceeds the 15 MB limit.")
        if os.path.getsize(video_path) > MAX_VIDEO_BYTES:
            raise HTTPException(status_code=400, detail="The video exceeds the 90 MB upload limit (Cloudflare tunnel cap).")

        job_id = str(payload.get("job_id") or "").strip() or uuid.uuid4().hex
        quality = str(payload.get("quality") or "Balanced")
        sampling = str(payload.get("sampling") or "All frames")
        try:
            frames = _probe_frames(video_path).get("frames") or 0
        except Exception:
            frames = 0
        _register_job(
            job_id, quality, sampling,
            image_name=str(payload.get("image_name") or os.path.basename(image_path)),
            video_name=str(payload.get("video_name") or os.path.basename(video_path)),
            estimate_s=_estimate_seconds(frames, quality, sampling),
            status="queued",
            image_path=image_path,
            video_path=video_path,
        )
        _ensure_scheduler()
        _notify_scheduler()
        for summary in _job_summaries():
            if summary["job_id"] == job_id:
                return summary
        return {"job_id": job_id, "status": "queued"}

    @app.post("/api/job/{job_id}/cancel", dependencies=_gated())
    def _cancel_job(job_id: str):
        """Cancel a queued job outright, or a running job cooperatively."""
        job = _job_get(job_id)
        if job is None:
            return JSONResponse({"status": "unknown", "job_id": job_id}, status_code=404)
        if job["status"] == "queued":
            _job_put(job_id, status="cancelled", desc="Cancelled", error=None, finished_at=time.time())
            _notify_scheduler()
        elif job["status"] == "running":
            _job_put(job_id, cancel_requested=True, desc="Cancelling…")
        for summary in _job_summaries():
            if summary["job_id"] == job_id:
                return summary
        return {"job_id": job_id, "status": job["status"]}

    @app.post("/api/featured", dependencies=_gated())
    def _set_featured_route(payload: dict):
        """Pin an existing job as the featured (last-shown) result."""
        job_id = str((payload or {}).get("job_id") or "")
        if _job_get(job_id) is None:
            return JSONResponse({"status": "unknown", "job_id": job_id}, status_code=404)
        _set_featured(job_id)
        return {"featured_job_id": job_id}

    @app.post("/api/featured/clear", dependencies=_gated())
    def _clear_featured_route():
        """Unpin the featured result. Jobs are NOT deleted — every result
        stays listed and downloadable until the server rotates."""
        _set_featured(None)
        return {"featured_job_id": None}

    @app.post("/api/settings", dependencies=_gated())
    def _settings_route(payload: dict):
        """Server-wide processing mode: 1 = series (default), 2 = parallel."""
        global _CONCURRENCY
        try:
            value = int((payload or {}).get("concurrency", _CONCURRENCY))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="concurrency must be 1 or 2.")
        _CONCURRENCY = max(1, min(MAX_PARALLEL, value))
        _notify_scheduler()
        return {"concurrency": _CONCURRENCY}

    @app.get("/api/job/{job_id}", dependencies=_gated())
    def _job_status(job_id: str):
        """Poll a swap job's live state (survives page reloads/logins)."""
        job = _job_get(job_id)
        if job is None:
            return JSONResponse({"status": "unknown", "job_id": job_id}, status_code=404)
        for summary in _job_summaries():
            if summary["job_id"] == job_id:
                job["eta_s"] = summary["eta_s"]
                job["queue_position"] = summary["queue_position"]
                job["starts_in_s"] = summary["starts_in_s"]
                break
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
        return _probe_frames(path)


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
    _ensure_scheduler()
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
