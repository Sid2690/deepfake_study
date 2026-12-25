"""InsightFace video face-swap wrapper for the Deepfake Study backend.

This is the same pipeline the Hugging Face space
``Khanjanan1/InsightFace-Face_Swapper-on_video`` runs (buffalo_l face analysis
plus the 554 MB ``inswapper_128.onnx`` swap model), wrapped so it can serve a
small API on a CPU-only GitHub Actions runner:

* models load once, lazily, and are reused for every request;
* every detected face in every frame receives the source face;
* the result is re-encoded to browser-compatible H.264 with ffmpeg when
  available, optionally keeping the original audio track;
* frames, resolution and file size are capped so one rotation cannot be
  monopolised by a single request.

CPU only: a 4-core Actions runner needs roughly 1-2 s per frame.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
ARTIFACTS = BACKEND_DIR / "artifacts"
BUFFALO_DIR = ARTIFACTS / "models" / "buffalo_l"
INSWAPPER_PATH = ARTIFACTS / "inswapper_128.onnx"

DET_SIZE = (640, 640)
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "600"))
MAX_VIDEO_BYTES = int(float(os.environ.get("MAX_VIDEO_MB", "90")) * 1024 * 1024)
MAX_IMAGE_BYTES = int(float(os.environ.get("MAX_IMAGE_MB", "15")) * 1024 * 1024)

_LOCK = threading.Lock()
_LOADED = False
_APP = None
_SWAPPER = None


class SwapInputError(ValueError):
    """Raised for invalid uploads — the API turns these into clean messages."""


def load_models():
    """Load buffalo_l + inswapper_128 once and reuse them for every request."""
    global _LOADED, _APP, _SWAPPER
    if _LOADED:
        return _APP, _SWAPPER

    with _LOCK:
        if _LOADED:
            return _APP, _SWAPPER

        import cv2  # noqa: F401  (imported here so warm-up failures are logged, not fatal at import)
        import insightface
        from insightface.app import FaceAnalysis

        detector = next(
            (BUFFALO_DIR / name for name in ("det_10.onnx", "det_10g.onnx") if (BUFFALO_DIR / name).is_file()),
            None,
        )
        if detector is None or not (BUFFALO_DIR / "w600k_r50.onnx").is_file():
            raise FileNotFoundError(
                f"buffalo_l models are missing under {BUFFALO_DIR}; run backend/download_models.py"
            )
        if not INSWAPPER_PATH.is_file():
            raise FileNotFoundError(
                f"{INSWAPPER_PATH} is missing; run backend/download_models.py"
            )

        print("Loading buffalo_l (detection + recognition)…", flush=True)
        app = FaceAnalysis(
            name="buffalo_l",
            root=str(ARTIFACTS),
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1, det_size=DET_SIZE)

        print(f"Loading {INSWAPPER_PATH.name} ({INSWAPPER_PATH.stat().st_size / 1e6:.0f} MB)…", flush=True)
        swapper = insightface.model_zoo.get_model(
            str(INSWAPPER_PATH), providers=["CPUExecutionProvider"]
        )

        _APP, _SWAPPER, _LOADED = app, swapper, True
        print("Face-swap models ready.", flush=True)
    return _APP, _SWAPPER


def _largest_face(faces):
    """Faces come out unordered; swapping is driven by the most prominent one."""
    if faces is None or len(faces) == 0:
        return None
    return max(faces, key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])))


def _reencode(raw_video: Path, original_video: Path, workdir: Path):
    """Re-encode the raw result to H.264 MP4, keeping the source audio if possible.

    Returns (path, encoder_note). Falls back to the raw MPEG-4 Part 2 file when
    ffmpeg is unavailable — browsers will not play that variant, the UI says so.
    """
    ffmpeg = shutil.which("ffmpeg")
    final_path = workdir / "swapped_h264.mp4"
    if not ffmpeg:
        return raw_video, "mpeg4-part2 (ffmpeg unavailable — may not play in-browser)"

    base = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(raw_video),
        "-i", str(original_video),
        "-map", "0:v:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-movflags", "+faststart",
    ]
    attempts = [
        base + ["-map", "1:a?", "-c:a", "aac", "-b:a", "160k", "-shortest", str(final_path)],
        base + [str(final_path)],  # audio copy failed or not wanted
    ]
    for command in attempts:
        try:
            subprocess.run(command, check=True, capture_output=True)
            if final_path.is_file() and final_path.stat().st_size > 0:
                kept_audio = "1:a?" in command
                return final_path, "h264 + aac (audio kept)" if kept_audio else "h264 (silent)"
        except subprocess.CalledProcessError as exc:
            print(f"ffmpeg attempt failed: {exc.stderr[-400:] if exc.stderr else exc}", flush=True)
    return raw_video, "mpeg4-part2 (ffmpeg failed — may not play in-browser)"


def swap_video(
    source_image_bgr,
    video_path: str,
    progress_cb=None,
    workdir: str | None = None,
):
    """Swap the face from ``source_image_bgr`` onto every face in the video.

    Returns a status payload plus the output path, mirroring the HF space's
    behaviour with the addition of browser-friendly encoding and input caps.
    """
    import cv2

    app, swapper = load_models()

    source_faces = app.get(source_image_bgr)
    source_face = _largest_face(source_faces)
    if source_face is None:
        raise SwapInputError("No face detected in the source image — try a clearer, frontal photo.")

    video_path = Path(video_path)
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise SwapInputError("The uploaded video could not be read.")
    size_mb = video_path.stat().st_size / (1024 * 1024)

    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if width <= 0 or height <= 0:
        cap.release()
        raise SwapInputError("The video could not be decoded — try MP4 (H.264) or AVI.")

    if frame_count > MAX_FRAMES:
        cap.release()
        raise SwapInputError(
            f"This clip has about {frame_count} frames; the temporary server caps one job at "
            f"{MAX_FRAMES} frames (~{MAX_FRAMES / fps:.0f} s at {fps:.0f} fps). Please trim the video."
        )

    workdir = Path(workdir or tempfile.mkdtemp(prefix="swap-"))
    workdir.mkdir(parents=True, exist_ok=True)
    raw_path = workdir / "swapped_raw.mp4"
    out = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise RuntimeError("Could not open the video writer.")

    started = time.perf_counter()
    processed = 0
    swapped_faces = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = frame
            for target_face in app.get(frame):
                result = swapper.get(result, target_face, source_face, paste_back=True)
                swapped_faces += 1
            out.write(result)
            processed += 1
            if progress_cb and frame_count:
                progress_cb(min(0.99, processed / frame_count), processed, frame_count)
    finally:
        cap.release()
        out.release()

    if processed == 0:
        raise SwapInputError("The video contained no readable frames.")

    result_path, encoder_note = _reencode(raw_path, video_path, workdir)
    elapsed = time.perf_counter() - started

    payload = {
        "kind": "face-swap-status",
        "frames": processed,
        "swapped_faces": swapped_faces,
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "duration_s": round(processed / fps, 2),
        "process_s": round(elapsed, 1),
        "input_mb": round(size_mb, 1),
        "encoder": encoder_note,
        "model": "inswapper_128 (buffalo_l detection + recognition, CPU)",
    }
    return payload, str(result_path)
