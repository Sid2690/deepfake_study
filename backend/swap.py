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

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
ARTIFACTS = BACKEND_DIR / "artifacts"
BUFFALO_DIR = ARTIFACTS / "models" / "buffalo_l"
INSWAPPER_PATH = ARTIFACTS / "inswapper_128.onnx"

DET_SIZE = tuple(int(v) for v in os.environ.get("DET_SIZE", "640x640").split("x"))
# Full detection runs every DET_EVERY-th frame; in between, landmarks are
# propagated with sparse optical flow (faces barely move between adjacent
# frames, and detection is the dominant per-frame cost on CPU). Set
# DET_EVERY=1 to restore detect-every-frame behaviour.
DET_EVERY = max(1, int(os.environ.get("DET_EVERY", "8")))
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "3600"))
MAX_VIDEO_BYTES = int(float(os.environ.get("MAX_VIDEO_MB", "90")) * 1024 * 1024)
MAX_IMAGE_BYTES = int(float(os.environ.get("MAX_IMAGE_MB", "15")) * 1024 * 1024)

_LOCK = threading.Lock()
_LOADED = False
_APP = None
_SWAPPER = None


class SwapInputError(ValueError):
    """Raised for invalid uploads — the API turns these into clean messages."""


def _configure_onnxruntime_memory():
    """Trim ONNX Runtime's memory appetite for small CPU boxes.

    Disabling the CPU arena and the mem pattern keeps peak memory close to the
    raw weight size (about 1.1 GB for buffalo_l + inswapper) instead of letting
    the arena double it, so a 4 GB Actions runner or laptop can load the models.
    The inference speed cost is a few percent.
    """
    try:
        import onnxruntime as ort

        if getattr(ort, "_deepfake_memory_patched", False):
            return
        original_init = ort.InferenceSession.__init__

        def patched_init(self, *args, **kwargs):
            if kwargs.get("sess_options") is None:
                options = ort.SessionOptions()
                options.enable_cpu_mem_arena = False
                options.enable_mem_pattern = False
                threads = int(os.environ.get("ORT_THREADS", "0") or 0)
                options.intra_op_num_threads = threads if threads > 0 else max(1, min(os.cpu_count() or 2, 4))
                options.inter_op_num_threads = 1
                kwargs["sess_options"] = options
            original_init(self, *args, **kwargs)

        ort.InferenceSession.__init__ = patched_init
        ort._deepfake_memory_patched = True
    except Exception as exc:  # pragma: no cover
        print(f"Could not apply the ONNX Runtime memory trim: {exc}", flush=True)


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

        _configure_onnxruntime_memory()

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


class _FaceTracker:
    """Reuse detections across frames with cheap optical-flow landmark propagation.

    Full buffalo_l detection is the dominant per-frame cost on a CPU runner.
    Between detections, each face's landmarks are translated by the median
    sparse-LK flow of feature points sampled around that face, which costs a
    few milliseconds instead of a few hundred. A fresh detection happens every
    DET_EVERY frames (self-healing) and immediately whenever the flow looks
    unreliable: too few tracked points, per-face drift beyond MAX_SHIFT, or
    any tracking exception. Quality regresses at most one detection interval.
    """

    MAX_SHIFT = 80.0   # px per frame; beyond this the motion is too fast to trust
    MIN_POINTS = 12    # tracked points needed per face to trust the median shift

    def __init__(self, every: int):
        self.every = max(1, int(every))
        self.prev_gray = None
        self.prev_pts = None
        self.prev_assign = None
        self._faces = []
        self.age = 0

    def update_detection(self, gray, faces) -> None:
        self._faces = [
            {
                "bbox": np.asarray(f.bbox, dtype=np.float64).copy(),
                "kps": np.asarray(f.kps, dtype=np.float64).copy(),
                "det_score": float(f.det_score) if f.det_score is not None else 0.5,
            }
            for f in faces
        ]
        self.age = 0
        self.prev_gray = gray
        pts_list, assign = [], []
        for i, fd in enumerate(self._faces):
            x1, y1, x2, y2 = fd["bbox"]
            pad = 0.15 * max(x2 - x1, y2 - y1)
            rx0 = max(0, int(x1 - pad))
            ry0 = max(0, int(y1 - pad))
            rx1 = int(min(gray.shape[1] - 1, x2 + pad))
            ry1 = int(min(gray.shape[0] - 1, y2 + pad))
            roi = gray[ry0:ry1, rx0:rx1]
            if roi.shape[0] < 12 or roi.shape[1] < 12:
                continue
            pts = cv2.goodFeaturesToTrack(roi, maxCorners=90, qualityLevel=0.08, minDistance=6, blockSize=7)
            if pts is None:
                continue
            pts[:, 0, 0] += rx0
            pts[:, 0, 1] += ry0
            pts_list.append(pts)
            assign.extend([i] * len(pts))
        if pts_list:
            self.prev_pts = np.vstack(pts_list).astype(np.float32)
            self.prev_assign = np.asarray(assign, dtype=np.int32)
        else:
            self.prev_pts = None
            self.prev_assign = None

    def propagate(self, gray):
        """Return Face-like dicts for the current frame, or None to force detection."""
        if (
            self.every <= 1
            or self.prev_gray is None
            or self.prev_pts is None
            or self.prev_assign is None
            or not self._faces
        ):
            return None
        from insightface.app.common import Face

        pts, state, _err = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.prev_pts, None)
        good = state.ravel() == 1
        if int(good.sum()) < self.MIN_POINTS:
            return None

        out = []
        for i, fd in enumerate(self._faces):
            sel = good & (self.prev_assign == i)
            if int(sel.sum()) < self.MIN_POINTS:
                return None
            shift = np.median(pts[sel, 0] - self.prev_pts[sel, 0], axis=0)
            if float(np.abs(shift).max()) > self.MAX_SHIFT:
                return None
            bbox = fd["bbox"] + np.concatenate([shift, shift])
            kps = fd["kps"] + shift
            face = Face(
                bbox=bbox.astype(np.float32),
                kps=kps.astype(np.float32),
                det_score=np.float32(fd["det_score"]),
            )
            out.append(face)

        self.prev_gray = gray
        self.prev_pts = pts[good]
        self.prev_assign = self.prev_assign[good]
        self.age += 1
        return out


def _ffmpeg_exe():
    """System ffmpeg if present, else the static binary bundled with imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _has_audio(ffmpeg: str, video_path: Path) -> bool:
    """True when the source file carries at least one audio stream."""
    try:
        proc = subprocess.run(
            [ffmpeg, "-i", str(video_path)],
            capture_output=True, text=True, timeout=30,
        )
        return "Audio:" in proc.stderr
    except Exception:
        return False


def _reencode(raw_video: Path, original_video: Path, workdir: Path):
    """Re-encode the raw result to browser-playable H.264 MP4, muxing the
    original video's audio track (as AAC) onto the swapped frames.

    Returns (path, encoder_note). Falls back to the raw MPEG-4 Part 2 file
    only when no ffmpeg is available at all — browsers will not play that
    variant, and the UI says so. (That fallback is how a silent,
    unplayable result shipped before: the runner has no system ffmpeg.
    imageio-ffmpeg in requirements now guarantees a bundled binary.)
    """
    ffmpeg = _ffmpeg_exe()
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
    has_audio = _has_audio(ffmpeg, original_video)
    attempts = []
    if has_audio:
        attempts.append(
            (base + ["-map", "1:a:0", "-c:a", "aac", "-b:a", "160k", "-shortest", str(final_path)], True)
        )
    attempts.append((base + [str(final_path)], False))  # silent fallback
    for command, with_audio in attempts:
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=3600)
            if final_path.is_file() and final_path.stat().st_size > 0:
                return final_path, "h264 + aac (audio kept)" if with_audio else "h264 (silent)"
        except subprocess.CalledProcessError as exc:
            tail = exc.stderr.decode(errors="ignore")[-400:] if isinstance(exc.stderr, bytes) else str(exc.stderr or "")[-400:]
            print(f"ffmpeg attempt failed: {tail}", flush=True)
        except Exception as exc:  # timeout etc. — try the next rung
            print(f"ffmpeg attempt failed: {exc}", flush=True)
    return raw_video, "mpeg4-part2 (ffmpeg failed — may not play in-browser)"


QUALITY_PRESETS = {"best": 1, "balanced": 8, "fastest": 16}


def swap_video(
    source_image_bgr,
    video_path: str,
    progress_cb=None,
    workdir: str | None = None,
    det_every: int | str | None = None,
    frame_step: int = 1,
):
    """Swap the face from ``source_image_bgr`` onto every face in the video.

    ``det_every``: full detection interval — 1 detects on every frame (slowest,
    best tracking), 8 balances speed and quality, 16 favours speed. ``None``
    uses the DET_EVERY environment default. ``frame_step`` processes every
    Nth frame only (output fps divided by N, duration preserved) for a
    proportional speed-up on long clips.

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

    step = max(1, int(frame_step or 1))
    every = QUALITY_PRESETS.get(str(det_every or "").lower()) if det_every else None
    if every is None:
        every = max(1, int(det_every)) if det_every else DET_EVERY
    out_fps = max(1.0, fps / step)

    if not workdir:
        # Dedicated results folder: app.py passes it as a Gradio allowed_path
        # so the (password-gated) file endpoint can serve finished videos to
        # the Pages UI. Bare /tmp/swap-* dirs are refused by that endpoint.
        results_root = Path(os.environ.get("SWAP_OUTPUT_DIR", "/tmp/swap-outputs"))
        results_root.mkdir(parents=True, exist_ok=True)
        workdir = tempfile.mkdtemp(prefix="swap-", dir=str(results_root))
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raw_path = workdir / "swapped_raw.mp4"
    out = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise RuntimeError("Could not open the video writer.")

    started = time.perf_counter()
    processed = 0
    frames_seen = 0
    swapped_faces = 0
    detections = 0
    tracker = _FaceTracker(every)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break  # Exit if the video is finished
            frames_seen += 1

            # Frame sampling: process every step-th frame, keep duration by
            # writing at fps/step. Progress tracks frames seen, not written.
            if step > 1 and (frames_seen - 1) % step != 0:
                if progress_cb and frame_count:
                    progress_cb(min(0.99, frames_seen / frame_count), frames_seen, frame_count)
                continue

            # Detect fully only when the tracker says so; otherwise flow-
            # propagate the last known landmarks (a few ms instead of ~300 ms).
            faces = None
            if DET_EVERY > 1:
                try:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = tracker.propagate(gray)
                    if faces is None or tracker.age >= DET_EVERY:
                        faces = app.get(frame)
                        tracker.update_detection(gray, faces)
                        detections += 1
                except Exception as exc:
                    print(f"Face tracking fell back to full detection: {exc}", flush=True)
                    faces = app.get(frame)
                    detections += 1
            else:
                faces = app.get(frame)
                detections += 1

            # Create a copy of the frame for the result
            result = frame

            # Swap faces for each detected face in the video frame
            for target_face in faces:
                result = swapper.get(result, target_face, source_face, paste_back=True)
                swapped_faces += 1

            # Write the result frame to the output video
            out.write(result)
            processed += 1
            if progress_cb and frame_count:
                progress_cb(min(0.99, frames_seen / frame_count), frames_seen, frame_count)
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
        "source_frames": frames_seen,
        "swapped_faces": swapped_faces,
        "fps": round(out_fps, 2),
        "source_fps": round(fps, 2),
        "det_every": every,
        "frame_step": step,
        "width": width,
        "height": height,
        "duration_s": round(frames_seen / fps, 2) if fps else round(processed / out_fps, 2),
        "process_s": round(elapsed, 1),
        "input_mb": round(size_mb, 1),
        "encoder": encoder_note,
        "detections": detections,
        "model": "inswapper_128 (buffalo_l detection + recognition, CPU)",
    }
    return payload, str(result_path)
