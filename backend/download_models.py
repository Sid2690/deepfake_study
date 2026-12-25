"""Fetch the face-swap model artifacts once per Actions-cache miss; inference runs locally.

Two artifacts, about 830 MB total:

* ``buffalo_l`` — InsightFace's detection/recognition pack (det_10.onnx face
  detector with 5-point landmarks, w600k_r50.onnx recognition) from the
  insightface v0.7 GitHub release. Extracted into
  ``backend/artifacts/models/buffalo_l/``.
* ``inswapper_128.onnx`` — the 554 MB face-swapping model, taken from the
  public Hugging Face space this study reproduces:
  ``Khanjanan1/InsightFace-Face_Swapper-on_video`` (itself a duplicate of
  ``debatable/InsightFace-Face_Swapper-on_video``).
"""
from pathlib import Path
import shutil
import zipfile

import requests
from huggingface_hub import hf_hub_download

BACKEND_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
BUFFALO_DIR = MODELS_DIR / "buffalo_l"

BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
# det_10g (detection + 5-point kps; the pack's current detector, named det_10
# in older releases) and w600k_r50 (recognition) are the only models the swap
# pipeline needs.
BUFFALO_DETECTOR = ("det_10.onnx", "det_10g.onnx")
BUFFALO_RECOGNIZER = "w600k_r50.onnx"


def _buffalo_missing() -> list[str]:
    required = [BUFFALO_DIR / BUFFALO_RECOGNIZER]
    if not any((BUFFALO_DIR / name).is_file() for name in BUFFALO_DETECTOR):
        required.insert(0, BUFFALO_DIR / BUFFALO_DETECTOR[0])
    return [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]

INSWAPPER_REPO = "Khanjanan1/InsightFace-Face_Swapper-on_video"
INSWAPPER_FILE = "inswapper_128.onnx"
INSWAPPER_FALLBACK_URL = (
    "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
)
INSWAPPER_MIN_BYTES = 500_000_000  # the real file is about 554 MB
INSWAPPER_SHA256 = ""  # filled in by download_models.py when first verified


def _stream_download(url: str, destination: Path, label: str) -> None:
    """Download `url` to `destination` with coarse progress reporting."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        done = 0
        next_mark = 0
        with open(destination, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                done += len(chunk)
                if total and done >= next_mark:
                    print(f"  {label}: {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
                    next_mark = done + 64 * 1024 * 1024
    if total and done < total:
        raise RuntimeError(f"{label}: download truncated ({done} of {total} bytes)")


def _collect_buffalo_files() -> None:
    """Normalise every known zip layout into BUFFALO_DIR.

    The v0.7 release zip stores the .onnx files flat, so extractall(MODELS_DIR)
    leaves them at models/*.onnx; other mirrors nest them under models/buffalo_l/
    (which IS BUFFALO_DIR). Whatever the layout, make sure the required files
    end up in BUFFALO_DIR.
    """
    BUFFALO_DIR.mkdir(parents=True, exist_ok=True)
    if (BUFFALO_DIR / BUFFALO_RECOGNIZER).is_file():
        return  # already in place (nested layout or a previous run)
    flat = [item for item in MODELS_DIR.iterdir() if item.is_file() and item.suffix == ".onnx"]
    for src in flat:
        dst = BUFFALO_DIR / src.name
        if not dst.is_file():
            shutil.move(str(src), str(dst))


def _fetch_buffalo() -> None:
    if not _buffalo_missing():
        print("Using cached buffalo_l pack in backend/artifacts/models/buffalo_l", flush=True)
        return

    zip_path = ARTIFACTS_DIR / "buffalo_l.zip"
    last_error: Exception | None = None
    # Two attempts: a download or extraction failure must never poison the
    # Actions cache with a broken zip, so every failure deletes it first.
    for attempt in (1, 2):
        try:
            if (
                not zip_path.is_file()
                or zip_path.stat().st_size == 0
                or not zipfile.is_zipfile(zip_path)
            ):
                if zip_path.exists():
                    zip_path.unlink()
                print(f"Downloading buffalo_l pack from {BUFFALO_URL} (attempt {attempt})", flush=True)
                _stream_download(BUFFALO_URL, zip_path, "buffalo_l.zip")
                if not zipfile.is_zipfile(zip_path):
                    raise RuntimeError("buffalo_l.zip is not a valid zip archive after download")

            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(MODELS_DIR)
            _collect_buffalo_files()

            still_missing = _buffalo_missing()
            if not still_missing:
                zip_path.unlink(missing_ok=True)
                print(f"buffalo_l pack ready in {BUFFALO_DIR}", flush=True)
                return
            raise RuntimeError(f"buffalo_l pack incomplete after extraction, missing: {still_missing}")
        except Exception as exc:
            last_error = exc
            print(f"buffalo_l attempt {attempt} failed: {exc}", flush=True)
            zip_path.unlink(missing_ok=True)

    raise RuntimeError(f"buffalo_l pack could not be prepared: {last_error}")


def _fetch_inswapper() -> None:
    destination = ARTIFACTS_DIR / INSWAPPER_FILE
    if destination.is_file() and destination.stat().st_size >= INSWAPPER_MIN_BYTES:
        print(
            f"Using cached {INSWAPPER_FILE} ({destination.stat().st_size:,} bytes)",
            flush=True,
        )
        return

    print(f"Downloading {INSWAPPER_FILE} (about 554 MB) from HF space {INSWAPPER_REPO}", flush=True)
    try:
        hf_hub_download(
            repo_id=INSWAPPER_REPO,
            repo_type="space",
            filename=INSWAPPER_FILE,
            local_dir=str(ARTIFACTS_DIR),
        )
    except Exception as exc:  # network hiccup or repo unavailable: try the mirror
        print(f"hf_hub_download failed ({exc}); trying the mirror URL", flush=True)
        _stream_download(INSWAPPER_FALLBACK_URL, destination, INSWAPPER_FILE)

    if not destination.is_file() or destination.stat().st_size < INSWAPPER_MIN_BYTES:
        raise RuntimeError(f"The face-swap model did not download correctly: {destination}")
    print(f"{INSWAPPER_FILE} ready ({destination.stat().st_size:,} bytes)", flush=True)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    _fetch_buffalo()
    _fetch_inswapper()
    total = sum(f.stat().st_size for f in ARTIFACTS_DIR.rglob("*") if f.is_file())
    print(f"All face-swap artifacts present, {total:,} bytes in {ARTIFACTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
