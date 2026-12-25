# deepfake_study

A study deployment of the InsightFace **video face swap**: a static web UI on
GitHub Pages backed by a temporary GitHub Actions model server — the same
architecture as [Sid2690/who-are-you](https://github.com/Sid2690/who-are-you),
with only the model changed.

- UI: <https://sid2690.github.io/deepfake_study/>
- Pipeline: [Khanjanan1/InsightFace-Face_Swapper-on_video](https://huggingface.co/spaces/Khanjanan1/InsightFace-Face_Swapper-on_video)
  (a duplicate of `debatable/InsightFace-Face_Swapper-on_video`) — InsightFace
  `buffalo_l` face analysis plus the 554 MB `inswapper_128.onnx` swap model.
  A source photo is applied to every face in every frame of the target video.

## How it works

The GitHub Pages site is only a static front end. Inference runs on an
Actions runner behind a Cloudflare quick tunnel, restarted four times a day
by the `.github/workflows/temporary-model-server.yml` workflow (nothing runs
unless a rotation is active). The workflow publishes the current endpoint and
its expiry into `face-swap/backend.json`, which the UI fetches on load.

## Layout

| Path | What it is |
| --- | --- |
| `face-swap/` | static UI (HTML/CSS/JS) deployed to GitHub Pages |
| `face-swap/backend.json` | current temporary endpoint + expiry (written by the workflow) |
| `backend/app.py` | Gradio API that the Pages UI calls through the tunnel |
| `backend/swap.py` | InsightFace wrapper: lazy load, per-frame detect + swap, caps |
| `backend/download_models.py` | fetches the ~830 MB of artifacts once per Actions-cache miss |
| `backend/artifacts/` | download target (git-ignored, cached by the workflow) |
| `.github/workflows/temporary-model-server.yml` | 6-hour rotating inference server |
| `.github/workflows/deploy-pages.yml` | UI-only Pages deploy |

## Model artifacts

| File | Size | Source |
| --- | --- | --- |
| `inswapper_128.onnx` | ~554 MB | HF space `Khanjanan1/InsightFace-Face_Swapper-on_video` (mirror: `ezioruan/inswapper_128.onnx`) |
| `buffalo_l` pack (`det_10.onnx`, `w600k_r50.onnx`, …) | ~278 MB | [insightface v0.7 release](https://github.com/deepinsight/insightface/releases/tag/v0.7) |

Only `det_10.onnx` (detection + 5-point landmarks) and `w600k_r50.onnx`
(recognition) are loaded at runtime; the swap needs the source embedding and
the target keypoints, nothing else.

## Limits (CPU runner)

| Cap | Value |
| --- | --- |
| Upload | 90 MB video, 15 MB image (Cloudflare quick-tunnel body limit) |
| Frames | 600 per job (`MAX_FRAMES` env), errors past that — trim the clip |
| Speed | roughly 1–2 s per frame on a 4-core runner |
| Audio | kept via ffmpeg re-encode when present, otherwise silent |
| Privacy | uploads live only in runner temp storage and are discarded when the rotation ends |

## Verify the backend locally

```
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
python backend/download_models.py        # ~830 MB from insightface/HF
SKIP_WARMUP=0 python backend/app.py      # Gradio on http://127.0.0.1:7860
```

## Running the temporary server

Actions tab → **Temporary 6-hour face-swap server** → *Run workflow*. The
runner downloads (or restores from cache) the artifacts, starts the Gradio
API, opens a quick tunnel, republishes the Pages UI with the fresh endpoint
and keeps everything alive until the next rotation, six hours later.

## Responsible use

This repo exists to study how face-swap pipelines work, not to impersonate
anyone. Only upload media of yourself or of people who have consented, label
swapped outputs as synthetic when shared, and don't use the result to deceive.
Synthetic media of real people without consent is harmful — and in many
jurisdictions illegal.

## Licence

MIT — see [LICENSE](LICENSE). The models follow their upstream terms:
insightface is MIT; `inswapper_128.onnx` and the buffalo packs carry
insightface's research-use terms — see the [insightface model zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo).
