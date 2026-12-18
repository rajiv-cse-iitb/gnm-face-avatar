# GNM Face Tools

Two small scripts built on Google's **GLR** (GNM Landmark Regressor) and the
**GNM** (Generative aNthropometric Model) ecosystem:

| Script | What it does |
| :--- | :--- |
| `overlay_landmarks.py` | Predicts 729 dense 2D facial landmarks (663 face + 66 tongue) with per-point uncertainty from a face photo and overlays them on the image. |
| `generate_avatar.py` | Lifts a face photo into a 3D GNM Head avatar: GLR landmarks → GMR identity/expression/pose parameters → 3D mesh, exported as OBJ/GLB with rendered turntable previews and an overlay on the input photo. |

Both use a single cropped face; they are not multi-person detectors.

## Model weights (not included in this repository)

Checkpoints are intentionally not committed here. Download references:

- **GLR (landmark regressor)** – `google/glr-v4`:
  - Hugging Face: https://huggingface.co/google/glr-v4
  - Small (ViT Edge XXS, ~33 MB): https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/model.tflite
  - Large (ViT-L, ~1.59 GB): https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_large/model.tflite
  - `metadata.json` sits next to each `model.tflite` in the same folders.
  - Kaggle mirror: https://www.kaggle.com/models/google/glr-v4
- **GMR + GNM Head shape model** – part of the GNM Python package
  ([google/GNM](https://github.com/google/GNM)). Weights download
  automatically on first use and are cached in `~/.cache/gnm/`.

The GLR model details are reproduced in [MODEL_CARD.md](MODEL_CARD.md).

## Setup

Python 3.12+ is recommended.

```bash
uv venv .venv --python 3.12

# For overlay_landmarks.py
uv pip install --python .venv/bin/python numpy "opencv-python-headless<5" ai-edge-litert pillow

# For generate_avatar.py (installs JAX, Mitsuba, LiteRT, ...)
git clone https://github.com/google/GNM.git
uv pip install --python .venv/bin/python -e "GNM[predict-all]"
```

`opencv-python-headless` is pinned below 5 because OpenCV 5 removed
`cv2.CascadeClassifier` (used for face detection in `overlay_landmarks.py`).

## Usage

### 2D landmarks overlay

Place `model.tflite` and `metadata.json` from the GLR download under
`v4_0/tflite/glr_head_small/` (or pass `--model-dir`):

```bash
python overlay_landmarks.py --image path/to/portrait.jpg
# -> path/to/portrait_landmarks.png (729 landmarks, colored by uncertainty)
```

Options: `--model-dir`, `--output`, `--box x1,y1,x2,y2` (skip detection),
`--expansion` (ROI padding, default from `metadata.json`).

### 3D avatar from an image

```bash
python generate_avatar.py --image path/to/portrait.jpg --output-dir avatars
```

Outputs:

- `avatars/<stem>_avatar.obj` / `.glb` – posed avatar mesh
- `avatars/<stem>_identity.obj` – neutral identity mesh
- `avatars/<stem>_params.npz` – raw GNM parameters
- `avatars/<stem>_preview.png` – front / three-quarter / profile renders
- `avatars/<stem>_overlay.png` – avatar rendered over the input image

Options: `--landmark-model-dir`, `--landmark-preset`, `--gmr-preset`,
`--no-render`.

## License

Code in this repository is licensed under the Apache License 2.0
(see [LICENSE](LICENSE)). The GLR and GNM models and weights are
distributed by Google under their own Apache 2.0 terms.
