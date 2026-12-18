#!/usr/bin/env python3
"""Overlay GLR 2D facial landmarks on an input face image.

Runs the GLR (GNM Landmark Regressor) TFLite model from this repo on a face
ROI and draws the predicted 729 landmarks (663 face + 66 tongue) back onto
the original image, colored by predicted uncertainty and connected using
the model's connectivity graph.

Example:
    python overlay_landmarks.py --image path/to/portrait.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

try:  # modern LiteRT runtime
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # fallback to the classic TFLite runtime
    from tflite_runtime.interpreter import Interpreter


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = REPO_ROOT / "v4_0" / "tflite" / "glr_head_small"


def load_metadata(model_dir: Path) -> dict:
    with open(model_dir / "metadata.json", encoding="utf-8") as f:
        return json.load(f)


def detect_face_box(image_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Detect the largest face with OpenCV's Haar cascade."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return int(x), int(y), int(x + w), int(y + h)


def extract_roi(
    image_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    roi_size: tuple[int, int],
    expansion_factor: float,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Crop an expanded square ROI around ``box``, pad, and resize.

    Returns the uint8 RGB ROI and the (x0, y0, width, height) of the ROI in
    original-image coordinates (x0/y0 may be negative when padding applies).
    """
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * expansion_factor)
    rx0, ry0 = cx - side / 2.0, cy - side / 2.0
    rx1, ry1 = rx0 + side, ry0 + side

    # Integer crop bounds clipped to the image; padding is added afterwards.
    cx0, cy0 = max(0, int(round(rx0))), max(0, int(round(ry0)))
    cx1, cy1 = min(img_w, int(round(rx1))), min(img_h, int(round(ry1)))
    crop = image_bgr[cy0:cy1, cx0:cx1]

    rw, rh = roi_size
    pad_l = int(round(cx0 - rx0))
    pad_t = int(round(cy0 - ry0))
    pad_r = int(round(rx1)) - cx1
    pad_b = int(round(ry1)) - cy1
    crop = cv2.copyMakeBorder(
        crop,
        max(0, pad_t),
        max(0, pad_b),
        max(0, pad_l),
        max(0, pad_r),
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    roi = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_LINEAR)
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    return roi_rgb, (rx0, ry0, rx1 - rx0, ry1 - ry0)


def run_model(
    model_path: Path, roi_rgb: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Run the TFLite model; returns (coordinates [729, 2], variances [729])."""
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    image = roi_rgb[None].astype(np.uint8)  # [1, 448, 448, 3]
    interpreter.set_tensor(input_details[0]["index"], image)
    interpreter.invoke()

    outputs = {}
    for detail in output_details:
        outputs[detail["name"]] = interpreter.get_tensor(detail["index"])
    coords = outputs["landmarks_pixel"][0].astype(np.float32)      # [729, 2]
    variances = outputs["landmarks_variances"][0, :, 0].astype(np.float32)
    return coords, variances


def overlay(
    image_bgr: np.ndarray,
    coords: np.ndarray,
    variances: np.ndarray,
    roi: tuple[float, float, float, float],
    connectivity: list[dict],
    roi_size: tuple[int, int],
) -> np.ndarray:
    """Draw landmarks (uncertainty-colored) and connectivity onto a copy."""
    out = image_bgr.copy()
    rx0, ry0, rw_img, rh_img = roi
    rw, rh = roi_size
    scale_x, scale_y = rw_img / rw, rh_img / rh
    pts = np.stack(
        [rx0 + coords[:, 0] * scale_x, ry0 + coords[:, 1] * scale_y], axis=1
    )

    # Color by uncertainty: green (confident) -> red (uncertain).
    sigma = np.sqrt(np.maximum(variances, 0.0))
    lo, hi = np.percentile(sigma, 5), np.percentile(sigma, 95)
    norm = np.clip((sigma - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    cmap = cv2.applyColorMap((norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET)
    colors = cmap.reshape(-1, 3)

    # Connectivity edges first, so the points sit on top.
    h, w = out.shape[:2]
    for edge in connectivity:
        p1 = tuple(np.round(pts[edge["first"]]).astype(int))
        p2 = tuple(np.round(pts[edge["second"]]).astype(int))
        if -w <= p1[0] <= 2 * w and -h <= p1[1] <= 2 * h and \
           -w <= p2[0] <= 2 * w and -h <= p2[1] <= 2 * h:
            cv2.line(out, p1, p2, (80, 80, 80), 1, cv2.LINE_AA)

    for (x, y), color in zip(pts, colors):
        if -w <= x <= 2 * w and -h <= y <= 2 * h:
            cv2.circle(
                out, (int(round(x)), int(round(y))), 2,
                tuple(int(c) for c in color), -1, cv2.LINE_AA,
            )

    # ROI box.
    cv2.rectangle(
        out,
        (int(round(rx0)), int(round(ry0))),
        (int(round(rx0 + rw_img)), int(round(ry0 + rh_img))),
        (0, 255, 0), 1,
    )
    cv2.putText(
        out,
        f"GLR: {len(pts)} landmarks  (color = uncertainty)",
        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"GLR: {len(pts)} landmarks  (color = uncertainty)",
        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA,
    )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", required=True, help="Input face image path")
    parser.add_argument(
        "--model-dir", default=str(DEFAULT_MODEL_DIR),
        help=f"Directory with model.tflite and metadata.json (default: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument("--output", default=None, help="Output image path")
    parser.add_argument(
        "--box", default=None,
        help="Optional face box 'x1,y1,x2,y2' to skip face detection",
    )
    parser.add_argument(
        "--expansion", type=float, default=None,
        help="ROI expansion factor (default: from metadata.json)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_dir = Path(args.model_dir)
    metadata = load_metadata(model_dir)
    roi_info = metadata["roi_info"]
    rw, rh = roi_info["roi_size"]["width"], roi_info["roi_size"]["height"]
    expansion = (
        args.expansion if args.expansion is not None
        else float(roi_info["expansion_factor"])
    )
    connectivity = metadata["signatures"][0]["tasks"][0]["landmarks"]["connectivity"]

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")

    if args.box:
        box = tuple(int(v) for v in args.box.split(","))
        assert len(box) == 4, "--box must be 'x1,y1,x2,y2'"
    else:
        box = detect_face_box(image)
        if box is None:
            print("WARNING: no face detected; using the full image as ROI")
            h, w = image.shape[:2]
            box = (0, 0, w, h)

    roi_rgb, roi_rect = extract_roi(image, box, (rw, rh), expansion)
    coords, variances = run_model(model_dir / "model.tflite", roi_rgb)
    result = overlay(image, coords, variances, roi_rect, connectivity, (rw, rh))

    output = args.output or str(Path(args.image).with_name(
        Path(args.image).stem + "_landmarks.png"
    ))
    cv2.imwrite(output, result)

    sigma = np.sqrt(np.maximum(variances, 0.0))
    print(f"Face box: {box}  ROI: {tuple(round(v, 1) for v in roi_rect)}")
    print(
        f"{len(coords)} landmarks predicted | "
        f"sigma px: mean {sigma.mean():.2f}, median {np.median(sigma):.2f}, "
        f"max {sigma.max():.2f}"
    )
    print(f"Saved overlay to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
