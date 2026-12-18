#!/usr/bin/env python3
"""Generate a 3D face avatar from a single input image.

Pipeline (GNM Prediction):
  1. GLR (LandmarkModel) predicts dense 2D landmarks and localizes the face.
  2. GMR (GMRModel) regresses GNM Head identity / expression / pose params.
  3. GNM Head evaluates the parameters into a 3D mesh.

Outputs (in --output-dir):
  <stem>_avatar.obj / .glb   Posed avatar mesh (expression + head pose)
  <stem>_identity.obj       Neutral avatar mesh (identity only)
  <stem>_preview.png        Rendered turntable-style previews of the avatar
  <stem>_overlay.png        Avatar rendered over the input image
  <stem>_params.npz         Raw GNM parameters (identity/expression/rot/trans)

Example:
  python generate_avatar.py --image path/to/portrait.jpg --output-dir avatars
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import trimesh

from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy
from gnm.shape.visualization import render_common
from gnm.shape.visualization import render_gnm_mitsuba

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_LANDMARK_DIR = REPO_ROOT / "v4_0" / "tflite" / "glr_head_small"
UINT8_MAX = 255.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", required=True, help="Input face image path")
    parser.add_argument(
        "--output-dir", default="avatars", help="Directory for avatar outputs"
    )
    parser.add_argument(
        "--landmark-model-dir", default=str(DEFAULT_LANDMARK_DIR),
        help="Local GLR checkpoint dir (metadata.json + model.tflite). If it "
             "does not exist, the preset is downloaded instead.",
    )
    parser.add_argument(
        "--landmark-preset", default="edge_xxs",
        choices=[p.value for p in catalog.LandmarkModelPreset],
        help="GLR preset used when the local checkpoint is unavailable",
    )
    parser.add_argument(
        "--gmr-preset", default="vit_large",
        choices=[p.value for p in catalog.GMRModelPreset],
        help="GMR preset to load",
    )
    parser.add_argument(
        "--no-render", action="store_true",
        help="Skip Mitsuba rendering (mesh export only)",
    )
    return parser.parse_args()


def load_landmark_model(args: argparse.Namespace) -> landmarks.LandmarkModel:
    local_dir = Path(args.landmark_model_dir)
    if (local_dir / "model.tflite").exists() and (local_dir / "metadata.json").exists():
        print(f"Loading GLR from local checkpoint: {local_dir}")
        return landmarks.LandmarkModel.from_custom_dir(str(local_dir))
    print(f"Downloading GLR preset: {args.landmark_preset}")
    return landmarks.LandmarkModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset(args.landmark_preset),
    )


def render_previews(
    gnm_model: gnm_numpy.GNM, vertices: np.ndarray, size: tuple[int, int],
) -> list[np.ndarray]:
    """Renders front, three-quarter and profile views."""
    renders = []
    for angle_deg in (0.0, 35.0, 80.0):
        world_to_camera = render_common.get_look_at_world_to_camera(
            gnm_model, vertices, azimuthal_angle=angle_deg
        )
        camera_to_image = render_common.get_fill_factor_camera_to_image(
            gnm_model, vertices, image_size=size
        )
        rendered = render_gnm_mitsuba.render_gnm(
            gnm_np=gnm_model,
            vertices=vertices,
            world_to_camera=world_to_camera,
            camera_to_image=camera_to_image,
            image_size=size,
            background_color=(1.0, 1.0, 1.0),
        )
        renders.append(
            np.clip(np.round(rendered * UINT8_MAX), 0, UINT8_MAX).astype(np.uint8)
        )
    return renders


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise SystemExit(f"Could not read image: {args.image}")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]

    # 1. GLR landmarks + face box.
    print("Loading GLR...")
    landmark_model = load_landmark_model(args)
    detector = iterative_detector.IterativeDetector(model=landmark_model)
    boxes = detector.predict_from_image(image)
    if not boxes:
        raise SystemExit("No face detected in the input image.")
    print(f"Detected face box: {boxes[0]}")

    # 2. GMR parameters.
    print(f"Loading GMR ({args.gmr_preset})...")
    gmr_model = gmr.GMRModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.GMRModelPreset(args.gmr_preset),
        signature="inference_with_camera_to_image",
    )
    roi = gmr_model.roi_from_box(boxes[0])
    intrinsics = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
    print("Predicting GNM Head parameters...")
    prediction = gmr_model.predict_from_rois(
        [image], [roi], camera_to_image=intrinsics.crop([roi])
    )
    identity = np.asarray(prediction.identity[0])
    expression = np.asarray(prediction.expression[0])
    rotations = np.asarray(prediction.rotations[0])
    translation = np.asarray(prediction.translation[0])
    print(
        f"Parameters: identity {identity.shape}, expression {expression.shape}, "
        f"rotations {rotations.shape}, translation {translation.shape}"
    )

    # 3. Evaluate the GNM Head mesh.
    print("Loading GNM Head shape model...")
    gnm_model = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
    )
    print("Evaluating avatar mesh...")
    vertices = np.asarray(
        gnm_model(
            identity=identity,
            expression=expression,
            rotations=rotations,
            translation=translation,
        )
    )
    neutral = np.asarray(
        gnm_model(
            identity=identity,
            expression=np.zeros(gnm_model.expression_dim),
            rotations=np.zeros((gnm_model.num_joints, 3)),
            translation=np.zeros(3),
        )
    )
    triangles = np.asarray(gnm_model.triangles)
    print(f"Mesh: {vertices.shape[0]} vertices, {triangles.shape[0]} triangles")

    # 4. Export meshes and parameters.
    avatar_obj = output_dir / f"{stem}_avatar.obj"
    avatar_glb = output_dir / f"{stem}_avatar.glb"
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    mesh.export(avatar_obj)
    mesh.export(avatar_glb)
    trimesh.Trimesh(vertices=neutral, faces=triangles, process=False).export(
        output_dir / f"{stem}_identity.obj"
    )
    np.savez(
        output_dir / f"{stem}_params.npz",
        identity=identity, expression=expression,
        rotations=rotations, translation=translation,
    )
    print(f"Saved avatar mesh: {avatar_obj} (+ .glb, identity .obj, params .npz)")

    # 5. Render previews and an overlay on the input image.
    if not args.no_render:
        print("Rendering previews with Mitsuba...")
        preview_size = (512, 512)
        renders = render_previews(gnm_model, vertices, preview_size)
        strip = np.concatenate(renders, axis=1)
        cv2.imwrite(
            str(output_dir / f"{stem}_preview.png"),
            cv2.cvtColor(strip, cv2.COLOR_RGB2BGR),
        )
        overlay = render_gnm_mitsuba.render_gnm(
            gnm_np=gnm_model,
            vertices=vertices,
            world_to_camera=np.eye(4, dtype=np.float32),
            camera_to_image=intrinsics.camera_to_image[0],
            image_size=(width, height),
            background_color=image,
        )
        overlay_uint8 = np.clip(
            np.round(overlay * UINT8_MAX), 0, UINT8_MAX
        ).astype(np.uint8)
        cv2.imwrite(
            str(output_dir / f"{stem}_overlay.png"),
            cv2.cvtColor(overlay_uint8, cv2.COLOR_RGB2BGR),
        )
        print(f"Saved previews: {output_dir / f'{stem}_preview.png'}, "
              f"{output_dir / f'{stem}_overlay.png'}")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
