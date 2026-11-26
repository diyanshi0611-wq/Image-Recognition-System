"""TensorFlow/Keras image classification and OpenCV computer vision diagnostics."""

from __future__ import annotations

import base64
import io
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Ensure bundled MSVC runtime DLLs in a Windows virtual environment are visible
# to TensorFlow's preload check even when the venv is invoked without activation.
if sys.platform == "win32":
    _exe_dir = Path(sys.executable).resolve().parent
    _venv_root = _exe_dir.parent
    for _dll_dir in (_exe_dir, _venv_root):
        if (_dll_dir / "msvcp140_1.dll").is_file():
            _dir_str = str(_dll_dir)
            if _dir_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = _dir_str + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(_dir_str)

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 40_000_000

DEFAULT_MODEL_KEY = "mobilenet_v2"
VALID_CROP_MODES = ("center_crop", "stretch")
MAX_DIAGNOSTIC_DIM = 1400


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as a valid image."""


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and constructors for a supported Keras ImageNet model."""

    key: str
    display_name: str
    short_name: str
    description: str
    approx_params: str
    approx_size_mb: int
    input_size: tuple[int, int]
    builder: Callable[..., tf.keras.Model]
    preprocess_fn: Callable[[np.ndarray], np.ndarray]
    decode_fn: Callable[..., list[list[tuple[str, str, float]]]]


MODEL_SPECS: dict[str, ModelSpec] = {
    "mobilenet_v2": ModelSpec(
        key="mobilenet_v2",
        display_name="MobileNetV2 (Fast)",
        short_name="MobileNetV2",
        description="Lightweight depthwise-separable CNN tuned for low-latency real-time inference.",
        approx_params="3.5M",
        approx_size_mb=14,
        input_size=(224, 224),
        builder=tf.keras.applications.MobileNetV2,
        preprocess_fn=tf.keras.applications.mobilenet_v2.preprocess_input,
        decode_fn=tf.keras.applications.mobilenet_v2.decode_predictions,
    ),
    "efficientnet_b0": ModelSpec(
        key="efficientnet_b0",
        display_name="EfficientNetB0 (Balanced)",
        short_name="EfficientNetB0",
        description="Compound-scaled architecture offering strong accuracy-to-speed efficiency.",
        approx_params="5.3M",
        approx_size_mb=29,
        input_size=(224, 224),
        builder=tf.keras.applications.EfficientNetB0,
        preprocess_fn=tf.keras.applications.efficientnet.preprocess_input,
        decode_fn=tf.keras.applications.efficientnet.decode_predictions,
    ),
    "resnet50_v2": ModelSpec(
        key="resnet50_v2",
        display_name="ResNet50V2 (High Accuracy)",
        short_name="ResNet50V2",
        description="Deep 50-layer residual network suited for complex multi-object scenes.",
        approx_params="25.6M",
        approx_size_mb=98,
        input_size=(224, 224),
        builder=tf.keras.applications.ResNet50V2,
        preprocess_fn=tf.keras.applications.resnet_v2.preprocess_input,
        decode_fn=tf.keras.applications.resnet_v2.decode_predictions,
    ),
}


@dataclass
class LoadedModelBundle:
    """Cached Keras classification model paired with its Grad-CAM extractor."""

    spec: ModelSpec
    model: tf.keras.Model
    grad_model: tf.keras.Model | None
    last_conv_layer_name: str | None


_CACHE_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, LoadedModelBundle] = {}


def _find_last_spatial_conv_layer(model: tf.keras.Model) -> str | None:
    """Locate the final 4D spatial feature-map layer before global pooling."""
    for layer in reversed(model.layers):
        output = getattr(layer, "output", None)
        if output is None:
            continue
        shape = getattr(output, "shape", None)
        if shape is not None and len(shape) == 4:
            height_dim, width_dim = shape[1], shape[2]
            if (height_dim is None or height_dim > 1) and (width_dim is None or width_dim > 1):
                return layer.name
    return None


def get_model_bundle(model_key: str) -> LoadedModelBundle:
    """Load (and cache) the requested Keras model and Grad-CAM sub-model."""
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unsupported model '{model_key}'.")

    with _CACHE_LOCK:
        if model_key in _MODEL_CACHE:
            return _MODEL_CACHE[model_key]

        spec = MODEL_SPECS[model_key]
        model = spec.builder(weights="imagenet")
        dummy = np.zeros((1, spec.input_size[0], spec.input_size[1], 3), dtype=np.float32)
        model(spec.preprocess_fn(dummy.copy()), training=False)

        last_conv_name = _find_last_spatial_conv_layer(model)
        grad_model: tf.keras.Model | None = None
        if last_conv_name is not None:
            try:
                grad_model = tf.keras.Model(
                    inputs=model.inputs,
                    outputs=[model.get_layer(last_conv_name).output, model.output],
                )
            except Exception:
                grad_model = None

        bundle = LoadedModelBundle(
            spec=spec,
            model=model,
            grad_model=grad_model,
            last_conv_layer_name=last_conv_name,
        )
        _MODEL_CACHE[model_key] = bundle
        return bundle


def warmup_default_model() -> None:
    """Pre-load the default model so the first user request is instantaneous."""
    get_model_bundle(DEFAULT_MODEL_KEY)


def list_models() -> list[dict[str, Any]]:
    """Return metadata and cache status for all supported models."""
    with _CACHE_LOCK:
        loaded_keys = set(_MODEL_CACHE.keys())
    return [
        {
            "key": spec.key,
            "display_name": spec.display_name,
            "short_name": spec.short_name,
            "description": spec.description,
            "approx_params": spec.approx_params,
            "approx_size_mb": spec.approx_size_mb,
            "input_size": list(spec.input_size),
            "is_default": spec.key == DEFAULT_MODEL_KEY,
            "loaded": spec.key in loaded_keys,
        }
        for spec in MODEL_SPECS.values()
    ]


def decode_and_normalize_image(image_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode raw bytes into an upright BGR OpenCV array with metadata.

    Handles EXIF orientation, transparent PNG/WebP compositing onto white,
    grayscale/palette modes, and large-photo downscaling for interactive display.
    """
    if not image_bytes:
        raise InvalidImageError("The uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img_format = (img.format or "IMAGE").upper()
            img.load()
            img = ImageOps.exif_transpose(img)

            orig_width, orig_height = img.size
            orig_mode = img.mode

            if orig_width <= 0 or orig_height <= 0:
                raise InvalidImageError("Image dimensions must be positive.")

            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                composited = Image.alpha_composite(background, rgba)
                rgb = composited.convert("RGB")
            else:
                rgb = img.convert("RGB")

            rgb_array = np.asarray(rgb, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as exc:
        raise InvalidImageError("Unable to decode image. Please upload a valid PNG, JPEG, WebP, BMP, or GIF file.") from exc

    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

    height, width = bgr.shape[:2]
    max_side = max(width, height)
    if max_side > MAX_DIAGNOSTIC_DIM:
        scale = MAX_DIAGNOSTIC_DIM / float(max_side)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    metadata = {
        "format": img_format,
        "original_mode": orig_mode,
        "original_width": int(orig_width),
        "original_height": int(orig_height),
        "analyzed_width": int(bgr.shape[1]),
        "analyzed_height": int(bgr.shape[0]),
        "aspect_ratio": round(orig_width / float(orig_height), 3),
    }
    return bgr, metadata


def prepare_model_input(
    bgr_img: np.ndarray,
    target_size: tuple[int, int],
    crop_mode: str,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Extract and resize the target region into an RGB uint8 tensor input."""
    height, width = bgr_img.shape[:2]
    target_h, target_w = target_size

    if crop_mode == "center_crop":
        side = min(height, width)
        x1 = (width - side) // 2
        y1 = (height - side) // 2
        x2 = x1 + side
        y2 = y1 + side
        region = bgr_img[y1:y2, x1:x2]
    else:
        x1, y1, x2, y2 = 0, 0, width, height
        region = bgr_img

    interp = cv2.INTER_AREA if (region.shape[0] > target_h or region.shape[1] > target_w) else cv2.INTER_CUBIC
    resized_bgr = cv2.resize(region, (target_w, target_h), interpolation=interp)
    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    return resized_rgb, (int(x1), int(y1), int(x2), int(y2))


def _encode_image_data_url(bgr_img: np.ndarray, *, ext: str = ".jpg", quality: int = 88) -> tuple[str, bytes]:
    """Encode a BGR image into bytes and a base64 data URL."""
    if ext == ".png":
        ok, encoded = cv2.imencode(".png", bgr_img)
        mime = "image/png"
    else:
        ok, encoded = cv2.imencode(".jpg", bgr_img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        mime = "image/jpeg"

    if not ok:
        raise RuntimeError("OpenCV failed to encode image preview.")

    raw_bytes = encoded.tobytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}", raw_bytes


def _extract_dominant_colors(bgr_img: np.ndarray, k: int = 5) -> list[dict[str, Any]]:
    """Use OpenCV k-means clustering on a downsampled frame to find dominant colors."""
    thumb = cv2.resize(bgr_img, (64, 64), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
    pixels = rgb.reshape(-1, 3).astype(np.float32)

    unique_count = len(np.unique(pixels.astype(np.uint8), axis=0))
    clusters = max(1, min(k, unique_count))
    if clusters == 1:
        mean_rgb = pixels[0].astype(int)
        return [
            {
                "hex": f"#{mean_rgb[0]:02x}{mean_rgb[1]:02x}{mean_rgb[2]:02x}",
                "percent": 100.0,
            }
        ]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 16, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels,
        clusters,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    counts = np.bincount(labels.flatten(), minlength=clusters)
    total = float(counts.sum()) or 1.0
    order = np.argsort(-counts)

    palette: list[dict[str, Any]] = []
    for idx in order:
        c = np.clip(np.round(centers[idx]), 0, 255).astype(int)
        palette.append(
            {
                "hex": f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}",
                "percent": round(float(counts[idx]) / total * 100.0, 1),
            }
        )
    return palette


def compute_cv_diagnostics(bgr_img: np.ndarray) -> tuple[dict[str, Any], str]:
    """Compute OpenCV quality telemetry and a stylized Canny edge visualization."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    sharpness_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if sharpness_var >= 180.0:
        sharpness_label = "Sharp"
    elif sharpness_var >= 55.0:
        sharpness_label = "Balanced"
    else:
        sharpness_label = "Soft"

    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    median_val = float(np.median(blurred))
    lower = int(max(10, 0.66 * median_val))
    upper = int(min(255, max(lower + 20, 1.33 * median_val)))
    edges = cv2.Canny(blurred, lower, upper)
    edge_density = round(float(np.count_nonzero(edges)) / float(edges.size) * 100.0, 2)

    # Render crisp cyan edges over a dark slate canvas for clear visual inspection.
    edge_canvas = np.full_like(bgr_img, (26, 20, 15))
    edge_mask = edges > 0
    edge_canvas[edge_mask] = (248, 189, 56)  # BGR for #38bdf8
    edges_data_url, _ = _encode_image_data_url(edge_canvas, ext=".png")

    diagnostics = {
        "sharpness_score": round(sharpness_var, 1),
        "sharpness_label": sharpness_label,
        "brightness": round(mean_brightness, 1),
        "brightness_pct": round(mean_brightness / 255.0 * 100.0, 1),
        "contrast": round(contrast_std, 1),
        "edge_density_pct": edge_density,
        "dominant_colors": _extract_dominant_colors(bgr_img, k=5),
    }
    return diagnostics, edges_data_url


def compute_gradcam_overlay(
    bundle: LoadedModelBundle,
    preprocessed_batch: np.ndarray,
    bgr_display: np.ndarray,
    crop_box: tuple[int, int, int, int],
    pred_index: int,
) -> str | None:
    """Compute a Grad-CAM attention heatmap mapped cleanly onto the display image."""
    if bundle.grad_model is None:
        return None

    img_tensor = tf.convert_to_tensor(preprocessed_batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = bundle.grad_model(img_tensor, training=False)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.nn.relu(heatmap)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) <= 1e-8:
        return None

    heatmap_np = (heatmap / max_val).numpy().astype(np.float32)

    x1, y1, x2, y2 = crop_box
    crop_w = max(1, x2 - x1)
    crop_h = max(1, y2 - y1)

    heatmap_resized = cv2.resize(heatmap_np, (crop_w, crop_h), interpolation=cv2.INTER_CUBIC)
    heatmap_uint8 = np.clip(heatmap_resized * 255.0, 0, 255).astype(np.uint8)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_TURBO)

    h, w = bgr_display.shape[:2]
    is_cropped = (x1, y1, x2, y2) != (0, 0, w, h)
    canvas = (bgr_display * 0.42).astype(np.uint8) if is_cropped else bgr_display.copy()

    crop_region = bgr_display[y1:y2, x1:x2]
    blended = cv2.addWeighted(crop_region, 0.52, colored_heatmap, 0.48, 0)
    canvas[y1:y2, x1:x2] = blended

    if is_cropped:
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (248, 189, 56), 2)

    gradcam_data_url, _ = _encode_image_data_url(canvas, ext=".jpg", quality=88)
    return gradcam_data_url


def format_imagenet_label(raw_label: str) -> str:
    """Convert ImageNet snake_case label into readable Title Case."""
    parts = [p for p in raw_label.replace("-", " ").split("_") if p]
    formatted: list[str] = []
    for part in parts:
        if part.isupper() or any(ch.isupper() for ch in part[1:]):
            formatted.append(part)
        else:
            formatted.append(part.capitalize())
    return " ".join(formatted)


def classify_image(
    image_bytes: bytes,
    *,
    model_key: str = DEFAULT_MODEL_KEY,
    top_k: int = 5,
    crop_mode: str = "center_crop",
    include_visuals: bool = True,
) -> dict[str, Any]:
    """Run full OpenCV preprocessing, TensorFlow classification, and Grad-CAM."""
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{model_key}'. Choose from: {', '.join(MODEL_SPECS)}.")
    if crop_mode not in VALID_CROP_MODES:
        crop_mode = "center_crop"
    safe_top_k = max(1, min(int(top_k), 10))

    bgr_display, image_info = decode_and_normalize_image(image_bytes)
    bundle = get_model_bundle(model_key)

    rgb_input, crop_box = prepare_model_input(bgr_display, bundle.spec.input_size, crop_mode)
    batch = np.expand_dims(rgb_input.astype(np.float32), axis=0)
    preprocessed = bundle.spec.preprocess_fn(batch)

    with _INFERENCE_LOCK:
        start_time = time.perf_counter()
        raw_preds = bundle.model.predict(preprocessed, verbose=0)
        inference_ms = (time.perf_counter() - start_time) * 1000.0

        top_class_index = int(np.argmax(raw_preds[0]))
        decoded = bundle.spec.decode_fn(raw_preds, top=safe_top_k)[0]

        gradcam_data_url: str | None = None
        if include_visuals:
            gradcam_data_url = compute_gradcam_overlay(
                bundle,
                preprocessed,
                bgr_display,
                crop_box,
                top_class_index,
            )

    predictions = [
        {
            "rank": idx + 1,
            "synset_id": synset_id,
            "raw_label": raw_label,
            "label": format_imagenet_label(raw_label),
            "confidence": round(float(score), 6),
            "confidence_pct": round(float(score) * 100.0, 2),
        }
        for idx, (synset_id, raw_label, score) in enumerate(decoded)
    ]

    diagnostics, edges_data_url = compute_cv_diagnostics(bgr_display)
    original_data_url, normalized_jpeg_bytes = _encode_image_data_url(bgr_display, ext=".jpg", quality=90)

    return {
        "model": {
            "key": bundle.spec.key,
            "display_name": bundle.spec.display_name,
            "short_name": bundle.spec.short_name,
            "last_conv_layer": bundle.last_conv_layer_name,
        },
        "crop_mode": crop_mode,
        "crop_box": {
            "x1": crop_box[0],
            "y1": crop_box[1],
            "x2": crop_box[2],
            "y2": crop_box[3],
        },
        "image_info": image_info,
        "inference_ms": round(inference_ms, 1),
        "predictions": predictions,
        "diagnostics": diagnostics,
        "visuals": {
            "original_data_url": original_data_url,
            "gradcam_data_url": gradcam_data_url,
            "edges_data_url": edges_data_url,
        },
        "_normalized_jpeg_bytes": normalized_jpeg_bytes,
    }
