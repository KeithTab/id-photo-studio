#!/usr/bin/env python3
"""Create a 480x640 ID photo from a portrait.

The tool removes the background with ISNet, scales and centres the subject
against common Chinese exam-photo geometry, and writes a 300 DPI JPEG.
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_URL = (
    "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
    "isnet-general-use.onnx"
)
BG_COLORS = {
    "blue": (100, 197, 255),
    "white": (255, 255, 255),
    "gray": (240, 240, 240),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate a 480x640, 300 DPI ID photo."
    )
    p.add_argument("input", type=Path, help="input portrait (JPEG or PNG)")
    p.add_argument(
        "--bg",
        nargs="+",
        choices=sorted(BG_COLORS),
        default=["blue", "white"],
        help="background colour(s), default: blue white",
    )
    p.add_argument("--out-dir", type=Path, default=Path("."))
    p.add_argument("--model", type=Path, default=Path("models/isnet-general-use.onnx"))
    p.add_argument(
        "--face-width",
        type=float,
        default=220,
        help="target cheek-to-cheek width in pixels (180-300), default: 220",
    )
    return p.parse_args()


def ensure_model(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading ISNet model to {path} (~178 MB) ...")
    urllib.request.urlretrieve(MODEL_URL, path)


def segment(rgb: np.ndarray, model_path: Path) -> np.ndarray:
    """Return a float alpha matte in [0, 1]."""
    h, w = rgb.shape[:2]
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    small = np.asarray(
        Image.fromarray(rgb).resize((1024, 1024), Image.LANCZOS),
        dtype=np.float32,
    )
    x = np.transpose((small / 255.0 - 0.5), (2, 0, 1))[None]
    pred = session.run([out.name], {inp.name: x})[0][:, 0]
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
    alpha = Image.fromarray((pred[0] * 255).astype(np.uint8), "L")
    return np.asarray(alpha.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0


def detect_face(rgb: np.ndarray) -> tuple[int, int, int, int]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(120, 120))
    if len(faces) == 0:
        raise RuntimeError("No face detected. Use a clear, front-facing portrait.")
    return max(faces, key=lambda f: f[2] * f[3])


def detect_eye_line(rgb: np.ndarray, face: tuple[int, int, int, int]) -> float:
    x, y, w, h = face
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )
    roi = gray[y : y + h, x : x + w]
    eyes = eye_cascade.detectMultiScale(
        roi, 1.05, 5, minSize=(max(18, w // 14), max(18, w // 14))
    )
    candidates = [
        (ex + ew / 2, ey + eh / 2)
        for ex, ey, ew, eh in eyes
        if ey + eh / 2 < h * 0.62
    ]
    if len(candidates) >= 2:
        candidates.sort(key=lambda p: p[1])
        top_two = candidates[:2]
        if abs(top_two[0][0] - top_two[1][0]) > w * 0.18:
            return float(y + np.mean([p[1] for p in top_two]))
    return float(y + h * 0.42)


def composition_scale(
    head_top: float, eye_y: float, face_width: float, target_face: float
) -> float:
    target_face = float(np.clip(target_face, 185, 295))
    scale = target_face / max(face_width, 1.0)
    # Keep the head top in 50..110 px and the eye line in 200..300 px.
    for _ in range(4):
        top = head_top * scale
        eyes = eye_y * scale
        if top < 52:
            scale *= 55 / max(top, 1)
        elif top > 105:
            scale *= 95 / top
        if eyes < 215:
            scale *= 225 / max(eyes, 1)
        elif eyes > 290:
            scale *= 275 / eyes
        scale = float(np.clip(scale, 0.25, 1.2))
    return scale


def jpeg_bytes(image: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    image.save(
        buf,
        format="JPEG",
        quality=quality,
        subsampling=0,
        dpi=(300, 300),
        optimize=True,
        progressive=False,
    )
    return buf.getvalue()


def encode_40kb(image: Image.Image) -> tuple[bytes, int]:
    """Pick the highest quality that stays in the 20-40 KB target range."""
    best: tuple[bytes, int] | None = None
    for quality in range(84, 59, -2):
        data = jpeg_bytes(image, quality)
        if len(data) <= 40000:
            best = (data, quality)
            break
    if best is None:
        best = (jpeg_bytes(image, 60), 60)
    if len(best[0]) < 20000:
        for quality in range(86, 96, 2):
            data = jpeg_bytes(image, quality)
            if len(data) <= 40000:
                best = (data, quality)
    return best


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        sys.exit(f"Input not found: {args.input}")
    ensure_model(args.model)

    rgb = np.asarray(Image.open(args.input).convert("RGB"))
    h, w = rgb.shape[:2]
    alpha = segment(rgb, args.model)

    face = detect_face(rgb)
    fx, fy, fw, fh = face
    face_center = fx + fw / 2
    face_width = fw * 0.9
    eye_y = detect_eye_line(rgb, face)
    rows = np.where((alpha > 0.5).any(axis=1))[0]
    if len(rows) == 0:
        sys.exit("Segmentation failed.")
    head_top = float(rows.min())

    scale = composition_scale(head_top, eye_y, face_width, args.face_width)
    s2 = scale * 2.0
    nw, nh = round(w * s2), round(h * s2)
    person = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
    mask = Image.fromarray((alpha * 255).astype(np.uint8)).resize(
        (nw, nh), Image.LANCZOS
    )

    ox = round(480 - face_center * s2)
    oy = round(140 - head_top * s2)
    # If required, nudge the subject so the eyes stay inside 200-300 px.
    eye_master = eye_y * s2 + oy
    if eye_master < 420:
        oy += round(420 - eye_master)
    elif eye_master > 580:
        oy -= round(eye_master - 580)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    for bg_name in args.bg:
        canvas = Image.new("RGB", (960, 1280), BG_COLORS[bg_name])
        canvas.paste(person, (ox, oy), mask)
        final = canvas.resize((480, 640), Image.LANCZOS)
        data, quality = encode_40kb(final)
        out = args.out_dir / f"{stem}_{bg_name}_480x640.jpg"
        out.write_bytes(data)
        print(f"{out}  ({len(data) / 1024:.1f} KB, quality {quality})")


if __name__ == "__main__":
    main()
