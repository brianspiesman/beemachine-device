#!/usr/bin/env python3
"""Bee Camera Trap — Science Fair Demo Server

Runs on Raspberry Pi 5 with Camera Module 3.
Streams live YOLO-annotated video over WebSocket and handles
spacebar-triggered full-resolution classification.

Usage:
    uvicorn server:app --host 0.0.0.0 --port 8000
Then open http://<pi-ip>:8000 on the laptop.
"""

import asyncio
import base64
import json
import os
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

from picamera2 import Picamera2
from ultralytics import YOLO
import torch

# TF 2.12 on aarch64 (tensorflow-cpu-aws) may not expose tf.keras directly
try:
    import tensorflow as tf
    _keras = tf.keras
except AttributeError:
    import keras as _keras


# ── Configuration ────────────────────────────────────────────────────────────

class CFG:
    # Models
    YOLO_WEIGHTS = "yolov11n.pt"
    CLASSIFIER_WEIGHTS = "EfficientNetV2S_300_fp32_2_8_2024.h5"
    CATEGORIES_TXT = "categories.txt"

    # Camera Module 3 (IMX708) resolutions
    PREVIEW_SIZE = (1280, 720)   # same 16:9 aspect as full-res
    FULLRES_SIZE = (4608, 2592)

    # YOLO
    YOLO_IMGSZ = 640
    YOLO_CONF = 0.25
    YOLO_IOU = 0.50
    MAX_PREVIEW_BOXES = 10
    MAX_TRIGGER_BOXES = 1

    # Cropping
    CROP_MARGIN = 0.10
    MIN_CROP_SIDE = 64

    # Classifier
    CLF_IMG_SIZE = 300
    CLF_SCALE = 1.0 / 255.0

    # Streaming
    STREAM_FPS = 10
    STREAM_JPEG_QUALITY = 70
    STILL_JPEG_QUALITY = 95

    # Server
    HOST = "0.0.0.0"
    PORT = 8000


# ── Utilities ────────────────────────────────────────────────────────────────

def read_categories(path):
    p = Path(path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def expand_box(xyxy, margin, W, H):
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    cx, cy = x1 + w / 2, y1 + h / 2
    w2, h2 = w * (1 + 2 * margin), h * (1 + 2 * margin)
    return [
        clamp(int(round(cx - w2 / 2)), 0, W - 1),
        clamp(int(round(cy - h2 / 2)), 0, H - 1),
        clamp(int(round(cx + w2 / 2)), 0, W - 1),
        clamp(int(round(cy + h2 / 2)), 0, H - 1),
    ]


def arr_to_rgb(arr):
    """Picamera2 'RGB888' actually delivers BGR on this hardware."""
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def resize_for_classifier(img_rgb, out_size):
    return cv2.resize(
        img_rgb, (out_size, out_size), interpolation=cv2.INTER_AREA
    ).astype(np.float32)


# ── Detector ─────────────────────────────────────────────────────────────────

class Detector:
    def __init__(self, weights):
        self.model = YOLO(weights)
        self.device = "cpu" if not torch.cuda.is_available() else 0
        # Warm-up
        self.model.predict(
            np.zeros((480, 640, 3), np.uint8),
            imgsz=CFG.YOLO_IMGSZ, conf=CFG.YOLO_CONF, iou=CFG.YOLO_IOU,
            device=self.device, verbose=False,
        )

    def detect(self, frame_rgb, max_boxes=None):
        results = self.model.predict(
            frame_rgb, imgsz=CFG.YOLO_IMGSZ,
            conf=CFG.YOLO_CONF, iou=CFG.YOLO_IOU,
            device=self.device, verbose=False,
        )
        out = []
        if not results:
            return out
        r = results[0]
        if r.boxes is None or r.boxes.xyxy is None or len(r.boxes) == 0:
            return out
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        for i in range(xyxy.shape[0]):
            out.append({
                "xyxy": xyxy[i].tolist(),
                "conf": float(conf[i]),
                "cls": int(cls[i]),
            })
        out.sort(key=lambda d: d["conf"], reverse=True)
        if max_boxes is not None:
            out = out[:max_boxes]
        return out


# ── Classifier ───────────────────────────────────────────────────────────────

class Classifier:
    def __init__(self, weights, categories_path):
        self.model = _keras.models.load_model(weights, compile=False)
        self.categories = read_categories(categories_path)
        # Warm-up
        dummy = np.zeros((1, CFG.CLF_IMG_SIZE, CFG.CLF_IMG_SIZE, 3), np.float32)
        self.model.predict(dummy, verbose=0)

    def predict_top3(self, crop_rgb):
        """Classify a single RGB crop and return top-3 results."""
        img = resize_for_classifier(crop_rgb, CFG.CLF_IMG_SIZE)
        batch = np.expand_dims(img * CFG.CLF_SCALE, axis=0).astype(np.float32)
        probs = self.model.predict(batch, verbose=0)[0]
        # Apply softmax if needed
        if probs.min() < 0 or probs.max() > 1.0:
            exp = np.exp(probs - np.max(probs))
            probs = exp / np.sum(exp)
        top3_idx = np.argsort(-probs)[:3]
        cats = self.categories or []
        return [
            {
                "species": cats[i] if i < len(cats) else f"class_{i}",
                "confidence": float(probs[i]),
            }
            for i in top3_idx
        ]


# ── Camera (Raspberry Pi Camera Module 3 — IMX708) ──────────────────────────

class BeeCamera:
    def __init__(self):
        self.picam2 = Picamera2()

        self.preview_cfg = self.picam2.create_preview_configuration(
            main={"size": CFG.PREVIEW_SIZE, "format": "RGB888"}
        )
        self.still_cfg = self.picam2.create_still_configuration(
            main={"size": CFG.FULLRES_SIZE, "format": "RGB888"}
        )

        self.picam2.configure(self.preview_cfg)
        self.picam2.options["quality"] = CFG.STILL_JPEG_QUALITY
        self.picam2.start()
        time.sleep(1.0)  # Let auto-exposure settle

        print(f"Camera started — preview: {CFG.PREVIEW_SIZE}, "
              f"full-res: {CFG.FULLRES_SIZE}")

    def get_preview_rgb(self):
        arr = self.picam2.capture_array("main")
        return arr_to_rgb(arr)

    def capture_fullres_rgb(self):
        self.picam2.switch_mode(self.still_cfg)
        time.sleep(0.2)
        arr = self.picam2.capture_array("main")
        self.picam2.switch_mode(self.preview_cfg)
        return arr_to_rgb(arr)

    def close(self):
        try:
            self.picam2.stop()
        except Exception:
            pass


# ── Shared state ─────────────────────────────────────────────────────────────

# Latest JPEG frame for streaming (written by preview thread, read by WS)
latest_frame_lock = threading.Lock()
latest_frame_jpeg: bytes | None = None

# Thread-safe trigger queue: main thread puts a request, preview thread picks
# it up, runs capture+classify, and puts the result back.
trigger_request_q: queue.Queue = queue.Queue()
trigger_response_q: queue.Queue = queue.Queue()


# ── Preview thread ───────────────────────────────────────────────────────────

def preview_loop(cam: BeeCamera, detector: Detector, classifier: Classifier):
    """Runs in a background thread: capture → detect → annotate → JPEG encode."""
    global latest_frame_jpeg

    frame_interval = 1.0 / CFG.STREAM_FPS

    while True:
        t0 = time.time()

        # Check for pending trigger (non-blocking)
        try:
            trigger_request_q.get_nowait()
            # Got a trigger request — handle it
            try:
                result = _handle_trigger(cam, detector, classifier)
            except Exception as e:
                print(f"Trigger error: {e}", file=sys.stderr)
                result = {"error": str(e)}
            trigger_response_q.put(result)
            continue
        except queue.Empty:
            pass

        # Normal preview frame
        try:
            frame_rgb = cam.get_preview_rgb()
            dets = detector.detect(frame_rgb, max_boxes=CFG.MAX_PREVIEW_BOXES)

            # Draw bounding boxes (convert back to BGR for OpenCV drawing + JPEG)
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            for d in dets:
                x1, y1, x2, y2 = [int(v) for v in d["xyxy"]]
                conf = d["conf"]
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{conf:.0%}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame_bgr, (x1, y1 - th - 8), (x1 + tw + 4, y1), (0, 255, 0), -1)
                cv2.putText(frame_bgr, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            _, jpeg = cv2.imencode(
                ".jpg", frame_bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), CFG.STREAM_JPEG_QUALITY],
            )
            with latest_frame_lock:
                latest_frame_jpeg = jpeg.tobytes()

        except Exception as e:
            print(f"Preview error: {e}", file=sys.stderr)

        elapsed = time.time() - t0
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)


def _handle_trigger(cam: BeeCamera, detector: Detector, classifier: Classifier):
    """Capture full-res → detect → crop best → classify → return result dict."""
    print("Trigger: capturing full-resolution image...")
    fullres_rgb = cam.capture_fullres_rgb()
    H, W = fullres_rgb.shape[:2]

    dets = detector.detect(fullres_rgb, max_boxes=CFG.MAX_TRIGGER_BOXES)
    if not dets:
        return {"error": "No bee detected in the image. Try again!"}

    best = dets[0]
    x1, y1, x2, y2 = expand_box(best["xyxy"], CFG.CROP_MARGIN, W, H)
    if (x2 - x1) < CFG.MIN_CROP_SIDE or (y2 - y1) < CFG.MIN_CROP_SIDE:
        return {"error": "Detection too small to classify. Try again!"}

    crop_rgb = fullres_rgb[y1:y2, x1:x2].copy()
    top3 = classifier.predict_top3(crop_rgb)

    # Draw bounding box on full image for display
    display_rgb = fullres_rgb.copy()
    ox1, oy1, ox2, oy2 = [int(v) for v in best["xyxy"]]
    cv2.rectangle(display_rgb, (ox1, oy1), (ox2, oy2), (0, 255, 0), 8)

    # Resize full image for transfer (1280 wide, keep aspect ratio)
    disp_h, disp_w = display_rgb.shape[:2]
    scale = 1280.0 / disp_w
    display_small = cv2.resize(display_rgb,
        (1280, int(disp_h * scale)), interpolation=cv2.INTER_AREA)

    # Encode as JPEG → base64 (convert RGB back to BGR for cv2)
    display_bgr = cv2.cvtColor(display_small, cv2.COLOR_RGB2BGR)
    _, display_jpeg = cv2.imencode(
        ".jpg", display_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), CFG.STILL_JPEG_QUALITY],
    )
    crop_b64 = base64.b64encode(display_jpeg.tobytes()).decode("ascii")

    result = {
        "crop_image": crop_b64,
        "detection_confidence": best["conf"],
        "top3": top3,
        "timestamp": datetime.now().isoformat(),
    }

    species = top3[0]["species"]
    conf = top3[0]["confidence"]
    print(f"Classification: {species} ({conf:.1%})")
    return result


# ── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(title="Bee Camera Trap")

static_dir = Path(__file__).parent / "static"
images_dir = Path(__file__).parent / "images"
if static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
if images_dir.is_dir():
    app.mount("/images", StaticFiles(directory=str(images_dir)), name="images")


@app.get("/")
async def index():
    return FileResponse(str(static_dir / "index.html"))


# ── QR Code endpoints ────────────────────────────────────────────────────────

_QR_URLS = {
    "android": "https://play.google.com/store/apps/details?id=ai.beemachine&hl=en_US",
    "apple": "https://apps.apple.com/us/app/beemachine/id1628232687",
}
_qr_cache: dict[str, bytes] = {}


def _generate_qr_png(url: str) -> bytes:
    """Generate a QR code PNG using the qrcode library."""
    import io
    import qrcode
    qr = qrcode.QRCode(version=None, error_correction=qrcode.constants.ERROR_CORRECT_M,
                        box_size=8, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@app.get("/qr/{store}")
async def qr_code(store: str):
    if store not in _QR_URLS:
        return Response(status_code=404)
    if store not in _qr_cache:
        _qr_cache[store] = _generate_qr_png(_QR_URLS[store])
    return Response(content=_qr_cache[store], media_type="image/png")


# Startup: initialize models + camera, start preview thread
@app.on_event("startup")
async def startup():
    global _cam, _detector, _classifier, _preview_thread

    print("Loading YOLO model...")
    _detector = Detector(CFG.YOLO_WEIGHTS)
    print("Loading EfficientNet classifier...")
    _classifier = Classifier(CFG.CLASSIFIER_WEIGHTS, CFG.CATEGORIES_TXT)
    print("Initializing camera...")
    _cam = BeeCamera()

    _preview_thread = threading.Thread(
        target=preview_loop,
        args=(_cam, _detector, _classifier),
        daemon=True,
    )
    _preview_thread.start()
    print(f"Server ready — open http://<this-pi-ip>:{CFG.PORT} on your laptop")


@app.on_event("shutdown")
async def shutdown():
    _cam.close()


# ── WebSocket endpoint ───────────────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print("Client connected")

    async def stream_frames():
        """Push MJPEG frames to the client."""
        interval = 1.0 / CFG.STREAM_FPS
        while True:
            with latest_frame_lock:
                jpeg = latest_frame_jpeg
            if jpeg is not None:
                try:
                    await ws.send_bytes(jpeg)
                except Exception:
                    return
            await asyncio.sleep(interval)

    async def receive_messages():
        """Listen for trigger messages from the client."""
        while True:
            try:
                data = await ws.receive_text()
            except WebSocketDisconnect:
                return

            msg = json.loads(data)
            if msg.get("action") == "trigger":
                result = await run_trigger()
                try:
                    await ws.send_text(json.dumps(result))
                except Exception:
                    return

    async def run_trigger():
        """Request a trigger from the preview thread and wait for the result."""
        loop = asyncio.get_event_loop()

        # Put a request on the queue for the preview thread
        trigger_request_q.put(True)

        # Wait for the response (blocking get, run in executor to avoid blocking event loop)
        result = await loop.run_in_executor(
            None, lambda: trigger_response_q.get(timeout=30)
        )
        return result

    # Run frame streaming and message receiving concurrently
    stream_task = asyncio.create_task(stream_frames())
    receive_task = asyncio.create_task(receive_messages())

    try:
        done, pending = await asyncio.wait(
            [stream_task, receive_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
    except Exception:
        stream_task.cancel()
        receive_task.cancel()

    print("Client disconnected")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host=CFG.HOST, port=CFG.PORT, log_level="info")
