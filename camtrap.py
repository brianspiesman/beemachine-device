#!/usr/bin/env python3
# camtrap_hq_square5.py — Triggered capture of five 3040x3040 HQ stills, with your RGB/BGR handling preserved.

import os, sys, time, json, signal
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from picamera2 import Picamera2
from ultralytics import YOLO
import torch

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tensorflow as tf  # noqa: E402


class CFG:
    # Models
    YOLO_WEIGHTS = "yolov11n.pt"
    CLASSIFIER_WEIGHTS = "EfficientNetV2S_300_fp32_2_8_2024.h5"
    CATEGORIES_TXT = "categories.txt"

    # Preview & capture
    PREVIEW_SIZE = (640, 640)           # square preview for detection
    SCAN_INTERVAL_S = 1.0
    FULLRES_STILLS = 5                  # << capture five images on trigger
    STILL_JPEG_QUALITY = 95

    # Force HQ camera square still size
    HQ_SQUARE_SIZE = (4056, 3040)       # IMX477 max square

    # YOLO
    YOLO_IMGSZ = 640
    YOLO_CONF = 0.25
    YOLO_IOU  = 0.50
    TARGET_CLASS_IDS = None
    MAX_BOXES = 1

    # Cropping around detections
    CROP_MARGIN   = 0.10
    MIN_CROP_SIDE = 64

    # Classifier
    CLF_IMG_SIZE = 300
    CLF_BATCH    = 8
    CLF_SCALE    = 1.0 / 255.0

    # Output
    OUT_DIR = Path("bee_trap_output")
    SAVE_DEBUG_PREVIEW = False
    SAVE_DRAWN_STILLS  = True
    LOG_PROBS_JSON     = True
    SESSION_TAG = datetime.now().strftime("%Y%m%d_%H%M%S")

# --- keep your original color handling: treat incoming arrays as BGR and convert only for model use
ASSUME_INPUT_IS_BGR = True

def safe_mkdir(p: Path): p.mkdir(parents=True, exist_ok=True)

def read_categories(path: str | Path):
    if not Path(path).exists(): return None
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]

def clamp(v, lo, hi): return max(lo, min(hi, v))

def expand_box(xyxy, margin, W, H):
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    cx, cy = x1 + w/2, y1 + h/2
    w2, h2 = w * (1 + 2*margin), h * (1 + 2*margin)
    x1n = clamp(int(round(cx - w2/2)), 0, W-1)
    y1n = clamp(int(round(cy - h2/2)), 0, H-1)
    x2n = clamp(int(round(cx + w2/2)), 0, W-1)
    y2n = clamp(int(round(cy + h2/2)), 0, H-1)
    return [x1n, y1n, x2n, y2n]

def resize_for_classifier(img_rgb, out_size):
    return cv2.resize(img_rgb, (out_size, out_size), interpolation=cv2.INTER_AREA).astype(np.float32)

def arr_to_rgb(arr):
    # Force-correct: your arrays behave like BGR; convert to true RGB for models
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if ASSUME_INPUT_IS_BGR else arr

def rgb_to_bgr(rgb):
    # Convert back for OpenCV saving/drawing
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class Detector:
    def __init__(self, weights: str):
        self.model = YOLO(weights)
        self.device = "cpu" if not torch.cuda.is_available() else 0
        _ = self.model.predict(np.zeros((480, 640, 3), np.uint8),
                               imgsz=CFG.YOLO_IMGSZ, conf=CFG.YOLO_CONF, iou=CFG.YOLO_IOU,
                               device=self.device, verbose=False)

    def detect(self, frame_rgb):
        results = self.model.predict(frame_rgb, imgsz=CFG.YOLO_IMGSZ,
                                     conf=CFG.YOLO_CONF, iou=CFG.YOLO_IOU,
                                     device=self.device, verbose=False)
        out = []
        if not results: return out
        r = results[0]
        if r.boxes is None or r.boxes.xyxy is None or len(r.boxes) == 0: return out
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls  = r.boxes.cls.cpu().numpy().astype(int)
        for i in range(xyxy.shape[0]):
            if CFG.TARGET_CLASS_IDS is not None and cls[i] not in CFG.TARGET_CLASS_IDS: continue
            out.append({"xyxy": xyxy[i].tolist(), "conf": float(conf[i]), "cls": int(cls[i])})
        out.sort(key=lambda d: d["conf"], reverse=True)
        return out[:CFG.MAX_BOXES]


class Classifier:
    def __init__(self, weights: str, categories_path: str | Path):
        self.model = tf.keras.models.load_model(weights, compile=False)
        self.categories = read_categories(categories_path)
        dummy = np.zeros((1, CFG.CLF_IMG_SIZE, CFG.CLF_IMG_SIZE, 3), np.float32)
        _ = self.model.predict(dummy, verbose=0)

    def predict_probs(self, batch_rgb):
        batch = (batch_rgb * CFG.CLF_SCALE).astype(np.float32)
        probs = self.model.predict(batch, batch_size=CFG.CLF_BATCH, verbose=0)
        if probs.ndim == 2 and (probs.min() < 0 or probs.max() > 1.0):
            exp = np.exp(probs - np.max(probs, axis=1, keepdims=True))
            probs = exp / np.sum(probs, axis=1, keepdims=True)
        return probs

    def decode(self, probs):
        idx = int(np.argmax(probs))
        label = self.categories[idx] if self.categories and idx < len(self.categories) else f"class_{idx}"
        return label, float(probs[idx])


class BeeCamera:
    def __init__(self):
        self.picam2 = Picamera2()

        # Square preview
        self.preview_cfg = self.picam2.create_preview_configuration(
            main={"size": CFG.PREVIEW_SIZE, "format": "RGB888"}
        )

        # Force square full-res for HQ camera (3040x3040)
        self.still_cfg = self.picam2.create_still_configuration(
            main={"size": CFG.HQ_SQUARE_SIZE, "format": "RGB888"}
        )

        try:
            from picamera2 import ColourSpace
            self.preview_cfg["colour_space"] = ColourSpace.Srgb
            self.still_cfg["colour_space"]  = ColourSpace.Srgb
        except Exception:
            pass

        self.picam2.configure(self.preview_cfg)
        self.picam2.options["quality"] = CFG.STILL_JPEG_QUALITY
        self.picam2.start()
        time.sleep(0.8)  # AE/AWB settle

        # Lock AE/AWB (match your original)
        meta = self.picam2.capture_metadata()
        controls = {}
        if meta.get("ExposureTime") and meta.get("AnalogueGain"):
            controls.update({"AeEnable": False, "ExposureTime": int(meta["ExposureTime"]),
                             "AnalogueGain": float(meta["AnalogueGain"])})
        if meta.get("ColourGains"):
            controls.update({"AwbEnable": False, "ColourGains": meta["ColourGains"]})
        if controls:
            self.picam2.set_controls(controls)

        print("Preview stream info:", self.picam2.stream_configuration("main"))

    def get_preview_rgb(self):
        arr = self.picam2.capture_array("main")
        return arr_to_rgb(arr)

    def capture_fullres_rgb(self):
        # Switch to 3040x3040, keep locks, capture, and switch back
        self.picam2.switch_mode(self.still_cfg)
        meta = self.picam2.capture_metadata()
        controls = {"AeEnable": False, "AwbEnable": False}
        if meta.get("ExposureTime") and meta.get("AnalogueGain"):
            controls.update({"ExposureTime": int(meta["ExposureTime"]),
                             "AnalogueGain": float(meta["AnalogueGain"])})
        if meta.get("ColourGains"):
            controls["ColourGains"] = meta["ColourGains"]
        self.picam2.set_controls(controls)
        time.sleep(0.15)
        arr = self.picam2.capture_array("main")
        self.picam2.switch_mode(self.preview_cfg)
        self.picam2.set_controls(controls)
        return arr_to_rgb(arr)

    def close(self):
        try: self.picam2.stop()
        except Exception: pass


def main():
        CFG.OUT_DIR.mkdir(parents=True, exist_ok=True)
        session_dir = CFG.OUT_DIR / CFG.SESSION_TAG
        session_dir.mkdir(parents=True, exist_ok=True)

        detector = Detector(CFG.YOLO_WEIGHTS)
        classifier = Classifier(CFG.CLASSIFIER_WEIGHTS, CFG.CATEGORIES_TXT)
        cam = BeeCamera()

        def _cleanup(sig, frame):
            print("\nShutting down...")
            cam.close(); sys.exit(0)
        signal.signal(signal.SIGINT, _cleanup)
        signal.signal(signal.SIGTERM, _cleanup)

        print("Bee camera trap ready. Press Ctrl+C to stop.")
        last_scan = 0.0

        try:
            while True:
                now = time.time()
                if now - last_scan < CFG.SCAN_INTERVAL_S:
                    time.sleep(0.02); continue
                last_scan = now

                # 1) Detect on preview (true RGB to detector)
                preview_rgb = cam.get_preview_rgb()
                dets = detector.detect(preview_rgb)
                if not dets:
                    continue

                if CFG.SAVE_DEBUG_PREVIEW:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    cv2.imwrite(str(session_dir / f"trigger_preview_{ts}.jpg"),
                                rgb_to_bgr(preview_rgb), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

                # 2) Capture five full-res square stills
                stills_rgb = [cam.capture_fullres_rgb() for _ in range(CFG.FULLRES_STILLS)]

                # 3) Detect/crop/classify (unchanged except now H=W=3040)
                trigger_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                trigger_dir = session_dir / f"trigger_{trigger_id}"
                crops_dir, stills_dir = trigger_dir / "crops", trigger_dir / "stills"
                safe_mkdir(crops_dir); safe_mkdir(stills_dir)

                all_crop_imgs, crop_meta = [], []
                for j, rgb in enumerate(stills_rgb):
                    H, W = rgb.shape[:2]
                    res = detector.detect(rgb)
                    draw_bgr = rgb_to_bgr(rgb)  # for saving/drawing
                    drawn = False

                    if res:
                        for k, d in enumerate(res):
                            x1, y1, x2, y2 = expand_box(d["xyxy"], CFG.CROP_MARGIN, W, H)
                            if (x2 - x1) < CFG.MIN_CROP_SIDE or (y2 - y1) < CFG.MIN_CROP_SIDE:
                                continue
                            crop_rgb = rgb[y1:y2, x1:x2].copy()

                            crop_name = f"still{j:02d}_det{k:02d}.jpg"
                            cv2.imwrite(str(crops_dir / crop_name),
                                        rgb_to_bgr(crop_rgb), [int(cv2.IMWRITE_JPEG_QUALITY), CFG.STILL_JPEG_QUALITY])

                            all_crop_imgs.append(resize_for_classifier(crop_rgb, CFG.CLF_IMG_SIZE))
                            crop_meta.append({"still_index": j, "det_index": k,
                                              "xyxy": [int(x1), int(y1), int(x2), int(y2)],
                                              "conf": d["conf"], "cls": d["cls"],
                                              "crop_path": str((crops_dir / crop_name).resolve())})

                            cv2.rectangle(draw_bgr, (x1, y1), (x2, y2), (0,255,0), 3)
                            cv2.putText(draw_bgr, f"bee {d['conf']:.2f}",
                                        (x1, max(0, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
                            drawn = True

                    if CFG.SAVE_DRAWN_STILLS:
                        cv2.imwrite(str(stills_dir / f"still{j:02d}.jpg"),
                                    draw_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), CFG.STILL_JPEG_QUALITY])

                if not all_crop_imgs:
                    continue

                # 4) Ensemble classify
                batch = np.stack(all_crop_imgs, axis=0)
                probs = classifier.predict_probs(batch)
                mean_probs = probs.mean(axis=0)
                top_label, top_conf = classifier.decode(mean_probs)

                top3_idx = np.argsort(-mean_probs)[:3].tolist()
                top3 = []
                cats = classifier.categories or []
                for idx in top3_idx:
                    name = cats[idx] if idx < len(cats) else f"class_{idx}"
                    top3.append({"class": name, "prob": float(mean_probs[idx])})

                if CFG.LOG_PROBS_JSON:
                    out = {"trigger_id": trigger_id, "timestamp": datetime.now().isoformat(),
                           "n_stills": len(stills_rgb), "n_crops": int(batch.shape[0]),
                           "ensemble_top1": {"class": top_label, "prob": float(top_conf)},
                           "ensemble_top3": top3, "crop_meta": crop_meta}
                    (session_dir / f"trigger_{trigger_id}").mkdir(exist_ok=True)
                    with open(session_dir / f"trigger_{trigger_id}" / "result.json", "w", encoding="utf-8") as f:
                        json.dump(out, f, indent=2)

                print(f"[{trigger_id}] Ensemble top-1: {top_label} ({top_conf:.3f}) | crops={len(all_crop_imgs)}")

        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            cam.close()

if __name__ == "__main__":
    main()
