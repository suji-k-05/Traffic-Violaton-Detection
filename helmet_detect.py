import os
import uuid
from pathlib import Path
import cv2
import numpy as np
import torch
from pushbullet_alert import send_alert            # Your alert function
from yolov5.plate_detect import save_plate_screenshots  # Your plate detection

# ---------------- Config ----------------
YOLO_MODEL_PATH = Path("yolov5/runs/train/exp2/weights/best.pt")  # Helmet YOLO model
CONF_HELMET = 0.3
MIN_AREA = 200
HEAD_IOU_THR = 0.05
TRACK_IOU_THR = 0.4
SAVE_DIR = "static/results/hybrid"

_seen_riders = []
_seen_plates = set()

# ---------------- Load Models ----------------
# YOLOv5 for helmet detection
helmet_model = torch.hub.load('ultralytics/yolov5', 'custom', path=str(YOLO_MODEL_PATH))
helmet_model.conf = CONF_HELMET

# Detectron2 for person detection
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo

cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
person_model = DefaultPredictor(cfg)

# ---------------- Helper Functions ----------------
def _head_region(box):
    x1, y1, x2, y2 = box
    h = y2 - y1
    return [x1, y1, x2, int(y1 + 0.45*h)]

def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1,bx1), max(ay1,by1), min(ax2,bx2), min(ay2,by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    if inter <= 0:
        return 0.0
    return inter / (max(0, ax2-ax1)*max(0, ay2-ay1) + max(0, bx2-bx1)*max(0, by2-by1) - inter)

# ---------------- Main Detection ----------------
def detect_helmet(video_path: str, save_dir=SAVE_DIR):
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ----- Detect persons using Detectron2 -----
        outputs = person_model(frame)
        instances = outputs["instances"]
        boxes = instances.pred_boxes.tensor.cpu().numpy()
        scores = instances.scores.cpu().numpy()
        persons = [box.astype(int).tolist() for box, score in zip(boxes, scores) if score > 0.3]

        if not persons:
            continue

        # ----- Detect helmets using YOLOv5 -----
        results = helmet_model(frame)
        helmets_df = results.pandas().xyxy[0]  # pandas dataframe
        helmets_df["name"] = helmets_df["name"].str.lower()
        no_helmets = helmets_df[helmets_df["name"] == "without_helmet"]

        # ----- Check each person -----
        for px1, py1, px2, py2 in persons:
            if (px2 - px1)*(py2 - py1) < MIN_AREA:
                continue
            head = _head_region([px1, py1, px2, py2])

            already_seen = any(_iou([px1, py1, px2, py2], old_box) > TRACK_IOU_THR for old_box in _seen_riders)
            if already_seen:
                continue

            # Find overlapping no-helmet boxes
            nh = no_helmets[
                no_helmets.apply(lambda row: _iou([int(row.xmin), int(row.ymin), int(row.xmax), int(row.ymax)], head) >= HEAD_IOU_THR, axis=1)
            ]
            if nh.empty:
                continue

            nrow = nh.iloc[0]
            conf = nrow["confidence"]

            # ----- Save license plate if detected -----
            plates = save_plate_screenshots(frame)
            plate_rel = os.path.relpath(plates[0], "static").replace("\\", "/") if plates else None

            # ----- Crop person and stitch with plate -----
            person_crop = frame[py1:py2, px1:px2]
            stitched = person_crop

            if plates and plate_rel:
                plate_img = cv2.imread(plates[0])
                if plate_img is not None:
                    rh, rw = stitched.shape[:2]
                    ph, pw = plate_img.shape[:2]
                    scale = rh / ph * 0.4
                    plate_resized = cv2.resize(plate_img, (int(pw*scale), int(ph*scale)))
                    ph, pw = plate_resized.shape[:2]
                    if ph < rh:
                        plate_resized = cv2.copyMakeBorder(plate_resized, 0, rh-ph, 0, 0, cv2.BORDER_CONSTANT, (255,255,255))
                    stitched = np.hstack((stitched, plate_resized))

            # ----- Save final image -----
            fname = f"{uuid.uuid4().hex}.jpg"
            out_path = os.path.join(save_dir, fname)
            cv2.imwrite(out_path, stitched)
            rel_path = os.path.relpath(out_path, "static").replace("\\", "/")

            _seen_riders.append([px1, py1, px2, py2])
            if plate_rel:
                _seen_plates.add(plate_rel)

            # ----- Send alert -----
            send_alert()

            result = {
                "screenshot": rel_path,
                "violation_type": "Without Helmet",
                "confidence": round(conf*100,2),
                "plates": [plate_rel] if plate_rel else ["Plate Not Detected"]
            }

            print("🚨 DEBUG detect_helmet result:", result)

            cap.release()
            return [result]

    cap.release()
    print("DEBUG detect_helmet returned empty list")
    return []
