"""
detector.py - High-Accuracy Human and Animal Detection
=======================================================
Optimized for both webcam and video detection.
Multi-scale sliced inference for dense crowds.
Auto corruption recovery with model fallback.
"""

import numpy as np
from pathlib import Path

PERSON_CLASS = 0
ANIMAL_CLASSES = {
    14: "Bird", 15: "Cat", 16: "Dog", 17: "Horse",
    18: "Sheep", 19: "Cow", 20: "Elephant", 21: "Bear",
    22: "Zebra", 23: "Giraffe",
}
ALL_CLASSES = [PERSON_CLASS] + list(ANIMAL_CLASSES.keys())


class LivingDetector:
    def __init__(self, model_name="yolov8n.pt", confidence=0.25, device="cpu"):
        self.confidence = confidence
        self.device = device
        self.model = self._load_model(model_name)
        self.img_size = 640
        self.active_classes = ALL_CLASSES  # can be overridden

    def set_classes(self, classes):
        """Override which YOLO classes to detect."""
        self.active_classes = classes if classes else ALL_CLASSES

    @staticmethod
    def _load_model(model_name):
        from ultralytics import YOLO
        fallback = ["yolov8s.pt", "yolov8n.pt"]
        to_try = [model_name] + [f for f in fallback if f != model_name]

        for name in to_try:
            for attempt in range(2):
                try:
                    model = YOLO(name)
                    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
                    model.predict(source=dummy, verbose=False, conf=0.9)
                    return model
                except RuntimeError as e:
                    if "zip archive" in str(e) or "corrupted" in str(e):
                        for d in [Path("."), Path.home() / ".cache" / "ultralytics"]:
                            for f in d.glob(f"**/{name}"):
                                try:
                                    f.unlink()
                                except OSError:
                                    pass
                        if attempt == 0:
                            continue
                        break
                    break
                except Exception:
                    break
        return YOLO("yolov8n.pt")

    def detect(self, frame, crowd_mode=False):
        if crowd_mode:
            return self._detect_multiscale(frame)
        return self._run(frame)

    def _run(self, frame, conf_override=None):
        c = conf_override if conf_override else self.confidence
        results = self.model.predict(
            source=frame,
            conf=c,
            classes=self.active_classes,
            device=self.device,
            verbose=False,
            agnostic_nms=True,
            iou=0.5,
            max_det=300,
            imgsz=self.img_size,
        )
        parsed = self._parse(results)
        # Always return numpy arrays
        b = parsed["boxes"]
        c2 = parsed["confidences"]
        return {
            "boxes": np.array(b, dtype=np.float32) if b else np.empty((0, 4), dtype=np.float32),
            "confidences": np.array(c2, dtype=np.float32) if c2 else np.empty(0, dtype=np.float32),
            "categories": parsed["categories"],
        }

    def _detect_multiscale(self, frame):
        h, w = frame.shape[:2]
        all_b, all_c, all_cat = [], [], []

        # Three scales for head/child/body detection
        scales = []
        # Small tiles: catch heads, distant people, children
        s1 = min(256, min(h, w))
        if s1 >= 128:
            scales.append((s1, s1, 0.40))
        # Medium tiles: upper bodies, partial views
        s2h, s2w = max(288, h // 3), max(288, w // 3)
        scales.append((s2h, s2w, 0.35))
        # Large tiles: full bodies
        s3h, s3w = max(416, h // 2), max(416, w // 2)
        scales.append((s3h, s3w, 0.30))

        for th, tw, ov in scales:
            if th > h or tw > w:
                continue
            sh = max(1, int(th * (1 - ov)))
            sw = max(1, int(tw * (1 - ov)))

            ys = sorted(set(list(range(0, max(1, h - th + 1), sh)) + [max(0, h - th)]))
            xs = sorted(set(list(range(0, max(1, w - tw + 1), sw)) + [max(0, w - tw)]))

            for y0 in ys:
                for x0 in xs:
                    tile = frame[y0:y0 + th, x0:x0 + tw]
                    det = self._run(tile)
                    bxs = det["boxes"]
                    if len(bxs) > 0:
                        # Offset back to full frame coords
                        offset = np.array([x0, y0, x0, y0], dtype=np.float32)
                        bxs = bxs + offset
                        for k in range(len(bxs)):
                            all_b.append(bxs[k].tolist())
                            all_c.append(float(det["confidences"][k]))
                            all_cat.append(det["categories"][k])

        # Also full frame pass
        full = self._run(frame)
        if len(full["boxes"]) > 0:
            for k in range(len(full["boxes"])):
                all_b.append(full["boxes"][k].tolist())
                all_c.append(float(full["confidences"][k]))
                all_cat.append(full["categories"][k])

        if not all_b:
            return {"boxes": np.empty((0, 4), dtype=np.float32),
                    "confidences": np.empty(0, dtype=np.float32),
                    "categories": []}

        ba = np.array(all_b, dtype=np.float32)
        ca = np.array(all_c, dtype=np.float32)
        ba[:, 0] = np.clip(ba[:, 0], 0, w)
        ba[:, 1] = np.clip(ba[:, 1], 0, h)
        ba[:, 2] = np.clip(ba[:, 2], 0, w)
        ba[:, 3] = np.clip(ba[:, 3], 0, h)

        keep = self._nms(ba, ca, 0.35)
        return {"boxes": ba[keep], "confidences": ca[keep], "categories": [all_cat[i] for i in keep]}

    def _parse(self, results):
        boxes, confs, cats = [], [], []
        if results and len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                c = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                if cls == PERSON_CLASS:
                    cat = "Human"
                elif cls in ANIMAL_CLASSES:
                    cat = ANIMAL_CLASSES[cls]
                else:
                    continue
                boxes.append(xyxy)
                confs.append(c)
                cats.append(cat)
        return {"boxes": boxes, "confidences": confs, "categories": cats}

    @staticmethod
    def _nms(boxes, scores, iou_thresh=0.40):
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            union = areas[i] + areas[order[1:]] - inter
            iou = inter / np.maximum(union, 1e-6)
            order = order[np.where(iou <= iou_thresh)[0] + 1]
        return keep

    def set_confidence(self, val):
        self.confidence = max(0.05, min(1.0, val))
