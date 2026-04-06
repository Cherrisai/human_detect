"""
motion.py - Motion Validation and Moving Object Detection
"""

import cv2
import numpy as np


class MotionAnalyzer:
    def __init__(self, min_motion_ratio=0.03, min_object_area=3000, sustain_frames=4):
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=60, detectShadows=True)
        self.min_motion_ratio = min_motion_ratio
        self.min_object_area = min_object_area
        self.sustain_frames = sustain_frames
        self.ks = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.mask = None
        self.warmup = 0
        self.tracked = []

    def update(self, frame):
        self.warmup += 1
        raw = self.bg.apply(frame, learningRate=0.003)
        _, m = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.ks, iterations=2)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.kb, iterations=2)
        m = cv2.dilate(m, self.ks, iterations=1)
        self.mask = m

    def is_ready(self):
        return self.warmup > 40

    def validate(self, boxes, cats, confs):
        """
        Filter detections by motion to remove photos/posters.
        High confidence detections (>0.40) always pass through
        since YOLO is confident it is a real person/animal.
        Motion check only rejects low confidence detections
        with zero motion (likely a photo or poster).
        """
        if self.mask is None or not self.is_ready() or len(boxes) == 0:
            return boxes, cats, confs
        h, w = self.mask.shape[:2]
        kb, kc, kf = [], [], []
        for i, box in enumerate(boxes):
            x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
            x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            roi = self.mask[y1:y2, x1:x2]
            area = roi.shape[0] * roi.shape[1]
            if area == 0:
                continue
            ratio = cv2.countNonZero(roi) / area

            # Always keep if: good motion OR confident detection
            if ratio >= self.min_motion_ratio:
                kb.append(box); kc.append(cats[i]); kf.append(confs[i])
            elif confs[i] >= 0.40:
                # High confidence from YOLO = real person/animal
                # even if standing perfectly still
                kb.append(box); kc.append(cats[i]); kf.append(confs[i])
            elif confs[i] >= 0.30 and ratio >= 0.001:
                # Medium confidence with any tiny motion
                kb.append(box); kc.append(cats[i]); kf.append(confs[i])
        if kb:
            return np.array(kb, dtype=np.float32), kc, np.array(kf, dtype=np.float32)
        return np.empty((0, 4), dtype=np.float32), [], np.empty(0, dtype=np.float32)

    def detect_moving(self, known_boxes):
        if self.mask is None or not self.is_ready():
            return []
        h, w = self.mask.shape[:2]
        clean = self.mask.copy()
        for box in known_boxes:
            p = 20
            x1, y1 = max(0, int(box[0]) - p), max(0, int(box[1]) - p)
            x2, y2 = min(w, int(box[2]) + p), min(h, int(box[3]) + p)
            clean[y1:y2, x1:x2] = 0
        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands = []
        for cnt in contours:
            if cv2.contourArea(cnt) < self.min_object_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            a = bw / bh if bh > 0 else 0
            if 0.1 < a < 10:
                cands.append([x, y, x + bw, y + bh])

        new_t = []
        used = set()
        for t in self.tracked:
            bi, bx = 0, -1
            for ci, cb in enumerate(cands):
                if ci in used:
                    continue
                v = self._iou(t["box"], cb)
                if v > bi:
                    bi, bx = v, ci
            if bi > 0.2 and bx >= 0:
                used.add(bx)
                new_t.append({"box": cands[bx], "hits": t["hits"] + 1, "age": 0})
            else:
                t["age"] += 1
                if t["age"] <= 3:
                    new_t.append(t)
        for ci, cb in enumerate(cands):
            if ci not in used:
                new_t.append({"box": cb, "hits": 1, "age": 0})
        self.tracked = new_t
        return [t["box"] for t in self.tracked if t["hits"] >= self.sustain_frames and t["age"] == 0]

    @staticmethod
    def _iou(a, b):
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / u if u > 0 else 0
