"""
utils.py - Clean Box Drawing and Counting
==========================================
Detection boxes show only colored corner brackets.
No text labels on boxes. Counts displayed separately in UI.
"""

import csv
import time
import numpy as np
import cv2

C_HUMAN = (0, 230, 130)
C_MOTION = (255, 160, 40)
C_ANIMAL = {
    "Bird": (180, 200, 0), "Cat": (0, 200, 255), "Dog": (0, 165, 255),
    "Horse": (80, 130, 255), "Sheep": (170, 210, 170), "Cow": (130, 170, 200),
    "Elephant": (190, 155, 120), "Bear": (90, 115, 200), "Zebra": (210, 210, 210),
    "Giraffe": (40, 200, 230),
}


class FPSCounter:
    def __init__(self):
        self.fps = 0.0
        self.prev = time.time()

    def tick(self):
        now = time.time()
        dt = now - self.prev
        self.prev = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 / dt
        return self.fps


def color_for(cat):
    if cat == "Human":
        return C_HUMAN
    return C_ANIMAL.get(cat, (200, 200, 200))


def count_visible(categories, motion_count=0):
    humans = sum(1 for c in categories if c == "Human")
    ad = {}
    for c in categories:
        if c != "Human":
            ad[c] = ad.get(c, 0) + 1
    return {
        "humans": humans,
        "animals": sum(ad.values()),
        "animal_details": ad,
        "moving": motion_count,
        "total": humans + sum(ad.values()) + motion_count,
    }


def draw(frame, boxes, categories, confs, motion_boxes):
    """
    Draw clean corner brackets only. No text on boxes.
    Green = human, amber = animal, blue = moving.
    """
    out = frame.copy()

    for i, (box, cat) in enumerate(zip(boxes, categories)):
        x1, y1, x2, y2 = map(int, box)
        col = color_for(cat)
        bw, bh = x2 - x1, y2 - y1

        # Subtle full rectangle
        ov = out.copy()
        cv2.rectangle(ov, (x1, y1), (x2, y2), col, 1)
        cv2.addWeighted(ov, 0.35, out, 0.65, 0, out)

        # Bold corner brackets
        cl = max(5, min(26, bw // 4, bh // 4))
        th = 3
        cv2.line(out, (x1, y1), (x1 + cl, y1), col, th)
        cv2.line(out, (x1, y1), (x1, y1 + cl), col, th)
        cv2.line(out, (x2, y1), (x2 - cl, y1), col, th)
        cv2.line(out, (x2, y1), (x2, y1 + cl), col, th)
        cv2.line(out, (x1, y2), (x1 + cl, y2), col, th)
        cv2.line(out, (x1, y2), (x1, y2 - cl), col, th)
        cv2.line(out, (x2, y2), (x2 - cl, y2), col, th)
        cv2.line(out, (x2, y2), (x2, y2 - cl), col, th)

        # Tiny center-top dot for category
        cx = (x1 + x2) // 2
        cv2.circle(out, (cx, max(3, y1 - 4)), 3, col, -1)

    for mb in motion_boxes:
        x1, y1, x2, y2 = map(int, mb)
        bw, bh = x2 - x1, y2 - y1
        ov = out.copy()
        cv2.rectangle(ov, (x1, y1), (x2, y2), C_MOTION, 1)
        cv2.addWeighted(ov, 0.25, out, 0.75, 0, out)
        cl = max(5, min(20, bw // 4, bh // 4))
        for cx, cy, dx, dy in [
            (x1, y1, 1, 1), (x2, y1, -1, 1),
            (x1, y2, 1, -1), (x2, y2, -1, -1),
        ]:
            cv2.line(out, (cx, cy), (cx + cl * dx, cy), C_MOTION, 2)
            cv2.line(out, (cx, cy), (cx, cy + cl * dy), C_MOTION, 2)

    return out


def resize(frame, max_w=640):
    h, w = frame.shape[:2]
    if w > max_w:
        s = max_w / w
        return cv2.resize(frame, (max_w, int(h * s)), interpolation=cv2.INTER_AREA)
    return frame


def export_csv(entries, path="detection_log.csv"):
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["Frame", "Time", "Humans", "Animals", "Moving",
                      "Total", "Density", "Danger", "Details"])
        for e in entries:
            wr.writerow([e["frame"], e["time"], e["humans"], e["animals"],
                         e["moving"], e["total"], e.get("density", ""),
                         e.get("danger", ""), e.get("details", "")])
    return path
