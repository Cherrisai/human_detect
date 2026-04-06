"""
density.py - Crowd Density and Safety Analysis
================================================
Uses detected person count and bounding box sizes to estimate
crowd density realistically.

Key insight: capacity is based on the SMALLEST detected person
(most distant/packed) not the average. A single person close to
camera should not trigger DANGER.

Density levels based on person count relative to estimated
capacity of the visible area.
"""

import numpy as np

DENSITY_COLORS = {
    "LOW": "#00d4aa",
    "MODERATE": "#a8d400",
    "HIGH": "#f0c030",
    "VERY HIGH": "#f07030",
    "CRITICAL": "#ff2525",
}


class CrowdAnalyzer:
    def __init__(self):
        self.count_history = []
        self.max_history = 30
        self.min_person_area_history = []

    def analyze(self, human_count, human_boxes, frame_shape):
        fh, fw = frame_shape[:2]
        frame_area = fh * fw

        # Smooth count over recent frames
        self.count_history.append(human_count)
        if len(self.count_history) > self.max_history:
            self.count_history.pop(0)
        avg_count = sum(self.count_history) / len(self.count_history)

        # Find the smallest detected person (represents packed/distant people)
        # Use this as the unit for capacity estimation
        min_person_area = 0
        avg_person_area = 0
        if len(human_boxes) > 0:
            areas = []
            for box in human_boxes:
                w = float(box[2] - box[0])
                h = float(box[3] - box[1])
                a = w * h
                if a > 100:  # ignore tiny noise boxes
                    areas.append(a)
            if areas:
                min_person_area = min(areas)
                avg_person_area = np.mean(areas)
                # Track smallest person seen over time for stability
                self.min_person_area_history.append(min_person_area)
                if len(self.min_person_area_history) > 60:
                    self.min_person_area_history.pop(0)

        # Estimate capacity using smallest person as unit size
        # In a packed crowd, people are roughly the size of the smallest detection
        # Each person needs about 1.5x their box area for personal space
        if self.min_person_area_history:
            # Use median of recent smallest detections (stable estimate)
            unit_area = float(np.median(self.min_person_area_history))
            space_per_person = unit_area * 1.5
        elif avg_person_area > 0:
            # Fallback: use average with more spacing
            space_per_person = avg_person_area * 2.0
        else:
            # No detections: estimate from frame size
            # Assume a person is roughly 10% of frame height, 4% of frame width
            est_h = fh * 0.10
            est_w = fw * 0.04
            space_per_person = est_h * est_w * 2.0

        if space_per_person > 0:
            max_standing = max(2, int(frame_area / space_per_person))
        else:
            max_standing = 50

        max_sitting = max(1, int(max_standing * 0.55))

        # Occupancy as percentage of standing capacity
        if max_standing > 0:
            occupancy = min(100.0, (human_count / max_standing) * 100)
        else:
            occupancy = 0.0

        # Density level based on occupancy
        if occupancy < 15:
            level = "LOW"
            desc = "Normal spacing, safe conditions"
        elif occupancy < 35:
            level = "MODERATE"
            desc = "Getting crowded, manageable density"
        elif occupancy < 55:
            level = "HIGH"
            desc = "Dense crowd, limited movement space"
        elif occupancy < 80:
            level = "VERY HIGH"
            desc = "Very dense, potential safety concern"
        else:
            level = "CRITICAL"
            desc = "Dangerous overcrowding, crush risk"

        # Danger assessment
        if occupancy >= 80:
            danger = "DANGER"
            danger_msg = "Overcrowding detected -- reduce density immediately"
        elif occupancy >= 55:
            danger = "WARNING"
            danger_msg = "Approaching capacity -- monitor closely"
        elif occupancy >= 35:
            danger = "CAUTION"
            danger_msg = "Dense crowd -- keep exits clear"
        else:
            danger = "SAFE"
            danger_msg = "Normal conditions -- adequate space"

        # Persons per square meter approximation
        # Assuming camera covers roughly 20-50 sq meters (varies hugely)
        # This is a rough visual density indicator
        density_per_10k = round((human_count / frame_area) * 10000, 2) if frame_area > 0 else 0

        summary = self._summary(
            human_count, avg_count, level, desc,
            max_standing, max_sitting, occupancy, danger, danger_msg,
        )

        return {
            "density_value": density_per_10k,
            "density_level": level,
            "density_desc": desc,
            "density_color": DENSITY_COLORS.get(level, "#ffffff"),
            "max_capacity_standing": max_standing,
            "max_capacity_sitting": max_sitting,
            "current_count": human_count,
            "avg_count": round(avg_count, 1),
            "occupancy_pct": round(occupancy, 1),
            "danger_level": danger,
            "danger_msg": danger_msg,
            "avg_person_area": round(avg_person_area, 0),
            "summary": summary,
        }

    def _summary(self, count, avg, level, desc, stand, sit, occ, danger, dmsg):
        parts = [
            f"{count} humans visible (avg {avg:.0f} recent).",
            f"Density: {level} -- {desc}.",
            f"Estimated capacity: ~{stand} standing / ~{sit} sitting.",
            f"Occupancy: {occ:.0f}%.",
            f"Status: {danger} -- {dmsg}.",
        ]
        return " ".join(parts)

    def reset(self):
        self.count_history.clear()
        self.min_person_area_history.clear()
