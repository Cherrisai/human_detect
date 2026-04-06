"""
history.py - Detection Session History Manager
================================================
Stores session results with timestamps.
Supports view, edit notes, delete entries.
Persists in Streamlit session state.
"""

from datetime import datetime


def init_history(state):
    """Initialize history in session state if not present."""
    if "detection_history" not in state:
        state["detection_history"] = []


def add_entry(state, entry):
    """
    Add a detection session result to history.

    entry dict keys:
        source: str (filename or camera type)
        frames: int
        peak_humans: int
        peak_animals: int
        peak_total: int
        avg_humans: float
        avg_fps: float
        density_level: str
        danger_level: str
        duration_sec: float
        summary: str
        notes: str (user editable)
    """
    entry["id"] = len(state["detection_history"]) + 1
    entry["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    state["detection_history"].append(entry)


def get_history(state):
    """Return all history entries (newest first)."""
    return list(reversed(state.get("detection_history", [])))


def delete_entry(state, entry_id):
    """Delete a history entry by ID."""
    state["detection_history"] = [
        e for e in state.get("detection_history", [])
        if e.get("id") != entry_id
    ]


def edit_notes(state, entry_id, new_notes):
    """Edit the notes field of a history entry."""
    for e in state.get("detection_history", []):
        if e.get("id") == entry_id:
            e["notes"] = new_notes
            break


def clear_history(state):
    """Clear all history."""
    state["detection_history"] = []


def get_dashboard_stats(state):
    """
    Compute dashboard summary across all history entries.

    Returns:
        dict with total_sessions, total_frames, highest_crowd,
        avg_humans, most_common_density, sessions_with_danger
    """
    entries = state.get("detection_history", [])
    if not entries:
        return {
            "total_sessions": 0,
            "total_frames": 0,
            "highest_crowd": 0,
            "avg_humans": 0,
            "most_common_density": "N/A",
            "danger_sessions": 0,
            "summary": "No detection sessions recorded yet.",
        }

    total_frames = sum(e.get("frames", 0) for e in entries)
    peak_humans = max(e.get("peak_humans", 0) for e in entries)
    avg_h = sum(e.get("avg_humans", 0) for e in entries) / len(entries)

    # Most common density
    densities = [e.get("density_level", "LOW") for e in entries]
    density_counts = {}
    for d in densities:
        density_counts[d] = density_counts.get(d, 0) + 1
    common_density = max(density_counts, key=density_counts.get)

    # Danger sessions
    danger_count = sum(
        1 for e in entries
        if e.get("danger_level", "SAFE") in ("DANGER", "WARNING")
    )

    summary_parts = [
        f"{len(entries)} sessions recorded.",
        f"{total_frames} total frames processed.",
        f"Highest crowd: {peak_humans} humans in single frame.",
        f"Average humans per session: {avg_h:.1f}.",
        f"Most common density: {common_density}.",
    ]
    if danger_count > 0:
        summary_parts.append(
            f"{danger_count} session(s) had WARNING or DANGER level crowding."
        )

    return {
        "total_sessions": len(entries),
        "total_frames": total_frames,
        "highest_crowd": peak_humans,
        "avg_humans": round(avg_h, 1),
        "most_common_density": common_density,
        "danger_sessions": danger_count,
        "summary": " ".join(summary_parts),
    }
