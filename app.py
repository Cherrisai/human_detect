"""
app.py - AI Human and Animal Detection System
===============================================

Run: streamlit run app.py
"""

import os
import cv2
import time
import tempfile
import numpy as np
import streamlit as st
from datetime import datetime

from detector import LivingDetector
from motion import MotionAnalyzer
from density import CrowdAnalyzer
from utils import FPSCounter, count_visible, draw, resize, export_csv
import history as hist

st.set_page_config(
    page_title="AI Human and Animal Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Source+Sans+3:wght@400;600;700&display=swap');
.stApp{font-family:'Source Sans 3',sans-serif}
section[data-testid="stSidebar"]{background:#080c10}

.hdr{font-family:'JetBrains Mono',monospace;font-size:1.25rem;font-weight:700;color:#00d4aa;padding-bottom:0.3rem;border-bottom:2px solid #12201a;margin-bottom:0.15rem}
.sub{font-size:0.7rem;color:#354840;margin-bottom:0.3rem}

.cbar{display:flex;gap:0.4rem;padding:0.4rem 0;flex-wrap:wrap}
.ci{background:#0b1015;border:1px solid #1a2228;border-radius:8px;padding:0.5rem 0.7rem;text-align:center;flex:1;min-width:80px}
.cv{font-family:'JetBrains Mono',monospace;font-size:1.8rem;font-weight:700;line-height:1}
.cl{font-size:0.55rem;color:#354840;text-transform:uppercase;letter-spacing:1.2px;margin-top:0.1rem}
.cd{font-family:'JetBrains Mono',monospace;font-size:0.6rem;color:#4a6050;margin-top:0.05rem}

.cg{color:#00e0b0}.ca{color:#f08838}.cb{color:#58a6ff}.cw{color:#c8d0d8}.cp{color:#7a8880}

.dbar{background:#0b1015;border:1px solid #1a2228;border-radius:8px;padding:0.5rem 0.8rem;margin:0.3rem 0}
.dbar-row{display:flex;align-items:center;gap:0.8rem;flex-wrap:wrap}
.dbar-level{font-family:'JetBrains Mono',monospace;font-size:0.85rem;font-weight:700;padding:0.15rem 0.5rem;border-radius:4px}
.dbar-info{font-size:0.68rem;color:#5a7068}
.dbar-cap{font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:#4a6050}
.dbar-danger{font-family:'JetBrains Mono',monospace;font-size:0.72rem;font-weight:700;padding:0.2rem 0.6rem;border-radius:4px;margin-left:auto}

.danger-SAFE{background:#0a1a14;color:#00d4aa;border:1px solid #00d4aa}
.danger-CAUTION{background:#1a1a0a;color:#e0c030;border:1px solid #e0c030}
.danger-WARNING{background:#1a120a;color:#f07030;border:1px solid #f07030}
.danger-DANGER{background:#1a0a0a;color:#ff2525;border:1px solid #ff2525;animation:pulse 1s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.6}}

.pbar{height:6px;background:#151a20;border-radius:3px;margin:0.2rem 0;overflow:hidden}
.pbar-fill{height:100%;border-radius:3px;transition:width 0.3s}

.legend{display:flex;gap:1rem;padding:0.2rem 0 0.3rem;flex-wrap:wrap}
.li{display:flex;align-items:center;gap:0.25rem;font-size:0.62rem;color:#4a6050;font-family:'JetBrains Mono',monospace}
.ld{width:8px;height:8px;border-radius:2px}

.hist-card{background:#0b1015;border:1px solid #1a2228;border-radius:8px;padding:0.6rem 0.8rem;margin-bottom:0.5rem}
.hist-head{display:flex;justify-content:space-between;align-items:center}
.hist-title{font-family:'JetBrains Mono',monospace;font-size:0.75rem;color:#8a9a90}
.hist-time{font-size:0.6rem;color:#3a4a40}
.hist-stats{font-size:0.65rem;color:#5a7068;margin-top:0.25rem}
.hist-summary{font-size:0.62rem;color:#4a6050;margin-top:0.2rem;font-style:italic}

.dash-card{background:#0b1015;border:1px solid #1a2228;border-radius:10px;padding:0.8rem;text-align:center}
.dash-v{font-family:'JetBrains Mono',monospace;font-size:1.6rem;font-weight:700;color:#00d4aa}
.dash-l{font-size:0.6rem;color:#354840;text-transform:uppercase;letter-spacing:1px;margin-top:0.1rem}

.note{font-size:0.62rem;color:#354840;background:#080c10;border:1px solid #1a2228;border-radius:6px;padding:0.35rem 0.5rem;margin-top:0.2rem;line-height:1.4}
.copy{text-align:center;color:#1a2a22;font-size:0.55rem;padding:0.3rem 0;font-family:'JetBrains Mono',monospace}
</style>
""", unsafe_allow_html=True)

# -- Session State --
defs = {
    "running": False,
    # Live session tracking (saved continuously during processing)
    "live_session": None,
}
for k, v in defs.items():
    if k not in st.session_state:
        st.session_state[k] = v
hist.init_history(st.session_state)

# -- Check for unsaved session from interrupted run --
if st.session_state.get("live_session") is not None:
    session = st.session_state["live_session"]
    if session.get("frames", 0) > 0:
        hist.add_entry(st.session_state, session)
    st.session_state["live_session"] = None


# -- Sidebar --
with st.sidebar:
    st.markdown("### Source")
    mode = st.radio("Mode", ["Upload Video", "Webcam", "IP Camera / Mobile"], index=0)

    cam_url, cam_idx = "", 0
    if mode == "IP Camera / Mobile":
        st.markdown(
            '<div class="note">'
            "<b>Android:</b> IP Webcam > Start server<br>"
            "http://192.168.1.X:8080/video<br>"
            "<b>iOS:</b> Camo / EpocCam<br>"
            "<b>RTSP:</b> rtsp://IP:554/stream<br>"
            "<b>DroidCam:</b> http://IP:4747/video</div>",
            unsafe_allow_html=True)
        cam_url = st.text_input("Stream URL", placeholder="http://192.168.1.x:8080/video")
    elif mode == "Webcam":
        cam_idx = st.number_input("Camera index", 0, 10, 0)

    st.markdown("---")
    st.markdown("### Model")
    mc = st.selectbox("YOLO Model", [
        "yolov8n.pt  |  Nano (fast)",
        "yolov8s.pt  |  Small (balanced)",
        "yolov8m.pt  |  Medium (crowds)",
    ], index=0)
    model_name = mc.split("|")[0].strip()
    conf_thresh = st.slider("Confidence", 0.05, 0.85, 0.20, 0.05)

    st.markdown("### Crowd Mode")
    crowd_mode = st.checkbox("Multi-scale crowd detection", value=True,
        help="Scans at 3 tile sizes for heads, children, partial bodies. Enabled by default for best accuracy.")
    if crowd_mode:
        st.markdown(
            '<div class="note">Use Medium model + confidence 0.15-0.25 '
            '+ width 800+ for best crowd accuracy.</div>',
            unsafe_allow_html=True)

    st.markdown("### What to Detect")
    do_human = st.checkbox("Humans", value=True)
    do_animal = st.checkbox("Animals", value=False)
    do_motion = st.checkbox("Other moving objects", value=False)

    st.markdown("### Motion Filter")
    msens = st.slider("Photo filter", 0.005, 0.10, 0.03, 0.005,
        help="Filters out photos/posters. Lower = less strict.")
    if do_motion:
        sustain = st.slider("Sustain frames", 2, 10, 4)
        marea = st.slider("Min area", 1000, 10000, 3000, 500)
    else:
        sustain, marea = 4, 3000

    st.markdown("### Performance")
    proc_w = st.slider("Processing width", 320, 1920, 640, 64)
    skip_n = st.slider("Process every N frames", 1, 5, 1)
    do_csv = st.checkbox("Export CSV log", value=False)


# -- Tabs --
tab_detect, tab_history, tab_dashboard = st.tabs(["Detection", "History", "Dashboard"])

ACOL = {
    "Bird": "#b4c800", "Cat": "#ffc800", "Dog": "#ffa500",
    "Horse": "#ff7f50", "Sheep": "#aadcaa", "Cow": "#d2b48c",
    "Elephant": "#bea090", "Bear": "#c87864", "Zebra": "#d0d0d0",
    "Giraffe": "#e6c832",
}


# ================================================================
# TAB: DETECTION
# ================================================================
with tab_detect:
    st.markdown('<div class="hdr">AI Human and Animal Detection System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Detects only enabled categories -- real-speed footage -- density analysis</div>', unsafe_allow_html=True)

    # Dynamic legend based on enabled toggles
    legend_items = ""
    if do_human:
        legend_items += '<div class="li"><div class="ld" style="background:#00e0b0"></div>Human</div>'
    if do_animal:
        legend_items += '<div class="li"><div class="ld" style="background:#f08838"></div>Animal</div>'
    if do_motion:
        legend_items += '<div class="li"><div class="ld" style="background:#58a6ff"></div>Moving</div>'
    if legend_items:
        st.markdown(f'<div class="legend">{legend_items}</div>', unsafe_allow_html=True)

    uploaded = None
    if mode == "Upload Video":
        uploaded = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv", "webm"])

    bc1, bc2, bc3 = st.columns([1, 1, 6])
    with bc1:
        go = st.button("Start", type="primary", use_container_width=True)
    with bc2:
        stop = st.button("Stop", use_container_width=True)

    vid_ph = st.empty()
    prog_ph = st.empty()
    count_ph = st.empty()
    density_ph = st.empty()
    csv_ph = st.empty()
    done_ph = st.empty()


def render_counts(counts, fv):
    hc, ac, mc, tc = counts["humans"], counts["animals"], counts["moving"], counts["total"]
    ad = counts["animal_details"]
    ad_html = ""
    if ad:
        parts = [f'<span style="color:{ACOL.get(n,"#f08838")}">{n}:{c}</span>' for n, c in sorted(ad.items())]
        ad_html = f'<div class="cd">{" ".join(parts)}</div>'

    items = ""
    if do_human:
        items += f'<div class="ci"><div class="cv cg">{hc}</div><div class="cl">Humans</div></div>'
    if do_animal:
        items += f'<div class="ci"><div class="cv ca">{ac}</div><div class="cl">Animals</div>{ad_html}</div>'
    if do_motion:
        items += f'<div class="ci"><div class="cv cb">{mc}</div><div class="cl">Moving</div></div>'
    items += f'<div class="ci"><div class="cv cw">{tc}</div><div class="cl">Total</div></div>'
    items += f'<div class="ci"><div class="cv cp">{fv:.0f}</div><div class="cl">FPS</div></div>'
    return f'<div class="cbar">{items}</div>'


def render_density(d):
    if not d:
        return ""
    lvl = d["density_level"]
    col = d["density_color"]
    occ = d["occupancy_pct"]
    dng = d["danger_level"]
    cap_s = d["max_capacity_standing"]
    cap_sit = d["max_capacity_sitting"]
    cnt = d["current_count"]
    avg = d["avg_count"]
    msg = d["danger_msg"]

    if occ >= 80:
        bcol = "#ff2525"
        glow = "0 0 12px #ff252540"
    elif occ >= 55:
        bcol = "#f07030"
        glow = "0 0 8px #f0703030"
    elif occ >= 35:
        bcol = "#e0c030"
        glow = "none"
    else:
        bcol = "#00d4aa"
        glow = "none"

    return f"""<div style="display:flex;gap:0.4rem;margin:0.3rem 0;flex-wrap:wrap">
        <div style="flex:1;min-width:100px;background:#0b1015;border:1px solid {col}40;border-radius:8px;padding:0.5rem 0.7rem;text-align:center">
            <div style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;font-weight:700;color:{col}">{lvl}</div>
            <div style="font-size:0.5rem;color:#354840;text-transform:uppercase;letter-spacing:1px">Density</div>
        </div>
        <div style="flex:1;min-width:100px;background:#0b1015;border:1px solid #1a2228;border-radius:8px;padding:0.5rem 0.7rem;text-align:center">
            <div style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;font-weight:700;color:#c8d0d8">{cap_s}</div>
            <div style="font-size:0.5rem;color:#354840;text-transform:uppercase;letter-spacing:1px">Max Standing</div>
        </div>
        <div style="flex:1;min-width:100px;background:#0b1015;border:1px solid #1a2228;border-radius:8px;padding:0.5rem 0.7rem;text-align:center">
            <div style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;font-weight:700;color:#c8d0d8">{cap_sit}</div>
            <div style="font-size:0.5rem;color:#354840;text-transform:uppercase;letter-spacing:1px">Max Sitting</div>
        </div>
        <div style="flex:1;min-width:100px;background:#0b1015;border:1px solid {bcol}40;border-radius:8px;padding:0.5rem 0.7rem;text-align:center;box-shadow:{glow}">
            <div style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;font-weight:700;color:{bcol}">{occ:.0f}%</div>
            <div style="font-size:0.5rem;color:#354840;text-transform:uppercase;letter-spacing:1px">Occupancy</div>
        </div>
        <div class="danger-{dng}" style="flex:1;min-width:100px;border-radius:8px;padding:0.5rem 0.7rem;text-align:center">
            <div style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;font-weight:700">{dng}</div>
            <div style="font-size:0.5rem;text-transform:uppercase;letter-spacing:1px">Status</div>
        </div>
    </div>
    <div style="background:#0b1015;border:1px solid #1a2228;border-radius:6px;padding:0.3rem 0.6rem;margin-top:0.2rem">
        <div style="height:5px;background:#151a20;border-radius:3px;overflow:hidden">
            <div style="height:100%;width:{min(occ,100):.0f}%;background:{bcol};border-radius:3px;transition:width 0.3s"></div>
        </div>
        <div style="font-size:0.6rem;color:#4a6050;margin-top:0.2rem">{msg} | Avg: {avg:.0f} humans</div>
    </div>"""


def build_yolo_classes():
    """Build the YOLO class filter based on user toggles.
    Only detect what is enabled -- nothing else."""
    from detector import PERSON_CLASS, ANIMAL_CLASSES
    classes = []
    if do_human:
        classes.append(PERSON_CLASS)
    if do_animal:
        classes.extend(ANIMAL_CLASSES.keys())
    return classes if classes else [PERSON_CLASS]  # fallback to person


def process(source, is_live=False, source_name=""):
    with st.spinner(f"Loading {model_name} ..."):
        try:
            detector = LivingDetector(model_name=model_name, confidence=conf_thresh, device="cpu")
        except Exception as e:
            st.error(f"Model load failed: {e}\n\nRun: rm -f yolov8*.pt && rm -rf ~/.cache/ultralytics/")
            return

    # Set YOLO to ONLY detect enabled categories
    enabled_classes = build_yolo_classes()
    detector.set_classes(enabled_classes)

    motion = MotionAnalyzer(min_motion_ratio=msens, min_object_area=marea, sustain_frames=sustain)
    crowd = CrowdAnalyzer()
    fps_c = FPSCounter()

    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        # Webcam: buffer=1 for real-time, set resolution
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        st.error("Could not open video source.")
        return

    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_live else 0

    fidx = 0
    log = []
    peak_h, peak_a, peak_t = 0, 0, 0
    sum_h, sum_fps, n_up = 0.0, 0.0, 0
    last_density = {}
    last_danger = "SAFE"
    start_time = time.time()

    # Prepare live session data in session state
    # This ensures history is saved even if the user clicks Stop
    st.session_state["live_session"] = {
        "source": source_name or str(source),
        "frames": 0, "peak_humans": 0, "peak_animals": 0,
        "peak_total": 0, "avg_humans": 0, "avg_fps": 0,
        "density_level": "N/A", "danger_level": "SAFE",
        "duration_sec": 0, "summary": "", "notes": "",
    }

    st.session_state.running = True
    session_saved = False

    try:
        while cap.isOpened() and st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                if is_live:
                    continue  # webcam may drop frames
                break
            fidx += 1

            if skip_n > 1 and fidx % skip_n != 0:
                continue

            frame = resize(frame, max_w=proc_w)
            motion.update(frame)

            # Detect using detector with proper class filtering and crowd mode
            det = detector.detect(frame, crowd_mode=crowd_mode)
            boxes = det["boxes"]
            cfs = det["confidences"]
            cats = list(det["categories"])

            # Ensure numpy arrays
            if not isinstance(boxes, np.ndarray) or boxes.dtype != np.float32:
                boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4) if len(boxes) > 0 else np.empty((0, 4), dtype=np.float32)
            if not isinstance(cfs, np.ndarray) or cfs.dtype != np.float32:
                cfs = np.array(cfs, dtype=np.float32) if len(cfs) > 0 else np.empty(0, dtype=np.float32)

            # Validate with motion (filter photos/posters)
            boxes, cats, cfs = motion.validate(boxes, cats, cfs)

            # Moving objects (only if enabled)
            mboxes = []
            if do_motion:
                mboxes = motion.detect_moving(boxes)

            counts = count_visible(cats, len(mboxes))
            fv = fps_c.tick()

            # Density (humans only)
            if len(cats) > 0 and len(boxes) > 0:
                h_idx = np.array([i for i, c in enumerate(cats) if c == "Human"], dtype=np.intp)
                human_boxes = boxes[h_idx] if len(h_idx) > 0 else np.empty((0, 4), dtype=np.float32)
            else:
                human_boxes = np.empty((0, 4), dtype=np.float32)
            da = crowd.analyze(counts["humans"], human_boxes, frame.shape)
            last_density = da
            last_danger = da["danger_level"]

            # Track peaks
            peak_h = max(peak_h, counts["humans"])
            peak_a = max(peak_a, counts["animals"])
            peak_t = max(peak_t, counts["total"])
            sum_h += counts["humans"]
            sum_fps += fv
            n_up += 1

            # Update live session in session state continuously
            avg_h = sum_h / n_up if n_up > 0 else 0
            avg_f = sum_fps / n_up if n_up > 0 else 0
            st.session_state["live_session"] = {
                "source": source_name or str(source),
                "frames": fidx,
                "peak_humans": peak_h,
                "peak_animals": peak_a,
                "peak_total": peak_t,
                "avg_humans": round(avg_h, 1),
                "avg_fps": round(avg_f, 1),
                "density_level": da.get("density_level", "N/A"),
                "danger_level": last_danger,
                "duration_sec": round(time.time() - start_time, 1),
                "summary": da.get("summary", ""),
                "notes": "",
            }

            # Draw and display
            annotated = draw(frame.copy(), boxes, cats, cfs, mboxes)
            vid_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
            count_ph.markdown(render_counts(counts, fv), unsafe_allow_html=True)
            density_ph.markdown(render_density(da), unsafe_allow_html=True)

            if total_f > 0:
                prog_ph.progress(min(fidx / total_f, 1.0), text=f"{fidx}/{total_f}")

            if do_csv:
                ad_str = ", ".join(f"{k}:{v}" for k, v in counts["animal_details"].items())
                log.append({"frame": fidx, "time": datetime.now().strftime("%H:%M:%S"),
                            "humans": counts["humans"], "animals": counts["animals"],
                            "moving": counts["moving"], "total": counts["total"],
                            "density": da["density_level"], "danger": da["danger_level"],
                            "details": ad_str})

    except Exception as e:
        st.error(f"Error: {e}")
    finally:
        cap.release()
        st.session_state.running = False

        # Save session to history
        if fidx > 0:
            session_data = st.session_state.get("live_session")
            if session_data and session_data.get("frames", 0) > 0:
                hist.add_entry(st.session_state, session_data)
                session_saved = True
            st.session_state["live_session"] = None

        if do_csv and log:
            p = export_csv(log)
            with open(p, "r") as f:
                csv_ph.download_button("Download CSV", f.read(), "detection_log.csv", "text/csv")

        done_ph.success(
            f"Done. {fidx} frames in {time.time() - start_time:.1f}s. "
            f"Peak humans: {peak_h}."
            + (" Session saved to history." if session_saved else "")
        )


# -- Action handlers --
if stop:
    st.session_state.running = False

if go:
    if mode == "Upload Video":
        if uploaded:
            tf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tf.write(uploaded.read()); tf.flush()
            process(tf.name, is_live=False, source_name=uploaded.name)
            os.unlink(tf.name)
        else:
            st.warning("Upload a video file first.")
    elif mode == "Webcam":
        process(int(cam_idx), is_live=True, source_name=f"Webcam {cam_idx}")
    elif mode == "IP Camera / Mobile":
        if cam_url.strip():
            process(cam_url.strip(), is_live=True, source_name=cam_url.strip())
        else:
            st.warning("Enter a stream URL.")


# ================================================================
# TAB: HISTORY
# ================================================================
with tab_history:
    st.markdown('<div class="hdr">Detection History</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Previous sessions -- view, edit notes, or delete</div>', unsafe_allow_html=True)

    entries = hist.get_history(st.session_state)

    if not entries:
        st.info("No detection sessions recorded yet. Run a detection to see history here.")
    else:
        col_clear, _ = st.columns([1, 5])
        with col_clear:
            if st.button("Clear All History", use_container_width=True):
                hist.clear_history(st.session_state)
                st.rerun()

        for entry in entries:
            eid = entry["id"]
            dcol = {"SAFE": "#00d4aa", "CAUTION": "#e0c030", "WARNING": "#f07030", "DANGER": "#ff2525"}
            dc = dcol.get(entry.get("danger_level", "SAFE"), "#aaa")

            st.markdown(
                f'<div class="hist-card">'
                f'<div class="hist-head">'
                f'<div class="hist-title">#{eid} -- {entry.get("source", "Unknown")}</div>'
                f'<div class="hist-time">{entry.get("timestamp", "")}</div>'
                f'</div>'
                f'<div class="hist-stats">'
                f'Frames: {entry.get("frames", 0)} | '
                f'Peak humans: {entry.get("peak_humans", 0)} | '
                f'Peak animals: {entry.get("peak_animals", 0)} | '
                f'Avg humans: {entry.get("avg_humans", 0)} | '
                f'FPS: {entry.get("avg_fps", 0)} | '
                f'Duration: {entry.get("duration_sec", 0)}s | '
                f'Density: {entry.get("density_level", "N/A")} | '
                f'<span style="color:{dc}">{entry.get("danger_level", "SAFE")}</span>'
                f'</div>'
                f'<div class="hist-summary">{entry.get("summary", "")}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            hc1, hc2, hc3 = st.columns([3, 1, 1])
            with hc1:
                new_note = st.text_input(
                    f"Notes for #{eid}",
                    value=entry.get("notes", ""),
                    key=f"note_{eid}",
                    label_visibility="collapsed",
                    placeholder="Add notes...",
                )
            with hc2:
                if st.button("Save Note", key=f"save_{eid}", use_container_width=True):
                    hist.edit_notes(st.session_state, eid, new_note)
                    st.rerun()
            with hc3:
                if st.button("Delete", key=f"del_{eid}", use_container_width=True):
                    hist.delete_entry(st.session_state, eid)
                    st.rerun()


# ================================================================
# TAB: DASHBOARD
# ================================================================
with tab_dashboard:
    st.markdown('<div class="hdr">Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Summary across all detection sessions</div>', unsafe_allow_html=True)

    stats = hist.get_dashboard_stats(st.session_state)

    dc1, dc2, dc3, dc4, dc5, dc6 = st.columns(6)
    with dc1:
        st.markdown(f'<div class="dash-card"><div class="dash-v">{stats["total_sessions"]}</div><div class="dash-l">Sessions</div></div>', unsafe_allow_html=True)
    with dc2:
        st.markdown(f'<div class="dash-card"><div class="dash-v">{stats["total_frames"]}</div><div class="dash-l">Total Frames</div></div>', unsafe_allow_html=True)
    with dc3:
        st.markdown(f'<div class="dash-card"><div class="dash-v">{stats["highest_crowd"]}</div><div class="dash-l">Peak Crowd</div></div>', unsafe_allow_html=True)
    with dc4:
        st.markdown(f'<div class="dash-card"><div class="dash-v">{stats["avg_humans"]}</div><div class="dash-l">Avg Humans</div></div>', unsafe_allow_html=True)
    with dc5:
        st.markdown(f'<div class="dash-card"><div class="dash-v">{stats["most_common_density"]}</div><div class="dash-l">Common Density</div></div>', unsafe_allow_html=True)
    with dc6:
        dcol = "#ff2525" if stats["danger_sessions"] > 0 else "#00d4aa"
        st.markdown(f'<div class="dash-card"><div class="dash-v" style="color:{dcol}">{stats["danger_sessions"]}</div><div class="dash-l">Danger Sessions</div></div>', unsafe_allow_html=True)

    st.markdown("")
    st.markdown(f'<div class="dbar"><div class="dbar-info">{stats["summary"]}</div></div>', unsafe_allow_html=True)

    entries_all = hist.get_history(st.session_state)
    if entries_all:
        st.markdown("")
        st.markdown('<div class="sub">Session Condition Summary</div>', unsafe_allow_html=True)
        for entry in entries_all[:10]:
            dcol_map = {"SAFE": "#00d4aa", "CAUTION": "#e0c030", "WARNING": "#f07030", "DANGER": "#ff2525"}
            dc = dcol_map.get(entry.get("danger_level", "SAFE"), "#aaa")
            st.markdown(
                f'<div class="dbar" style="margin-bottom:0.3rem">'
                f'<div class="dbar-row">'
                f'<div class="dbar-info">#{entry["id"]} {entry.get("source", "")} -- {entry.get("timestamp", "")}</div>'
                f'<div class="dbar-cap">Peak: {entry.get("peak_humans", 0)} humans | Density: {entry.get("density_level", "N/A")}</div>'
                f'<div class="dbar-danger danger-{entry.get("danger_level", "SAFE")}">{entry.get("danger_level", "SAFE")}</div>'
                f'</div>'
                f'<div class="dbar-info" style="margin-top:0.2rem">{entry.get("summary", "")}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# -- Copyright --
st.markdown("---")
st.markdown('<div class="copy">copyright saivignesh</div>', unsafe_allow_html=True)
