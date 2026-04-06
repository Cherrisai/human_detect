# AI Human and Animal Detection System

Real-time detection and counting of humans, animals, and moving objects. Crowd density estimation with capacity prediction and danger level assessment. Works on webcam, uploaded video, and IP/mobile cameras.

deploy link:
https://huggingface.co/spaces/cherrisai/human_detect

## Features

- Multi-scale crowd detection for heads, children, partial bodies
- Motion validation filters out photos, posters, mannequins
- Crowd density level (LOW / MODERATE / HIGH / VERY HIGH / CRITICAL)
- Capacity prediction (standing and sitting estimates)
- Overcrowding danger indicator with pulse animation on DANGER
- Real-speed video playback matching source FPS
- Detection history with edit notes and delete
- Dashboard with cross-session summary
- Clean bracket-only detection boxes (no text on video)
- CSV export with density and danger data

## Corrupted Model Fix

If you see "PytorchStreamReader" error:

    rm -f yolov8*.pt
    rm -rf ~/.cache/ultralytics/

Restart the app. Model will re-download automatically.

## Run

    pip install -r requirements.txt
    streamlit run app.py

## Files

    app.py              Main UI with detection, history, dashboard tabs
    detector.py         Multi-scale YOLO with corruption recovery
    motion.py           Motion validation and moving object detection
    density.py          Crowd density, capacity, danger estimation
    history.py          Session history with edit/delete
    utils.py            Clean bracket drawing and counting
    requirements.txt    Dependencies
    packages.txt        System packages for HF Spaces

## copyright saivignesh
