"""
Vision-Trackers Studio — FastAPI Backend & Web UI Server
========================================================
Turn the Vision-Trackers MOT17 tracking pipeline into an interactive web product.

Features:
  - Upload any MP4/AVI/MOV video -> run YOLOv11n (pretrained or fine-tuned) +
    Appearance-Aware Tracker (or Side-by-Side Baseline vs. Proposed Comparison)
  - 1-click MOT17-09-FRCNN sample demo runner
  - Live MOT17 Benchmark Dashboard (real tables & 7 evaluation plots)
  - Downloadable annotated video and MOT-format trajectory (.txt)

Run locally:
  python app.py
Then open http://localhost:8000 in your browser.
"""

from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.detection.detect_mot import DEFAULT_CACHE_DIR, MOT17_TRAIN_DIR, get_sequence_images, load_detection_cache
from src.visualization.render import _draw_tracks_on_frame
from tracker import build_tracker


PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "static"
EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluation"
PLOTS_DIR = EVAL_DIR / "plots"
WEB_RUNS_DIR = PROJECT_ROOT / "outputs" / "web_runs"
WEB_RUNS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATHS = {
    "yolo11n": PROJECT_ROOT / "yolo11n.pt",
    "finetuned": PROJECT_ROOT / "outputs" / "training" / "best.pt",
}

_MODEL_CACHE: dict[str, object] = {}


def _get_yolo(detector: str):
    if detector not in MODEL_PATHS:
        raise HTTPException(status_code=400, detail=f"Unknown detector: {detector}")
    weights = MODEL_PATHS[detector]
    if not weights.exists():
        raise HTTPException(status_code=404, detail=f"Weights file not found: {weights}")
    if detector not in _MODEL_CACHE:
        from ultralytics import YOLO
        _MODEL_CACHE[detector] = YOLO(str(weights))
    return _MODEL_CACHE[detector]


def _open_video_writer(base_path: Path, fps: float, size: tuple[int, int]):
    """Open a browser-friendly VideoWriter (prefers H.264 mp4, falls back to VP8 webm or mp4v)."""
    candidates = [
        (".mp4", "avc1"),
        (".webm", "VP80"),
        (".mp4", "mp4v"),
    ]
    for ext, fourcc_str in candidates:
        out_path = base_path.with_suffix(ext)
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*fourcc_str),
            float(max(fps, 1.0)),
            size,
        )
        if writer.isOpened():
            return writer, out_path, fourcc_str
        writer.release()
    raise RuntimeError("Could not initialize OpenCV VideoWriter with any codec.")


def _maybe_transcode_h264(video_path: Path, fourcc_str: str) -> Path:
    """If ffmpeg is installed and video used mp4v, transcode to H.264 for universal browser playback."""
    if fourcc_str != "mp4v" or shutil.which("ffmpeg") is None:
        return video_path
    h264_path = video_path.with_name(video_path.stem + "_h264.mp4")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(video_path),
                "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(h264_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        video_path.unlink(missing_ok=True)
        return h264_path
    except Exception:
        return video_path


app = FastAPI(title="Vision-Trackers Studio", version="1.0.0")
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if PLOTS_DIR.is_dir():
    app.mount("/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")


@app.get("/", response_class=HTMLResponse)
def index():
    html_file = STATIC_DIR / "index.html"
    if not html_file.exists():
        return HTMLResponse("<h1>Vision-Trackers Studio</h1><p>Missing static/index.html</p>", status_code=500)
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/api/status")
def api_status():
    import torch
    sample_seq_ready = (MOT17_TRAIN_DIR / "MOT17-09-FRCNN" / "img1").is_dir()
    return {
        "status": "online",
        "device": "CUDA GPU" if torch.cuda.is_available() else "CPU",
        "models": {k: v.exists() for k, v in MODEL_PATHS.items()},
        "sample_mot17_09_ready": sample_seq_ready,
    }


@app.get("/api/metrics")
def api_metrics():
    out = {"detection": [], "visibility": [], "tracking": [], "plots": []}
    for key, fname in [
        ("detection", "detection_metrics.csv"),
        ("visibility", "visibility_recall.csv"),
        ("tracking", "tracking_metrics.csv"),
    ]:
        p = EVAL_DIR / fname
        if p.exists():
            df = pd.read_csv(p)
            out[key] = df.to_dict(orient="records")
    if PLOTS_DIR.is_dir():
        out["plots"] = [
            {"name": p.stem.replace("_", " ").title(), "url": f"/plots/{p.name}"}
            for p in sorted(PLOTS_DIR.glob("*.png"))
        ]
    return out


@app.get("/api/media/{filename}")
def get_media(filename: str):
    safe_name = Path(filename).name
    path = WEB_RUNS_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Media file not found")
    media_type = None
    if path.suffix == ".mp4":
        media_type = "video/mp4"
    elif path.suffix == ".webm":
        media_type = "video/webm"
    elif path.suffix == ".jpg":
        media_type = "image/jpeg"
    elif path.suffix == ".txt":
        media_type = "text/plain"
    return FileResponse(str(path), media_type=media_type, filename=safe_name)


def _process_frames_generator(
    frames_iter,
    total_frames: int,
    fps: float,
    detector: str,
    tracker_mode: str,
    conf: float,
    precomputed_dets: dict | None = None,
    precomputed_feats: dict | None = None,
):
    """Run detection + tracking on a stream of BGR frames and write annotated output video + MOT txt."""
    run_id = uuid.uuid4().hex[:8]
    t0 = time.time()

    model = None if precomputed_dets is not None else _get_yolo(detector)
    is_compare = tracker_mode == "compare"

    tr_main = build_tracker("person6" if is_compare else tracker_mode)
    tr_base = build_tracker("person5") if is_compare else None
    trails_main: dict[int, list[tuple[int, int]]] = {}
    trails_base: dict[int, list[tuple[int, int]]] = {}

    writer = None
    out_video_path = None
    used_fourcc = "mp4v"
    preview_path = WEB_RUNS_DIR / f"run_{run_id}_preview.jpg"
    txt_path = WEB_RUNS_DIR / f"run_{run_id}_tracks.txt"

    mot_lines: list[str] = []
    frames_done = 0
    peak_active = 0
    total_dets = 0
    preview_saved = False
    preview_target = max(1, min(30, total_frames // 2))

    label_map = {
        "person5": "Baseline IoU Tracker",
        "fused": "Fused (IoU + HSV) Tracker",
        "reid": "IoU + Re-ID Tracker",
        "person6": "Proposed (HSV Fused + Re-ID)",
    }

    for f_idx, frame in enumerate(frames_iter, start=1):
        h, w = frame.shape[:2]

        if precomputed_dets is not None:
            dets = precomputed_dets.get(f_idx, np.zeros((0, 5), dtype=np.float32))
            if len(dets) > 0:
                keep = dets[:, 4] >= conf
                dets = dets[keep]
                feats = precomputed_feats[f_idx][keep] if (precomputed_feats and f_idx in precomputed_feats) else None
            else:
                feats = None
        else:
            res = model.predict(source=frame, classes=[0], conf=conf, imgsz=640, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                scores = res.boxes.conf.cpu().numpy().astype(np.float32)[:, None]
                dets = np.concatenate([xyxy, scores], axis=1)
            else:
                dets = np.zeros((0, 5), dtype=np.float32)
            feats = None

        total_dets += len(dets)

        if is_compare:
            t_left = tr_base.update(dets, frame=frame, feats=feats)
            t_right = tr_main.update(dets, frame=frame, feats=feats)
            peak_active = max(peak_active, len(t_right))

            vis_l = _draw_tracks_on_frame(
                frame, t_left, trails_base,
                header_left="Baseline IoU Tracker",
                header_right=f"F{f_idx} | Active: {len(t_left)} | IDs: {len(trails_base)}",
            )
            vis_r = _draw_tracks_on_frame(
                frame, t_right, trails_main,
                header_left="Proposed (HSV Fused + Re-ID)",
                header_right=f"F{f_idx} | Active: {len(t_right)} | IDs: {len(trails_main)}",
            )
            pw = min(720, w)
            ph = int(round(h * (pw / float(w))))
            div = np.full((ph, 6, 3), 235, dtype=np.uint8)
            vis = np.hstack([
                cv2.resize(vis_l, (pw, ph), interpolation=cv2.INTER_AREA),
                div,
                cv2.resize(vis_r, (pw, ph), interpolation=cv2.INTER_AREA),
            ])
            tracks_for_txt = t_right
        else:
            tracks = tr_main.update(dets, frame=frame, feats=feats)
            peak_active = max(peak_active, len(tracks))
            vis = _draw_tracks_on_frame(
                frame, tracks, trails_main,
                header_left=f"{detector} | {label_map.get(tracker_mode, tracker_mode)}",
                header_right=f"Frame {f_idx} | Active: {len(tracks)} | Unique IDs: {len(trails_main)}",
            )
            tracks_for_txt = tracks

        for x1, y1, x2, y2, tid in tracks_for_txt:
            mot_lines.append(f"{f_idx},{int(tid)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,-1,-1,-1")

        if writer is None:
            oh, ow = vis.shape[:2]
            writer, out_video_path, used_fourcc = _open_video_writer(
                WEB_RUNS_DIR / f"run_{run_id}_out", fps, (ow, oh)
            )
        writer.write(vis)
        frames_done += 1

        if not preview_saved and f_idx >= preview_target:
            cv2.imwrite(str(preview_path), vis)
            preview_saved = True

    if writer is not None:
        writer.release()
    if out_video_path is None:
        raise HTTPException(status_code=400, detail="No readable video frames found.")

    out_video_path = _maybe_transcode_h264(out_video_path, used_fourcc)
    txt_path.write_text("\n".join(mot_lines), encoding="utf-8")

    elapsed = max(time.time() - t0, 1e-6)
    return {
        "run_id": run_id,
        "frames_processed": frames_done,
        "total_detections": int(total_dets),
        "unique_ids": len(trails_main),
        "baseline_unique_ids": len(trails_base) if is_compare else None,
        "peak_active_tracks": int(peak_active),
        "processing_fps": round(frames_done / elapsed, 2),
        "elapsed_sec": round(elapsed, 2),
        "video_url": f"/api/media/{out_video_path.name}",
        "preview_url": f"/api/media/{preview_path.name}" if preview_path.exists() else None,
        "tracks_txt_url": f"/api/media/{txt_path.name}",
        "mode": tracker_mode,
        "detector": detector,
    }


@app.post("/api/track/upload")
async def track_uploaded_video(
    file: UploadFile = File(...),
    detector: str = Form("yolo11n"),
    tracker_mode: str = Form("person6"),
    conf: float = Form(0.25),
    max_frames: int = Form(150),
):
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    tmp_path = WEB_RUNS_DIR / f"upload_{uuid.uuid4().hex[:8]}{suffix}"
    try:
        with tmp_path.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)

        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not decode uploaded video file.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames)
        limit = min(n_total, max_frames) if max_frames > 0 else n_total

        def _gen():
            count = 0
            while count < limit:
                ok, frm = cap.read()
                if not ok:
                    break
                count += 1
                yield frm
            cap.release()

        return _process_frames_generator(
            _gen(), total_frames=limit, fps=fps,
            detector=detector, tracker_mode=tracker_mode, conf=conf,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/track/sample")
def track_sample_mot17(
    detector: str = Form("yolo11n"),
    tracker_mode: str = Form("compare"),
    conf: float = Form(0.25),
    max_frames: int = Form(150),
):
    seq = "MOT17-09-FRCNN"
    seq_dir = MOT17_TRAIN_DIR / seq
    if (seq_dir / "img1").is_dir():
        img_paths = get_sequence_images(seq_dir)
        if max_frames > 0:
            img_paths = img_paths[:max_frames]

        cache_npz = DEFAULT_CACHE_DIR / detector / f"{seq}.npz"
        pre_dets, pre_feats = (None, None)
        if cache_npz.exists():
            pre_dets, pre_feats = load_detection_cache(cache_npz)

        def _gen():
            for p in img_paths:
                frm = cv2.imread(str(p))
                if frm is not None:
                    yield frm

        return _process_frames_generator(
            _gen(),
            total_frames=len(img_paths),
            fps=25.0,
            detector=detector,
            tracker_mode=tracker_mode,
            conf=conf,
            precomputed_dets=pre_dets,
            precomputed_feats=pre_feats,
        )

    # Built-in lightweight sample clip (works out-of-the-box with NO dataset download!)
    sample_mp4 = STATIC_DIR / "sample_mot17_09.mp4"
    if not sample_mp4.exists():
        raise HTTPException(
            status_code=404,
            detail="No sample clip or MOT17 dataset found. Upload any video to test.",
        )

    cap = cv2.VideoCapture(str(sample_mp4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 100)
    limit = min(n_total, max_frames) if max_frames > 0 else n_total

    def _gen_mp4():
        count = 0
        while count < limit:
            ok, frm = cap.read()
            if not ok:
                break
            count += 1
            yield frm
        cap.release()

    return _process_frames_generator(
        _gen_mp4(),
        total_frames=limit,
        fps=fps,
        detector=detector,
        tracker_mode=tracker_mode,
        conf=conf,
    )


if __name__ == "__main__":
    import uvicorn
    print("\n========================================================")
    print("  Vision-Trackers Studio running at http://localhost:8000")
    print("========================================================\n")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
