"""Benchmark YOLOv8 detection on one fixed test video.

Measures real, reproducible numbers on this machine — no estimates:
  * per-frame inference latency (mean / p50 / p95, ms)
  * inference FPS and end-to-end FPS (including video decode)
  * detections per frame + most common classes
for yolov8n / yolov8s / yolov8m, plus the app's own ByteTrack path
(detector.ObjectDetector.track) for the default model.

Usage:
    python benchmark.py [--video examples/test_video.mp4]
                        [--models yolov8n yolov8s yolov8m]
                        [--conf 0.30] [--iou 0.50] [--imgsz 640]
                        [--warmup 10] [--out benchmark_results.md]

Writes benchmark_results.md (and .json) next to this file.
The fixed test video is examples/test_video.mp4 — 10 s, 30 fps, 1280x720,
generated from examples/bus.jpg with a slow ffmpeg zoompan so every frame
differs (tracking has something to do). Regenerate it with:
    ffmpeg -loop 1 -i examples/bus.jpg -vf \
      "zoompan=z='min(zoom+0.0012,1.4)':d=300:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps=30" \
      -t 10 -c:v libx264 -pix_fmt yuv420p examples/test_video.mp4
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _pctl(values, q):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def _ensure_video(video_path):
    """Regenerate the fixed test video from examples/bus.jpg if missing."""
    video_path = Path(video_path)
    if video_path.exists():
        return
    src = HERE / "examples" / "bus.jpg"
    if not src.exists():
        raise SystemExit(
            f"test video missing: {video_path} (and no {src} to "
            "regenerate it from)")
    print(f"test video not found — regenerating {video_path} from "
          f"{src} ...")
    cmd = ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", str(src),
           "-vf", "zoompan=z='min(zoom+0.0012,1.4)':d=300:"
                  "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps=30",
           "-t", "10", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           str(video_path)]
    subprocess.run(cmd, check=True)


def _read_frames(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video_path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, {"frames": len(frames), "declared_frames": n,
                    "fps": fps, "width": w, "height": h}


def bench_predict(model_name, frames, conf, iou, imgsz, warmup):
    from ultralytics import YOLO

    model = YOLO(f"{model_name}.pt")  # auto-downloads if missing
    model.to("cpu")
    # Warm-up (weights load + first-run overhead), untimed.
    for frame in frames[:warmup]:
        model.predict(frame, conf=conf, iou=iou, imgsz=imgsz,
                      device="cpu", verbose=False)
    lat, counts, classes = [], [], Counter()
    t0 = time.perf_counter()
    for frame in frames:
        s = time.perf_counter()
        res = model.predict(frame, conf=conf, iou=iou, imgsz=imgsz,
                            device="cpu", verbose=False)[0]
        lat.append((time.perf_counter() - s) * 1000.0)
        n = len(res.boxes)
        counts.append(n)
        for c in res.boxes.cls.int().tolist():
            classes[model.names[c]] += 1
    wall = time.perf_counter() - t0
    return {
        "model": model_name,
        "path": "predict (detection only, no tracker)",
        "frames": len(frames),
        "mean_latency_ms": round(statistics.mean(lat), 2),
        "p50_latency_ms": round(_pctl(lat, 0.50), 2),
        "p95_latency_ms": round(_pctl(lat, 0.95), 2),
        "min_latency_ms": round(min(lat), 2),
        "max_latency_ms": round(max(lat), 2),
        "inference_fps": round(len(frames) / (sum(lat) / 1000.0), 2),
        "end_to_end_fps": round(len(frames) / wall, 2),
        "total_detections": sum(counts),
        "mean_detections_per_frame": round(statistics.mean(counts), 2),
        "top_classes": dict(classes.most_common(5)),
    }


def bench_track(frames, conf, iou, warmup):
    """The app's own path: detector.ObjectDetector.track (YOLO + ByteTrack)."""
    from detector import ObjectDetector

    det = ObjectDetector(weights="yolov8n.pt", conf=conf, iou=iou)
    for frame in frames[:warmup]:
        det.track(frame)
    lat, counts, tracks = [], [], set()
    t0 = time.perf_counter()
    for frame in frames:
        s = time.perf_counter()
        dets = det.track(frame)
        lat.append((time.perf_counter() - s) * 1000.0)
        counts.append(len(dets))
        for d in dets:
            if d["track_id"] >= 0:
                tracks.add(d["track_id"])
    wall = time.perf_counter() - t0
    return {
        "model": "yolov8n",
        "path": "track (YOLO + ByteTrack, as the app runs it)",
        "frames": len(frames),
        "mean_latency_ms": round(statistics.mean(lat), 2),
        "p50_latency_ms": round(_pctl(lat, 0.50), 2),
        "p95_latency_ms": round(_pctl(lat, 0.95), 2),
        "min_latency_ms": round(min(lat), 2),
        "max_latency_ms": round(max(lat), 2),
        "inference_fps": round(len(frames) / (sum(lat) / 1000.0), 2),
        "end_to_end_fps": round(len(frames) / wall, 2),
        "total_detections": sum(counts),
        "mean_detections_per_frame": round(statistics.mean(counts), 2),
        "unique_track_ids": len(tracks),
        "top_classes": {},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(HERE / "examples" / "test_video.mp4"))
    ap.add_argument("--models", nargs="+",
                    default=["yolov8n", "yolov8s", "yolov8m"])
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--no-track", action="store_true",
                    help="skip the ByteTrack path")
    ap.add_argument("--out", default=str(HERE / "benchmark_results.md"))
    args = ap.parse_args()

    import ultralytics
    _ensure_video(args.video)
    frames, vinfo = _read_frames(args.video)
    print(f"video: {args.video} — {vinfo['frames']} frames, "
          f"{vinfo['width']}x{vinfo['height']} @ {vinfo['fps']:.0f} fps")
    print(f"hardware: {platform.machine()} CPU, torch {torch.__version__}, "
          f"ultralytics {ultralytics.__version__}, "
          f"torch threads {torch.get_num_threads()}, device cpu")
    print(f"settings: conf={args.conf} iou={args.iou} imgsz={args.imgsz} "
          f"warmup={args.warmup} frames\n")

    results = []
    for m in args.models:
        print(f"[{m}] running predict() on {len(frames)} frames ...",
              flush=True)
        r = bench_predict(m, frames, args.conf, args.iou, args.imgsz,
                          args.warmup)
        results.append(r)
        print(f"[{m}] mean {r['mean_latency_ms']} ms  p50 "
              f"{r['p50_latency_ms']} ms  p95 {r['p95_latency_ms']} ms  "
              f"FPS {r['inference_fps']}  "
              f"det/frame {r['mean_detections_per_frame']}", flush=True)
    if not args.no_track:
        print(f"[yolov8n+ByteTrack] running track() on {len(frames)} frames "
              f"...", flush=True)
        r = bench_track(frames, args.conf, args.iou, args.warmup)
        results.append(r)
        print(f"[track] mean {r['mean_latency_ms']} ms  p50 "
              f"{r['p50_latency_ms']} ms  p95 {r['p95_latency_ms']} ms  "
              f"FPS {r['inference_fps']}  unique tracks "
              f"{r['unique_track_ids']}", flush=True)

    out_path = Path(args.out)
    hw = (f"CPU-only cloud VM ({platform.machine()}), torch "
          f"{torch.__version__}, ultralytics {ultralytics.__version__}, "
          f"opencv {cv2.__version__}, torch threads "
          f"{torch.get_num_threads()}, device=cpu, half=False "
          f"(predict path) / half=True (app track path, as shipped)")
    lines = [
        "# Benchmark results — Real-Time Object Detection",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d')}  ",
        f"**Hardware:** {hw}  ",
        f"**Video:** `examples/test_video.mp4` — {vinfo['frames']} frames, "
        f"{vinfo['width']}x{vinfo['height']} @ {vinfo['fps']:.0f} fps, 10 s, "
        "generated from `examples/bus.jpg` with a slow ffmpeg zoompan "
        "(fixed input — re-run this script to reproduce).  ",
        f"**Settings:** conf={args.conf}, iou={args.iou}, "
        f"imgsz={args.imgsz}, warm-up={args.warmup} frames (untimed). "
        "Latency is per-frame inference time (model call only); "
        "`inference FPS` = frames / sum(latency); `end-to-end FPS` "
        "includes video decode + loop overhead.  ",
        "",
        "| Model | Path | Mean latency | p50 | p95 | Inference FPS | "
        "End-to-end FPS | Detections/frame |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['model']} | {r['path']} | {r['mean_latency_ms']} ms | "
            f"{r['p50_latency_ms']} ms | {r['p95_latency_ms']} ms | "
            f"{r['inference_fps']} | {r['end_to_end_fps']} | "
            f"{r['mean_detections_per_frame']} |")
    lines += [
        "",
        "## Per-model detail",
        "",
    ]
    for r in results:
        lines += [
            f"### {r['model']} — {r['path']}",
            "",
            f"- Frames: {r['frames']}",
            f"- Mean latency: {r['mean_latency_ms']} ms "
            f"(min {r['min_latency_ms']} ms, max {r['max_latency_ms']} ms)",
            f"- p50 latency: {r['p50_latency_ms']} ms, "
            f"p95 latency: {r['p95_latency_ms']} ms",
            f"- Inference FPS: {r['inference_fps']}, "
            f"end-to-end FPS: {r['end_to_end_fps']}",
            f"- Total detections: {r['total_detections']} "
            f"({r['mean_detections_per_frame']} per frame)",
        ]
        if r["top_classes"]:
            lines.append("- Most common classes: " + ", ".join(
                f"{k} ({v})" for k, v in r["top_classes"].items()))
        if "unique_track_ids" in r:
            lines.append(f"- Unique ByteTrack IDs: {r['unique_track_ids']}")
        lines.append("")
    lines += [
        "## Notes",
        "",
        "- These are CPU numbers on a shared cloud VM — a local laptop/GPU "
        "will be faster; the comparison between models on the same machine "
        "is the meaningful part.",
        "- No accuracy (mAP) is claimed here: the test video has no ground-"
        "truth labels. This benchmark measures speed, not detection quality.",
        "- The repo is a generic COCO-80 object-detection demo (pretrained "
        "YOLOv8). There is no custom helmet / PPE / safety-gear training "
        "in this repo.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    json_path = out_path.with_suffix(".json")
    json_path.write_text(json.dumps(
        {"date": time.strftime("%Y-%m-%d"), "hardware": hw,
         "video": str(args.video), "video_info": vinfo,
         "settings": {"conf": args.conf, "iou": args.iou,
                      "imgsz": args.imgsz, "warmup": args.warmup},
         "results": results}, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path} and {json_path}")


if __name__ == "__main__":
    main()
