# Benchmark results — Real-Time Object Detection

**Date:** 2026-11-29  
**Hardware:** CPU-only cloud VM (x86_64), torch 2.15.0+cu132, ultralytics 8.4.220, opencv 5.1.0, torch threads 3, device=cpu, half=False (predict path) / half=True (app track path, as shipped)  
**Video:** `examples/test_video.mp4` — 300 frames, 1280x720 @ 30 fps, 10 s, generated from `examples/bus.jpg` with a slow ffmpeg zoompan (fixed input — re-run this script to reproduce).  
**Settings:** conf=0.3, iou=0.5, imgsz=640, warm-up=10 frames (untimed). Latency is per-frame inference time (model call only); `inference FPS` = frames / sum(latency); `end-to-end FPS` includes video decode + loop overhead.  

| Model | Path | Mean latency | p50 | p95 | Inference FPS | End-to-end FPS | Detections/frame |
|---|---|---|---|---|---|---|---|
| yolov8n | predict (detection only, no tracker) | 80.01 ms | 85.32 ms | 115.56 ms | 12.5 | 12.46 | 4.03 |
| yolov8s | predict (detection only, no tracker) | 190.91 ms | 187.68 ms | 291.56 ms | 5.24 | 5.23 | 4.38 |
| yolov8m | predict (detection only, no tracker) | 415.4 ms | 387.83 ms | 613.11 ms | 2.41 | 2.4 | 4.36 |
| yolov8n | track (YOLO + ByteTrack, as the app runs it) | 84.57 ms | 87.25 ms | 157.66 ms | 11.82 | 11.82 | 3.62 |

## Per-model detail

### yolov8n — predict (detection only, no tracker)

- Frames: 300
- Mean latency: 80.01 ms (min 29.54 ms, max 223.46 ms)
- p50 latency: 85.32 ms, p95 latency: 115.56 ms
- Inference FPS: 12.5, end-to-end FPS: 12.46
- Total detections: 1209 (4.03 per frame)
- Most common classes: person (775), bus (297), car (108), chair (20), airplane (9)

### yolov8s — predict (detection only, no tracker)

- Frames: 300
- Mean latency: 190.91 ms (min 125.65 ms, max 411.04 ms)
- p50 latency: 187.68 ms, p95 latency: 291.56 ms
- Inference FPS: 5.24, end-to-end FPS: 5.23
- Total detections: 1314 (4.38 per frame)
- Most common classes: person (898), bus (253), car (111), skateboard (52)

### yolov8m — predict (detection only, no tracker)

- Frames: 300
- Mean latency: 415.4 ms (min 320.83 ms, max 1279.58 ms)
- p50 latency: 387.83 ms, p95 latency: 613.11 ms
- Inference FPS: 2.41, end-to-end FPS: 2.4
- Total detections: 1307 (4.36 per frame)
- Most common classes: person (960), bus (300), cup (12), frisbee (10), suitcase (9)

### yolov8n — track (YOLO + ByteTrack, as the app runs it)

- Frames: 300
- Mean latency: 84.57 ms (min 30.86 ms, max 292.46 ms)
- p50 latency: 87.25 ms, p95 latency: 157.66 ms
- Inference FPS: 11.82, end-to-end FPS: 11.82
- Total detections: 1086 (3.62 per frame)
- Unique ByteTrack IDs: 9

## Notes

- These are CPU numbers on a shared cloud VM — a local laptop/GPU will be faster; the comparison between models on the same machine is the meaningful part.
- No accuracy (mAP) is claimed here: the test video has no ground-truth labels. This benchmark measures speed, not detection quality.
- The repo is a generic COCO-80 object-detection demo (pretrained YOLOv8). There is no custom helmet / PPE / safety-gear training in this repo.
