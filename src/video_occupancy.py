# video_occupancy.py
# Seat occupancy from video using YOLO + ROI polygons with temporal debouncing.

import argparse
import csv
import json
import os
from collections import deque
from typing import Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


# ------------------------ Geometry helpers ------------------------

def polygon_to_mask(shape_hw: Tuple[int, int], polygon: np.ndarray) -> np.ndarray:
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
    return mask

def bbox_bottom_center_xyxy(b: np.ndarray) -> Tuple[int, int]:
    x1, y1, x2, y2 = b
    cx = int(round((x1 + x2) / 2.0))
    cy = int(round(y2))
    return cx, cy

def iou_bbox_polygon_xyxy(bbox: np.ndarray, polygon: np.ndarray, shape_hw: Tuple[int, int]) -> float:
    h, w = shape_hw
    x1, y1, x2, y2 = bbox.astype(int)
    x1 = max(0, min(w - 1, x1)); x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1)); y2 = max(0, min(h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    bbox_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(bbox_mask, (x1, y1), (x2, y2), 255, thickness=-1)
    poly_mask = polygon_to_mask((h, w), polygon)
    inter = cv2.bitwise_and(bbox_mask, poly_mask)
    inter_area = float(np.count_nonzero(inter))
    if inter_area == 0:
        return 0.0
    union_area = float(np.count_nonzero(cv2.bitwise_or(bbox_mask, poly_mask)))
    return inter_area / union_area if union_area > 0 else 0.0

def point_in_polygon(pt: Tuple[int, int], polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon.astype(np.float32), (float(pt[0]), float(pt[1])), False) >= 0


# ------------------------ Drawing helpers ------------------------

def draw_grid_png(seat_states_rc: Dict[Tuple[int, int], str],
                  grid_rows: int, grid_cols: int, out_path: str,
                  cell: int = 60, margin: int = 14):
    H = grid_rows * cell + (grid_rows + 1) * margin
    W = grid_cols * cell + (grid_cols + 1) * margin
    canvas = np.full((H, W, 3), 255, np.uint8)
    palette = {"occupied": (60, 60, 230), "free": (60, 180, 60), "unknown": (180, 180, 180)}
    font = cv2.FONT_HERSHEY_SIMPLEX
    for r in range(grid_rows):
        for c in range(grid_cols):
            x = margin + c * (cell + margin)
            y = margin + r * (cell + margin)
            st = seat_states_rc.get((r, c), "unknown")
            color = palette.get(st, palette["unknown"])
            cv2.rectangle(canvas, (x, y), (x + cell, y + cell), color, thickness=-1, lineType=cv2.LINE_AA)
            cv2.rectangle(canvas, (x, y), (x + cell, y + cell), (40, 40, 40), thickness=1, lineType=cv2.LINE_AA)
            cv2.putText(canvas, f"{r},{c}", (x + 6, y + cell - 8), font, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, canvas)


# ------------------------ Main ------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Seat occupancy from video using YOLO + ROI polygons")
    ap.add_argument("--video", required=True, help="Path to video file OR RTSP URL")
    ap.add_argument("--config", required=True, help="Path to seats_config.json")
    ap.add_argument("--model", default="yolo11x.pt", help="YOLO weights (e.g., yolo11x.pt or yolov8x.pt)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.60)
    ap.add_argument("--overlap_thresh", type=float, default=0.15, help="IoU threshold for seat-bbox hit")
    ap.add_argument("--min_area", type=float, default=2500.0, help="Discard very small person boxes (w*h)")
    ap.add_argument("--stride", type=int, default=2, help="Run detection every N frames (>=1)")
    ap.add_argument("--debounce", type=int, default=5, help="Temporal window K for majority voting per seat")
    ap.add_argument("--fps_out", type=float, default=1.0, help="Export states every X FPS (e.g., 1 = every 1s)")
    ap.add_argument("--outdir", default="./occ_results", help="Output directory")
    ap.add_argument("--save_video", action="store_true", help="Also save annotated video (MP4)")
    ap.add_argument("--save_prefix", default="occ", help="Output file prefix")
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    out_frames = os.path.join(args.outdir, "frames")
    out_grids = os.path.join(args.outdir, "grids")
    out_states = os.path.join(args.outdir, "states")
    for d in (out_frames, out_grids, out_states):
        os.makedirs(d, exist_ok=True)

    # Load config
    with open(args.config, "r") as f:
        cfg = json.load(f)
    seats = cfg["seats"]
    grid_rows = cfg["grid"]["rows"]
    grid_cols = cfg["grid"]["cols"]

    # Open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] Video opened: {args.video} ({width}x{height} @ ~{fps_in:.2f} fps, {total_frames} frames)")

    # ---- Auto-scale polygons from annotation image_size to video size ----
    cfg_img_w = (cfg.get("image_size") or {}).get("width")
    cfg_img_h = (cfg.get("image_size") or {}).get("height")
    if cfg_img_w and cfg_img_h and (cfg_img_w != width or cfg_img_h != height):
        sx = width  / float(cfg_img_w)
        sy = height / float(cfg_img_h)
        print(f"[INFO] Rescaling seat polygons by (sx={sx:.4f}, sy={sy:.4f})")
        for s in seats:
            poly = np.array(s["polygon"], dtype=np.float32)
            poly[:, 0] *= sx
            poly[:, 1] *= sy
            s["poly"] = poly.astype(np.int32)
    else:
        for s in seats:
            s["poly"] = np.array(s["polygon"], dtype=np.int32)
    # ---------------------------------------------------------------------

    # Annotated video writer (optional)
    vw = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(os.path.join(args.outdir, f"{args.save_prefix}_annotated.mp4"),
                             fourcc, fps_in, (width, height))

    # Load YOLO
    model = YOLO(args.model)

    # Debounce buffers
    K = max(1, int(args.debounce))
    history = {s["seat_id"]: deque(maxlen=K) for s in seats}

    # CSV logging
    csv_path = os.path.join(args.outdir, "occupancy.csv")
    with open(csv_path, "w", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow(["timestamp_sec", "seat_id", "occupied"])

    # Export cadence
    export_interval = max(1, int(round(fps_in / max(0.0001, args.fps_out))))
    frame_idx = -1

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        timestamp_sec = frame_idx / fps_in

        run_det = (frame_idx % max(1, args.stride) == 0)

        person_boxes: List[List[float]] = []
        if run_det:
            results = model.predict(
                source=frame,
                device=args.device,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                classes=[0],  # person only
                verbose=False
            )
            if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
                for b in boxes_xyxy:
                    x1, y1, x2, y2 = b
                    if (x2 - x1) * (y2 - y1) >= args.min_area:
                        person_boxes.append(b.tolist())

        # Per-frame seat hit
        seat_hit_now = {}
        for s in seats:
            sid = s["seat_id"]
            poly = s["poly"]
            hit = False
            for b in person_boxes:
                b = np.array(b, dtype=np.float32)
                bc = bbox_bottom_center_xyxy(b)
                if point_in_polygon(bc, poly):
                    hit = True
                    break
                iou = iou_bbox_polygon_xyxy(b, poly, (height, width))
                if iou >= args.overlap_thresh:
                    hit = True
                    break
            seat_hit_now[sid] = hit

        # Update debounce buffers
        for s in seats:
            sid = s["seat_id"]
            if run_det:
                history[sid].append(1 if seat_hit_now[sid] else 0)
            elif len(history[sid]) == 0:
                history[sid].append(0)

        # Majority vote -> current stable state
        seat_state = {}
        for s in seats:
            sid = s["seat_id"]
            if len(history[sid]) == 0:
                seat_state[sid] = "free"
            else:
                occ = int(round(np.mean(history[sid])))
                seat_state[sid] = "occupied" if occ >= 1 else "free"

        # Draw annotated frame
        vis = frame.copy()
        for s in seats:
            poly = s["poly"]
            st = seat_state[s["seat_id"]]
            color = (0, 0, 255) if st == "occupied" else (0, 200, 0)
            cv2.polylines(vis, [poly], True, color, 2, cv2.LINE_AA)
            x, y = poly[0]
            cv2.putText(vis, s["seat_id"], (int(x), int(y) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        for b in person_boxes:
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cx, cy = bbox_bottom_center_xyxy(np.array(b))
            cv2.circle(vis, (int(cx), int(cy)), 3, (255, 0, 0), -1)

        if vw is not None:
            vw.write(vis)

        # Export every ~1s if fps_out=1
        if frame_idx % export_interval == 0:
            ts_tag = f"{timestamp_sec:07.2f}".replace(".", "_")
            ann_path = os.path.join(out_frames, f"annotated_{ts_tag}.png")
            grid_path = os.path.join(out_grids, f"grid_{ts_tag}.png")
            json_path = os.path.join(out_states, f"seat_{ts_tag}.json")

            cv2.imwrite(ann_path, vis)

            grid_map = {}
            for s in seats:
                r, c = s["grid_pos"]
                grid_map[(r, c)] = seat_state[s["seat_id"]]
            draw_grid_png(grid_map, grid_rows, grid_cols, grid_path)

            with open(json_path, "w") as jf:
                json.dump({"timestamp_sec": round(timestamp_sec, 3),
                           "seat_state": seat_state}, jf, indent=2)

            with open(os.path.join(args.outdir, "occupancy.csv"), "a", newline="") as cf:
                writer = csv.writer(cf)
                for s in seats:
                    writer.writerow([f"{timestamp_sec:.3f}",
                                     s["seat_id"],
                                     1 if seat_state[s["seat_id"]] == "occupied" else 0])

            if run_det and len(person_boxes) >= 2 and all(v == "free" for v in seat_state.values()):
                print("[WARN] Multiple persons detected but all seats 'free' → check ROI alignment and overlap_thresh.")

    cap.release()
    if vw is not None:
        vw.release()
    print(f"[OK] Finished. Results at: {args.outdir}")
    print("      - annotated frames:  frames/")
    print("      - grids:             grids/")
    print("      - per-second states: states/")
    print("      - CSV timeline:      occupancy.csv")


if __name__ == "__main__":
    main()