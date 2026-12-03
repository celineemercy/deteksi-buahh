"""Train a true object detector after exporting bounding boxes from Roboflow."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from evaluate_detection import evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_yaml", type=Path, help="data.yaml dari export Roboflow YOLOv8")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not args.data_yaml.is_file():
        parser.error("data.yaml belum ditemukan; ekspor anotasi bounding box dari Roboflow")
    model = YOLO("yolo11n.pt")
    model.train(data=str(args.data_yaml.resolve()), epochs=args.epochs, imgsz=args.imgsz,
                batch=8, device=args.device, workers=0,
                project=str(Path(__file__).parent / "runs"), name="buah_detector", exist_ok=True)
    root = Path(__file__).parent
    best = root / "runs" / "buah_detector" / "weights" / "best.pt"
    destination = root / "models" / "buah_detector.pt"
    destination.parent.mkdir(exist_ok=True)
    shutil.copy2(best, destination)
    report = evaluate(destination, args.data_yaml, args.device)
    (root / "models" / "detection_evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
