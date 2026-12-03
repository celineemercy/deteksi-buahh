"""Detect fruit and freshness in one image from the command line."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path,
                        default=Path(__file__).parent / "models" / "buah_detector.pt")
    parser.add_argument("--conf", type=float, default=0.55)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Gambar tidak ditemukan: {args.image}")
    if not args.model.is_file():
        parser.error(f"Model tidak ditemukan: {args.model}")
    result = YOLO(str(args.model)).predict(str(args.image), conf=args.conf, verbose=False)[0]
    detections = [
        {"class": result.names[int(box.cls[0])],
         "confidence": round(float(box.conf[0]), 4),
         "xyxy": [round(float(value), 1) for value in box.xyxy[0].tolist()]}
        for box in result.boxes
    ]
    print(json.dumps({"image": str(args.image), "detections": detections},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
