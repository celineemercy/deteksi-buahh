"""Evaluate the fruit detector on the held-out Roboflow test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def evaluate(model_path: Path, data_yaml: Path, device: str = "cpu") -> dict:
    metrics = YOLO(str(model_path)).val(data=str(data_yaml.resolve()), split="test",
                                        device=device, workers=0, verbose=False)
    per_class = {}
    for index, class_id in enumerate(metrics.box.ap_class_index):
        precision, recall, ap50, ap = metrics.box.class_result(index)
        per_class[metrics.names[int(class_id)]] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "map50": round(float(ap50), 4),
            "map50_95": round(float(ap), 4),
        }
    return {"split": "test", "images": len(list((data_yaml.parent / "test" / "images").glob("*.jpg"))),
            "map50": round(float(metrics.box.map50), 4),
            "map50_95": round(float(metrics.box.map), 4),
            "per_class": per_class, "model": str(model_path.resolve())}


if __name__ == "__main__":
    root = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=root / "models" / "buah_detector.pt")
    parser.add_argument("--data", type=Path, default=root / "roboflow_export" / "data.yaml")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    report = evaluate(args.model, args.data, args.device)
    destination = root / "models" / "detection_evaluation.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
