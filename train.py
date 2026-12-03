"""Fine tune an ImageNet pretrained YOLO11 classification model."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from ultralytics import YOLO


ROOT = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data_split")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = YOLO("yolo11n-cls.pt")
    model.train(
        data=str(args.data.resolve()), epochs=args.epochs, imgsz=224,
        batch=args.batch, device=args.device, workers=0,
        project=str(ROOT / "runs"), name="buah_4kelas", exist_ok=True,
        seed=42, plots=True,
    )
    best = ROOT / "runs" / "buah_4kelas" / "weights" / "best.pt"
    destination = ROOT / "models" / "buah_4kelas.pt"
    destination.parent.mkdir(exist_ok=True)
    shutil.copy2(best, destination)
    trained = YOLO(str(destination))
    images = sorted((args.data / "test").glob("*/*.jpg"))
    actual, predicted = [], []
    for image in images:
        result = trained.predict(str(image), device=args.device, verbose=False)[0]
        actual.append(image.parent.name)
        predicted.append(result.names[result.probs.top1])
    labels = sorted(set(actual))
    report = {
        "model": str(destination), "test_images": len(images),
        "accuracy": accuracy_score(actual, predicted),
        "classification_report": classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
        "labels": labels,
    }
    (ROOT / "models" / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
