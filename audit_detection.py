"""Summarize the exported Roboflow detection labels."""

from collections import Counter
from pathlib import Path


root = Path(__file__).parent / "roboflow_export"


def iou(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left = max(ax - aw / 2, bx - bw / 2)
    top = max(ay - ah / 2, by - bh / 2)
    right = min(ax + aw / 2, bx + bw / 2)
    bottom = min(ay + ah / 2, by + bh / 2)
    overlap = max(0, right - left) * max(0, bottom - top)
    return overlap / (aw * ah + bw * bh - overlap) if overlap else 0


for split in ("train", "valid", "test"):
    images = list((root / split / "images").glob("*.jpg"))
    labels = list((root / split / "labels").glob("*.txt"))
    class_counts: Counter[int] = Counter()
    empty = duplicates = invalid = near_duplicates = 0
    for label in labels:
        lines = [line.strip() for line in label.read_text().splitlines() if line.strip()]
        empty += not lines
        duplicates += len(lines) - len(set(lines))
        parsed = []
        for line in lines:
            parts = line.split()
            if len(parts) != 5 or not all(0 <= float(value) <= 1 for value in parts[1:]):
                invalid += 1
                continue
            class_id = int(parts[0])
            class_counts[class_id] += 1
            parsed.append((class_id, [float(value) for value in parts[1:]]))
        for index, (class_id, box) in enumerate(parsed):
            near_duplicates += sum(
                iou(box, other_box) > 0.9
                for other_class, other_box in parsed[index + 1:]
                if other_class == class_id
            )
    print(split, "images", len(images), "labels", len(labels),
          "boxes", dict(class_counts), "empty", empty,
          "duplicate_boxes", duplicates, "near_duplicate_pairs", near_duplicates,
          "invalid_boxes", invalid)
