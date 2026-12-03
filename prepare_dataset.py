"""Audit and split the four supplied image folders for classification."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError


CLASSES = {
    "Fresh_Alpukat": "alpukat_segar",
    "Rotten_Alpukat": "alpukat_busuk",
    "Fresh_Papaya": "pepaya_segar",
    "Rotten_Papaya": "pepaya_busuk",
}
SPLITS = ("train", "val", "test")


def prepare(root: Path, output: Path, seed: int = 42) -> dict:
    root, output = root.resolve(), output.resolve()
    if output == root or root in output.parents and any(output.glob("*.jpg")):
        raise ValueError("Output harus folder terpisah dari gambar sumber")
    grouped: dict[str, list[Path]] = {name: [] for name in CLASSES.values()}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder == output:
            continue
        match = next((name for prefix, name in CLASSES.items() if folder.name.startswith(prefix)), None)
        if match:
            grouped[match].extend(sorted(folder.rglob("*.jpg")))

    if any(not paths for paths in grouped.values()):
        raise ValueError("Keempat folder kelas harus berisi gambar JPG")

    valid: dict[str, list[Path]] = {name: [] for name in grouped}
    hashes: dict[str, tuple[str, Path]] = {}
    invalid, duplicate, conflict = [], [], []
    for label, paths in grouped.items():
        for path in paths:
            try:
                with Image.open(path) as image:
                    image.verify()
            except (OSError, UnidentifiedImageError) as exc:
                invalid.append({"file": str(path), "error": str(exc)})
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes:
                first_label, first_path = hashes[digest]
                record = {"file": str(path), "same_as": str(first_path)}
                (conflict if first_label != label else duplicate).append(record)
                continue
            hashes[digest] = (label, path)
            valid[label].append(path)
    if conflict:
        raise ValueError(f"Ada {len(conflict)} gambar identik di kelas berbeda: {conflict[:3]}")

    if output.exists():
        shutil.rmtree(output)
    counts = {}
    rng = random.Random(seed)
    for label, paths in valid.items():
        rng.shuffle(paths)
        n = len(paths)
        n_train, n_val = round(n * 0.7), round(n * 0.15)
        chunks = (paths[:n_train], paths[n_train:n_train + n_val], paths[n_train + n_val:])
        counts[label] = {}
        for split, chunk in zip(SPLITS, chunks):
            target = output / split / label
            target.mkdir(parents=True, exist_ok=True)
            for path in chunk:
                shutil.copy2(path, target / path.name)
            counts[label][split] = len(chunk)
    report = {
        "source_count": {label: len(paths) for label, paths in grouped.items()},
        "unique_count": {label: len(paths) for label, paths in valid.items()},
        "split_count": counts,
        "invalid": invalid,
        "duplicate": duplicate,
        "conflict": conflict,
        "seed": seed,
    }
    (output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data_split")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = prepare(args.root, args.output, args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))
