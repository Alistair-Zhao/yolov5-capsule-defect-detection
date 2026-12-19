"""Inspect the bundled YOLOv5 dataset without changing any image or label."""
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["good", "crack", "squeeze", "scratch", "faulty_imprint"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_box(row, where):
    parts = row.split()
    require(len(parts) == 5, f"{where}: expected class x y w h")
    require(parts[0] in {"0", "1", "2", "3", "4"}, f"{where}: unknown class")
    try:
        cx, cy, w, h = map(float, parts[1:])
    except ValueError as error:
        raise ValueError(f"{where}: non-numeric box") from error
    for center, size in ((cx, w), (cy, h)):
        require(0 < size <= 1 and size / 2 - 1e-6 <= center <= 1 - size / 2 + 1e-6,
                f"{where}: invalid box size or boundary")
    return int(parts[0]), cx, cy, w, h


def check_split(split, expected, manifest):
    images = ROOT / "data/images" / split
    labels = ROOT / "data/labels" / split
    require((labels / "classes.txt").read_text().splitlines() == NAMES, f"{split}: classes.txt")
    files = sorted(images.glob("*.png"))
    require(len(files) == expected, f"{split}: expected {expected} PNGs, got {len(files)}")
    require({p.stem for p in files} == {p.stem for p in labels.glob("*.txt") if p.name != "classes.txt"},
            f"{split}: mismatch between image and label filenames")
    counts, empty, seen = Counter(), [], {}
    for image in files:
        with Image.open(image) as im:
            im.verify()
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        require(digest == manifest.get(image.name), f"{image.name}: unexpected image")
        require(digest not in seen, f"{image.name}: duplicate image in {split}")
        label = labels / (image.stem + ".txt")
        boxes = [parse_box(line, f"{split}/{label.name}:{i}")
                 for i, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1)
                 if line.strip()]
        require(len(set(boxes)) == len(boxes), f"{label.name}: duplicate box")
        if not boxes:
            empty.append(image.stem)
        counts.update(box[0] for box in boxes)
        seen[digest] = sorted(boxes)
    print(f"{split}: {len(files)} images, {sum(counts.values())} boxes, empty={empty}")
    print("  " + "  ".join(f"{name}={counts[i]}" for i, name in enumerate(NAMES)))
    return seen


def main():
    cfg = yaml.safe_load((ROOT / "data/custom_data.yaml").read_text(encoding="utf-8"))
    require(cfg["names"] == NAMES and cfg["nc"] == len(NAMES), "YAML class order or count")
    require((ROOT / "data/classes.txt").read_text().splitlines() == NAMES, "data/classes.txt")
    for split in ("train", "val"):
        require(cfg[split] == f"data/images/{split}", f"Unexpected {split} path")
    with (ROOT / "reports/manifest.csv").open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    manifest = {row["file"]: row["sha256"] for row in rows if row["split"] == "train-overlap"}
    require(len(rows) == len({r["sha256"] for r in rows}) == 351 and len(manifest) == 25,
            "Unexpected dataset manifest")
    train = check_split("train", 25, manifest)
    val = check_split("val", 8, manifest)
    overlap = train.keys() & val.keys()
    require(all(train[k] == val[k] for k in overlap), "Conflicting train/val annotations")
    print(f"WARNING: {len(overlap)}/{len(val)} validation images also occur in train.")
    print("Use this split for reproduction only. Do not infer test accuracy from it.")
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        for row in rows:
            path = folder / row["split"] / row["file"]
            require(hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], f"{path}: SHA256")
        print("Datasets-AM: verified 351 files (326 test + 25 train-overlap)")


if __name__ == "__main__":
    main()
