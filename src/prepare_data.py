"""Convert the Roboflow "Day and Night Traffic Sign" COCO export to YOLO format.

Only images that are actually present on disk are used. 15% of the train images are held out
as a validation split (fixed seed); the provided test split is kept untouched for final evaluation.
usage: python src/prepare_data.py --coco "path/to/Day and Night Traffic Sign.v3i.coco" --out data/yolo
"""
import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


def convert(coco_json: Path, img_dir: Path):
    j = json.loads(coco_json.read_text())
    anns = defaultdict(list)
    for a in j["annotations"]:
        anns[a["image_id"]].append(a)
    items = []
    for im in j["images"]:
        src = img_dir / im["file_name"]
        if not src.exists():
            continue
        W, H = im["width"], im["height"]
        lines = []
        for a in anns[im["id"]]:
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0:
                continue
            lines.append(f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        items.append((src, lines))
    return items


def write(items, out: Path, split: str):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    boxes = 0
    for src, lines in items:
        shutil.copy2(src, out / "images" / split / src.name)
        (out / "labels" / split / (src.stem + ".txt")).write_text("\n".join(lines))
        boxes += len(lines)
    return len(items), boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--out", default="data/yolo")
    args = ap.parse_args()
    coco, out = Path(args.coco), Path(args.out)
    train = convert(coco / "_annotations.coco_train.json", coco / "train")
    test = convert(coco / "_annotations.coco_test.json", coco / "test")
    random.Random(42).shuffle(train)
    n_val = int(0.15 * len(train))
    stats = {
        "train": write(train[n_val:], out, "train"),
        "val": write(train[:n_val], out, "val"),
        "test": write(test, out, "test"),
    }
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: traffic_sign\n")
    (out / "split_stats.json").write_text(json.dumps({k: {"images": v[0], "boxes": v[1]} for k, v in stats.items()}, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
