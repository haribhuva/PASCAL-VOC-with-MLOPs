import random
import shutil
from pathlib import Path

import yaml

from app.utils.voc import read_split, xml_to_yolo_lines


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text())["prepare"]
    names = yaml.safe_load(Path("configs/data.yaml").read_text())["names"]
    raw, out = Path(params["raw_dir"]), Path(params["out_dir"])

    ids = sorted(read_split(raw / "ImageSets/Main/train.txt"))
    random.Random(params["seed"]).shuffle(ids)
    n_val = int(len(ids) * params["val_fraction"])
    splits = {
        "val": ids[:n_val],
        "train": ids[n_val:],
        "test": read_split(raw / "ImageSets/Main/val.txt"),  # official val = our test
    }

    for split, split_ids in splits.items():
        image_dir, label_dir = out / "images" / split, out / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        images = objects = skipped = 0
        for image_id in split_ids:
            lines = xml_to_yolo_lines(raw / "Annotations" / f"{image_id}.xml", names)
            # Only 'difficult' objects: not a true background image, so don't train on it
            if not lines and split != "test":
                skipped += 1
                continue
            shutil.copy2(raw / "JPEGImages" / f"{image_id}.jpg", image_dir)
            (label_dir / f"{image_id}.txt").write_text("\n".join(lines))
            images += 1
            objects += len(lines)
        print(f"{split}: {images} images, {objects} objects, {skipped} skipped")


if __name__ == "__main__":
    main()
