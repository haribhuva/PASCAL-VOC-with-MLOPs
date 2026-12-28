import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from app.utils.config import load_class_names, load_params
from app.utils.voc import read_split, xml_to_yolo_lines


def convert(image_id: str, raw: Path, out: Path, split: str, names: list[str]) -> int:
    """Write one photo and its label. Returns the number of objects."""
    lines = xml_to_yolo_lines(raw / "Annotations" / f"{image_id}.xml", names)
    # Only 'difficult' objects: not a true background image, so don't train on it
    if not lines and split != "test":
        return 0
    photo = f"{image_id}.jpg"
    shutil.copyfile(raw / "JPEGImages" / photo, out / "images" / split / photo)
    (out / "labels" / split / f"{image_id}.txt").write_text("\n".join(lines))
    return len(lines)


def main() -> None:
    params = load_params("prepare")
    names = load_class_names()
    raw, out = Path(params["raw_dir"]), Path(params["out_dir"])

    ids = sorted(read_split(raw / "ImageSets/Main/train.txt"))
    random.Random(params["seed"]).shuffle(ids)
    n_val = int(len(ids) * params["val_fraction"])
    splits = {
        "val": ids[:n_val],
        "train": ids[n_val:],
        "test": read_split(raw / "ImageSets/Main/val.txt"),  # official val = our test
    }

    # Start empty: a photo left over from an older split could end up in both train and val
    shutil.rmtree(out, ignore_errors=True)
    for split, split_ids in splits.items():
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True)
        with ThreadPoolExecutor() as pool:
            job = partial(convert, raw=raw, out=out, split=split, names=names)
            counts = list(pool.map(job, split_ids))
        print(f"{split}: {len(counts)} photos, {sum(counts)} objects, {counts.count(0)} empty")


if __name__ == "__main__":
    main()
