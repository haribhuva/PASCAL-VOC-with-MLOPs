"""Stop bad data before it wastes training time."""

import json
import sys
from collections import Counter
from pathlib import Path

from app.utils.config import load_class_names, load_params

SPLITS = ("train", "val", "test")
REPORT = Path("reports/data.json")


def label_error(line: str, num_classes: int) -> str | None:
    """Return what is wrong with one label line, or None if it is fine."""
    parts = line.split()
    if len(parts) != 5:
        return f"expected 5 values, got {len(parts)}"
    try:
        class_id = int(parts[0])
        x, y, w, h = map(float, parts[1:])
    except ValueError:
        return "not a number"
    if not 0 <= class_id < num_classes:
        return f"unknown class {class_id}"
    # Labels have 6 decimals, so allow that much rounding at the edges
    if not (
        w > 0
        and h > 0
        and all(-1e-5 <= c - s / 2 and c + s / 2 <= 1 + 1e-5 for c, s in ((x, w), (y, h)))
    ):
        return "box is empty or outside the photo"
    return None


def check(data_dir: Path, names: list[str]) -> tuple[dict, list[str]]:
    report, errors = {}, []
    split_of: dict[str, str] = {}
    for split in SPLITS:
        images = {p.stem for p in (data_dir / "images" / split).glob("*.jpg")}
        labels = {p.stem: p for p in (data_dir / "labels" / split).glob("*.txt")}
        if not images:
            errors.append(f"{split}: no images")
        errors += [f"{split}/{i}: photo and label do not match" for i in images ^ labels.keys()]
        for image_id in images:
            if image_id in split_of:
                errors.append(f"{image_id}: in both {split_of[image_id]} and {split}")
            split_of[image_id] = split

        objects = Counter()
        for image_id, path in labels.items():
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if error := label_error(line, len(names)):
                    errors.append(f"{split}/{image_id} line {number}: {error}")
                else:
                    objects[names[int(line.split()[0])]] += 1
        errors += [f"{split}: no '{name}' objects" for name in names if not objects[name]]
        report[split] = {
            "images": len(images),
            "objects": objects.total(),
            "per_class": {name: objects[name] for name in names},
        }
    return report, errors


def main() -> None:
    report, errors = check(Path(load_params("prepare")["out_dir"]), load_class_names())
    if errors:
        print(*errors[:20], sep="\n")
        sys.exit(f"Data check failed: {len(errors)} problems")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print("Data check passed:", {split: report[split]["images"] for split in SPLITS})


if __name__ == "__main__":
    main()
