import xml.etree.ElementTree as ET
from pathlib import Path


def read_split(path: Path) -> list[str]:
    return [line.split()[0] for line in path.read_text().splitlines() if line.strip()]


def voc_box_to_yolo(box, width, height):
    """VOC pixel box (1-based, inclusive) -> YOLO box (centre x, centre y, w, h), 0-1."""
    xmin, ymin, xmax, ymax = box
    xmin, ymin = xmin - 1, ymin - 1
    if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
        raise ValueError(f"Invalid box {box} for {width}x{height} image")
    return (
        (xmin + xmax) / 2 / width,
        (ymin + ymax) / 2 / height,
        (xmax - xmin) / width,
        (ymax - ymin) / height,
    )


def xml_to_yolo_lines(xml_path: Path, names: list[str]) -> list[str]:
    """Convert one annotation file, leaving out objects marked 'difficult'."""
    root = ET.parse(xml_path).getroot()
    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))
    lines = []
    for obj in root.findall("object"):
        if obj.findtext("difficult") == "1":
            continue
        class_id = names.index(obj.findtext("name"))  # unknown class -> error
        box = [float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
        values = voc_box_to_yolo(box, width, height)
        lines.append(f"{class_id} " + " ".join(f"{v:.6f}" for v in values))
    return lines
