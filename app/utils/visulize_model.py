from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

MODELS = ["yolo26n", "yolo26m", "yolo26x"]
OUTPUT = Path("runs/architecture.png")
COLORS = {
    "Conv": "#9ecae1",
    "C3k2": "#a1d99b",
    "SPPF": "#fdd0a2",
    "C2PSA": "#fdae6b",
    "Upsample": "#dadaeb",
    "Concat": "#d9d9d9",
    "Detect": "#fc9272",
}


def read_blocks(weights: str) -> list[dict]:
    """Run one empty image through the model and record every block."""
    net = YOLO(weights).model.eval()
    shapes = {}

    def save_shape(block, inputs, output):
        if isinstance(output, torch.Tensor):
            shapes[block.i] = tuple(output.shape[1:])

    hooks = [block.register_forward_hook(save_shape) for block in net.model]
    with torch.no_grad():
        net(torch.zeros(1, 3, 640, 640))
    for hook in hooks:
        hook.remove()

    blocks = []
    for block in net.model:
        sources = block.f if isinstance(block.f, list) else [block.f]
        blocks.append(
            {
                "id": block.i,
                "name": type(block).__name__,
                "shape": shapes.get(block.i),
                "params": sum(p.numel() for p in block.parameters()),
                "sources": [block.i - 1 if s == -1 else s for s in sources],
            }
        )
    return blocks


def draw(ax, title: str, blocks: list[dict]) -> None:
    for b in blocks:
        y = -b["id"]
        size = "x".join(map(str, b["shape"])) if b["shape"] else "classes + boxes"
        ax.text(
            0,
            y,
            f"{b['id']}  {b['name']}\n{size}  |  {b['params']:,} params",
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.35", "fc": COLORS.get(b["name"], "white"), "ec": "#555"},
        )
        for source in b["sources"]:
            if source < 0:
                continue  # block 0 reads the photo itself
            if source == b["id"] - 1:  # normal connection
                ax.annotate("", (0, y + 0.3), (0, -source - 0.3), arrowprops={"arrowstyle": "->"})
            else:  # skip connection
                ax.annotate(
                    "",
                    (0.62, y),
                    (0.62, -source),
                    arrowprops={
                        "arrowstyle": "->",
                        "color": "#d62728",
                        "connectionstyle": "arc3,rad=-0.35",
                    },
                )
    ax.axhline(-10.5, color="blue", linestyle="--", linewidth=1)
    ax.text(-1.15, -10.45, "backbone (above)", color="blue", fontsize=8, va="bottom")
    total = sum(b["params"] for b in blocks)
    ax.set_title(f"{title}: {total / 1e6:.1f}M parameters", fontsize=13)
    ax.set_xlim(-1.2, 1.9)
    ax.set_ylim(-len(blocks) + 0.3, 0.7)
    ax.axis("off")


def main() -> None:
    fig, axes = plt.subplots(1, len(MODELS), figsize=(6 * len(MODELS), 20))
    for ax, name in zip(axes, MODELS, strict=True):
        draw(ax, name, read_blocks(f"models/base/{name}/{name}.pt"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=110)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
