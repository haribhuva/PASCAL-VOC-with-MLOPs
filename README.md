# PASCAL VOC Object Detection with MLOps

Find objects in photos: the model gets a photo and returns **what** is in it and **where**. It is a YOLO26 model fine-tuned on PASCAL VOC 2012 (20 classes), with versioned data, tracked experiments and an API.

> **Status:** the data is ready and the baseline is measured. Next: fix the pipeline paths, then validate the data and train.

**Contents:** [Workflow](#workflow) · [Roadmap](#roadmap) · [Dataset](#dataset) · [Model plan](#model-plan) · [Evaluation](#evaluation) · [Features](#features) · [Setup](#setup) · [Daily workflow](#daily-workflow) · [Structure](#project-structure) · [Known issues](#known-issues)

## Workflow

```mermaid
flowchart TD
    A[VOC 2012 data, tracked by DVC] --> B[prepare: XML to YOLO labels, split]
    B --> C[validate: check labels and splits]
    C --> D[train: fine-tune YOLO26 on a GPU]
    D --> E[evaluate: mAP, per-class AP, speed]
    E --> F{Better than the current model?}
    F -- No --> G[Keep the current model]
    F -- Yes --> H[export to ONNX]
    H --> I[FastAPI in Docker]
    I --> J[monitor speed and predictions]
    D -. settings and scores .-> K[(MLflow)]
    E -. scores .-> K
```

| Tool | Job |
|---|---|
| PyTorch + Ultralytics | Train the model |
| OpenCV | Read photos, draw boxes |
| DVC | Version the data and run the pipeline |
| MLflow | Record settings and scores |
| ONNX Runtime | Fast predictions on a CPU |
| FastAPI + Docker | Serve the model |
| GitHub Actions | Run the tests on every push |

## Roadmap

| # | Step | Done when | Status |
|---|---|---|---|
| 0 | Project setup | `dvc repro` works from `configs/` | In progress |
| 1 | Explore the data | Object counts per class match the dataset (15,774 in VOC train) | To do |
| 2 | Draw boxes | XML and YOLO boxes land in the same place | To do |
| 3 | Prepare | Train, val and test folders are created | Done |
| 4 | Compare boxes (IoU) | Same box gives 1.0, separate boxes give 0 | To do |
| 5 | Validate | A deliberately broken label is caught | To do |
| 6 | Train | A short CPU run works, then full GPU training | To do |
| 7 | Evaluate | The fine-tuned model beats the baseline | To do |
| 8 | Export | ONNX and `.pt` scores are nearly equal | To do |
| 9 | Serve | The API returns correct boxes from Docker | To do |
| 10 | Automate | Tests run on every push | To do |

## Dataset

[PASCAL VOC 2012 on Kaggle](https://www.kaggle.com/datasets/gopalbhattrai/pascal-voc-2012-dataset)

| Folder or file | Contains | Used? |
|---|---|---|
| `JPEGImages/*.jpg` | Photos, the only input to the model | Yes |
| `Annotations/*.xml` | Correct names and boxes | Yes |
| `ImageSets/Main/train.txt`, `val.txt` | Which photos belong to which split | Yes |
| `SegmentationClass`, `SegmentationObject` | Pixel masks | No, for segmentation |
| Other `ImageSets` files | Lists for other tasks | No |

`prepare` leaves out objects marked `difficult` and converts each box to YOLO format: `class x_center y_center width height`, as fractions of the photo size.

| Split | Photos | Objects | Source | Used for |
|---|---|---|---|---|
| train | 5,146 | 12,207 | 90% of VOC train | Learning |
| val | 571 | 1,402 | 10% of VOC train | Comparing models |
| test | 5,823 | 13,841 | VOC val | One final score |

**Watch out for:**
- **Class imbalance:** VOC train has 5,019 `person` objects but only 317 `bus`.
- **Different class numbers:** `0` is `person` in COCO but `aeroplane` here. Compare models that aren't fine-tuned by class **name**.

## Model plan

Start from COCO weights, because COCO already covers all 20 VOC classes. Change one thing per run.

| Run | Model | Frozen blocks | Question |
|---|---|---|---|
| 0 | YOLO26n, not fine-tuned | – | What is the baseline? |
| 1 | YOLO26n | 0–10 (`freeze=11`) | Does fine-tuning help? |
| 2 | YOLO26n | None | Does training everything help more? |
| 3 | YOLO26m | Best of runs 1 and 2 | Is a bigger model worth the extra time? |

Use Ultralytics' default augmentation first (flips, colour, scale, mosaic). It applies to training photos only.

### Early results, before fine-tuning

A quick check on 100 val photos (213 objects, 18 of the 20 classes), on an Intel i5-9500T CPU:

| Model | mAP50 | mAP50-95 | Time per photo |
|---|---|---|---|
| YOLO26n | 0.838 | 0.675 | 0.13 s |
| YOLO26m | 0.921 | 0.752 | 0.66 s |
| YOLO26x | 0.907 | 0.784 | 1.80 s |

The sample is small, so run 0 will measure the baseline again on all 571 val photos.

## Evaluation

- **Main score:** mAP50-95 on val.
- **Also recorded:** mAP50, AP per class, precision, recall and time per photo.
- **Test set:** used once, on the final model.

A new model replaces the current one only if:
1. mAP50-95 on val improves by at least 0.01.
2. No class loses more than 0.05 AP.
3. It takes less than 0.3 s per photo on the CPU above.
4. Its ONNX version scores nearly the same as the `.pt`.

`difficult` objects are missing from the test labels, so finding one counts as a false alarm. Scores are therefore not directly comparable with official VOC results.

## Features

**First version**
- [ ] `POST /predict`: upload a photo, get names, scores and boxes
- [ ] `GET /health`: check that the service and model are ready
- [ ] Clear errors for files that aren't images
- [ ] Docker image without the training packages
- [ ] MLflow record of every run, with its settings and data version

**Later**
- [ ] Return the photo with the boxes drawn on it
- [ ] Video and webcam input
- [ ] Simple web page for trying the model
- [ ] Monitoring of speed, confidence and class counts
- [ ] Retraining when the incoming photos change

## Setup

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/) and Git.

```bash
git clone https://github.com/haribhuva/PASCAL-VOC-with-MLOPs.git
cd PASCAL-VOC-with-MLOPs
uv sync
uv run dvc install        # connects DVC to Git; run once per clone
uv run python -m pytest
```

**Get the data:** DVC storage is currently a folder on the main development PC, so `dvc pull` doesn't work anywhere else yet. Until online storage is added, download the dataset from Kaggle and copy its inner `VOC2012_train_val` folder to `data/raw/VOC2012`.

**Try a model on one photo.** The weights download automatically:

```bash
uv run yolo predict model=models/yolo26n.pt source=path/to/photo.jpg
```

**Draw the model architectures.** This needs `yolo26n.pt`, `yolo26m.pt` and `yolo26x.pt` in `models/`:

```bash
uv run python -m app.utils.visulize_model    # saves runs/architecture.png
```

## Daily workflow

```bash
uv run dvc repro configs/dvc.yaml    # rebuild what changed (see Known issues)
git add .
git commit -m "Describe the change"
git push                             # also runs dvc push
```

If the raw data changes, first run `uv run dvc add data/raw/VOC2012`.

| Git stores | DVC stores | Neither stores |
|---|---|---|
| Code, settings, `.dvc` files, `dvc.lock` | Raw and processed photos and labels | `runs/`, `mlflow.db`, `*.pt`, `*.onnx`, `.env` |

## Project structure

```text
app/
  api/          API routes (planned)
  core/         constants, logging, errors (planned)
  entity/       typed settings and API schemas (planned)
  inference/    ONNX predictor (planned)
  pipeline/     prepare.py; validate, train, evaluate and export are planned
  utils/        voc.py (labels), visulize_model.py (architecture picture)
configs/        data.yaml, params.yaml, dvc.yaml
data/           raw and processed data, tracked by DVC
models/         model weights, not in Git
tests/          unit tests
```

## Known issues

- [ ] **The pipeline doesn't run from `configs/` yet.** `configs/dvc.yaml` needs `wdir: ..` and must list its settings under `configs/params.yaml`. `prepare.py` must read `configs/params.yaml`.
- [ ] **The root `dvc.lock` is out of date.** Delete it once `configs/dvc.lock` exists.
- [ ] **DVC storage is on one PC.** Add online storage before GPU training.
- [ ] **`[project.scripts]` in `pyproject.toml` points to a missing module.** Remove it.

## License

The code in this repository is under the [LICENSE](LICENSE) file. Ultralytics YOLO, including models trained with it, is [AGPL-3.0 by default](https://www.ultralytics.com/licensing); closed commercial use needs a separate license from Ultralytics.
