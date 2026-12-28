# PASCAL VOC Object Detection with MLOps

Find objects in photos: the model gets a photo and returns **what** is in it and **where**. It is a YOLO26 model fine-tuned on PASCAL VOC 2012 (20 classes), with versioned data, tracked experiments and an API.

> **Status:** the pipeline, API and Docker image work. The API serves the pretrained YOLO26n until the first trained model is released. Next: train on a GPU.

**Contents:** [Workflow](#workflow) · [Roadmap](#roadmap) · [Dataset](#dataset) · [Model plan](#model-plan) · [Evaluation](#evaluation) · [Features](#features) · [Setup](#setup) · [Run the API](#run-the-api) · [Train and release](#train-and-release) · [Track experiments and drift](#track-experiments-and-drift) · [Daily workflow](#daily-workflow) · [Structure](#project-structure) · [Known issues](#known-issues)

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
| 0 | Project setup | `dvc repro configs/dvc.yaml:validate` works | Done |
| 1 | Explore the data | Object counts per class match the dataset (15,774 in VOC train) | To do |
| 2 | Draw boxes | XML and YOLO boxes land in the same place | To do |
| 3 | Prepare | Train, val and test folders are created | Done |
| 4 | Compare boxes (IoU) | Same box gives 1.0, separate boxes give 0 | Done |
| 5 | Validate | A deliberately broken label is caught | Done |
| 6 | Train | A short CPU run works, then full GPU training | CPU run done, GPU to do |
| 7 | Evaluate | The fine-tuned model beats the baseline | To do |
| 8 | Export | ONNX and `.pt` scores are nearly equal | Done |
| 9 | Serve | The API returns correct boxes from Docker | Done |
| 10 | Automate | Tests run on every push | Written, runs after the first push |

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

### Baseline, before fine-tuning

All 571 val photos, measured through the same code and ONNX file that the API uses, on an Intel i5-9500T CPU:

| Model | mAP50 | mAP50-95 | Time per photo |
|---|---|---|---|
| YOLO26n | 0.806 | 0.642 | 23 ms |
| YOLO26m | 0.883 | 0.730 | 170 ms |

On 100 of these photos, YOLO26n scored 0.675 mAP50-95 both in PyTorch and as ONNX.

## Evaluation

- **Main score:** mAP50-95 on val.
- **Also recorded:** mAP50, AP per class, precision, recall and time per photo.
- **Test set:** used once, on the final model.

A new model replaces the current one only if:
1. mAP50-95 on val improves by at least 0.01.
2. No class loses more than 0.05 AP.
3. It takes less than 300 ms per photo.

`release` checks these rules on the ONNX file itself. The limits are in `configs/params.yaml`.

`difficult` objects are missing from the test labels, so finding one counts as a false alarm. Scores are therefore not directly comparable with official VOC results.

## Features

**First version**
- [x] `POST /predict`: upload a photo, get names, scores and boxes
- [x] `GET /health`: check that the service and model are ready
- [x] Clear errors for files that aren't images
- [x] Docker image without the training packages
- [x] MLflow record of every run, with its settings and scores

**Later**
- [x] Show the photo with the boxes drawn on it
- [ ] Video and webcam input
- [x] Web page for trying the model
- [x] Monitoring of speed, confidence and class counts, with drift checks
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

**Draw the model architectures.** This needs `yolo26n.pt`, `yolo26m.pt` and `yolo26x.pt` in `models/base/<name>/`:

```bash
uv run python -m app.utils.visulize_model    # saves runs/architecture.png
```

## Run the API

Docker needs a servable model. Create it once; this needs `models/base/yolo26n/yolo26n.pt` and the prepared data:

```bash
uv run python -m app.pipeline.release --base yolo26n
docker compose up -d --build
curl -F file=@photo.jpg "http://127.0.0.1:8000/predict?confidence=0.25"
```

**Web page:** <http://127.0.0.1:8000>. Drop in a photo to see the boxes, and switch between the models. An accuracy chart is ready but switched off: remove the comment around it in `app/web/index.html` to show it.

**Crowds and tiny objects:** turn on "Look closer" (`closer=true` in the API). It also searches 5 enlarged tiles per side. It takes 1 to 2 seconds with YOLO26n, and it is slightly less accurate on normal photos (0.791 instead of 0.824 mAP50 on 60 val photos), so it is off by default. These predictions are not used for drift checks.

Interactive API docs: <http://127.0.0.1:8000/docs>. Without Docker: `uv run uvicorn app.main:app`.

**While you change code:** `docker compose -f compose.yaml -f compose.dev.yaml up -d` restarts the server by itself when a file in `app/` changes. For HTML, CSS and JavaScript, reload the page.

**Which model runs?** The one chosen by the last upgrade. Before the first upgrade: the newest one in `models/trained/`, or the base model if there is none. The API checks every 30 seconds and swaps without a restart. If a new model can't be loaded, the previous one stays in use.

**Upgrade, or go back:**

```bash
uv run python -m app.pipeline.upgrade                 # list the models
uv run python -m app.pipeline.upgrade base-yolo26m    # use this one
```

Each model becomes a version of `pascal-voc-detector` in the MLflow model registry, and the alias `in-use` shows which one is running. `release` does this by itself for a model that passes the check.

| Setting | Default | Meaning |
|---|---|---|
| `BASE_MODEL` | `yolo26n` | Used until a trained model exists |
| `MODEL_VERSION` | – | Always use this trained version |
| `INFERENCE_CONCURRENCY` | 2 | Predictions at the same time |
| `INFERENCE_THREADS` | CPU cores ÷ concurrency | Threads per prediction |
| `MAX_UPLOAD_MB` | 10 | Largest photo file |
| `SAVE_TESTS` | true | Keep every tested photo with its result |

To change the last four in Docker, add them under `environment` in `compose.yaml`.

**Speed** with YOLO26n on the CPU above: about 31 ms per request, and about 40 photos per second with 8 clients.

## Train and release

`train` stops if there is no GPU, because full training on a CPU takes days.

- **On a PC with a GPU:** `uv run dvc repro configs/dvc.yaml` prepares, validates, trains and releases.
- **On Colab or Kaggle:** train there, download `best.pt`, then run `uv run python -m app.pipeline.release --weights path/to/best.pt`.

See the runs with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`. After a release, version it with `uv run dvc add models/trained`.

## Track experiments and drift

```bash
uv run python -m app.pipeline.track
git add . && git commit -m "Update experiments and drift" && git push
```

| Tool | Keeps |
|---|---|
| MLflow | Every experiment, including failed and rejected ones: settings, scores, charts, weights, Git commit, uncommitted changes and data version. Also every tested photo with its result, every model version, and a drift chart per model. |
| DVC | The prediction logs (`monitoring/history.dvc`) |
| GitHub | Tables to read anywhere: [`reports/experiments.csv`](reports/experiments.csv), and `reports/drift.csv` after the first drift check |

`train` and `release` log to MLflow by themselves. Open the charts with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`. To use a shared MLflow server, for example from Colab, set `MLFLOW_TRACKING_URI`.

**Tested photos:** the API saves every photo with its result in `monitoring/tests/`. `track` copies them to the MLflow experiment `pascal-voc-tests`, with the boxes drawn on. They stay on this PC: Git ignores them. Set `SAVE_TESTS=false` before other people use the API, or tell them that their photos are kept.

**How drift is found:** the API logs numbers about every prediction. Each group of 200 is compared with how the same model behaved on the val photos. `GET /drift` shows the last result, and drift is written to the API log as a warning.

| Compared | What a change can mean |
|---|---|
| `brightness`, `contrast` | Darker, brighter or washed-out photos |
| `objects`, `confidence` | Blur, noise, or things the model doesn't know |
| `classes` | People send different subjects |

The score is PSI: 0 means no change, and above 0.25 counts as drift. In a test, 12 groups of normal VOC photos stayed below 0.14, while dark, blurred, noisy or one-subject groups reached 0.43 or more. Change the limits with `DRIFT_WINDOW` and `DRIFT_LIMIT`.

Drift says the input or the answers **changed**, not that the answers are wrong. Look at recent photos and label some of them before retraining.

## Daily workflow

```bash
uv run dvc repro configs/dvc.yaml:validate   # rebuild and check the data
uv run ruff check . && uv run pytest
git add .
git commit -m "Describe the change"
git push                             # also runs dvc push
```

If the raw data changes, first run `uv run dvc add data/raw/VOC2012`.

| Git stores | DVC stores | Neither stores |
|---|---|---|
| Code, settings, `.dvc` files, `dvc.lock` | Raw and processed photos and labels, released models, prediction logs | `runs/`, `mlflow.db`, `*.pt`, `*.onnx`, `.env` |

## Project structure

```text
app/
  main.py       starts the API
  api/          /predict and /health
  core/         settings, errors, logging
  entity/       API response formats
  inference/    finds, loads, swaps and runs the ONNX model
  monitoring/   logs predictions and checks them for drift
  pipeline/     prepare, validate, train, evaluate, release, upgrade, track
  web/          the web page: plain HTML, CSS and JavaScript, no build step
  utils/        VOC labels, config files, architecture picture
configs/        data.yaml, params.yaml, dvc.yaml, dvc.lock
data/           raw and processed data, tracked by DVC
models/
  base/<name>/        pretrained <name>.pt, model.onnx, metadata.json, reference.jsonl
  trained/<version>/  best.pt, model.onnx, metadata.json, reference.jsonl
monitoring/     live/ (API logs), tests/ (tested photos), history/ (log snapshots in DVC)
reports/        data check, release results, experiment and drift tables
tests/          unit tests
Dockerfile, compose.yaml, compose.dev.yaml, .github/workflows/ci.yml
```

## Known issues

- [ ] **No fine-tuned model yet.** Full training needs a GPU.
- [ ] **DVC storage is on one PC.** Add online storage before GPU training.
- [ ] **The API has no login**, so `compose.yaml` only opens it to this PC. Put it behind a login or gateway before exposing it.

## License

The code in this repository is under the [LICENSE](LICENSE) file. Ultralytics YOLO, including models trained with it, is [AGPL-3.0 by default](https://www.ultralytics.com/licensing); closed commercial use needs a separate license from Ultralytics.
