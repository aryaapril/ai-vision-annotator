# Evaluation

All numbers in the report come from these scripts. Each one uses the **same model classes as the web app**
(`app/ai/*`), so the evaluation measures exactly what a user gets.

## One command

```bash
python -m eval.run_all --profile full     # GPU: what the report uses
python -m eval.run_all --profile quick    # CPU sanity check (50 images, small models)
python -m eval.run_all --summary-only     # rebuild eval/results/summary.md from existing results
```

`run_all` downloads the datasets into `eval/data/`, runs every experiment, skips the ones already finished
(`--force` recomputes them), and writes **`eval/results/summary.md`** with every table for the report.
`--skip lvis finetune …` leaves parts out.

| Profile | Images | Detectors | Segmenters | Fine-tuning | Time on an A6000 |
|---|---|---|---|---|---|
| quick | 50 | YOLO11 n/s, YOLO-World s | MobileSAM | 3 epochs; find similar k = 1, 5 | about 15–30 min (CPU), plus find similar |
| full | 500 | YOLO11 n/s/m/l/x, YOLO-World s/x | MobileSAM, SAM 2.1 t/b/l | recipe check (7 runs at k = 50); 50 epochs, k = 10…all, random vs active; find similar k = 1, 5, 10 × 3 draws | several hours (each step's time is logged in `summary.md`) |

Measured: the full find-similar step alone (`eval_similar.py`, 4 datasets × 9 runs) took 18 min on a laptop CPU.

## Experiments

### 1. Detection quality: `eval_detection.py`
COCO-standard mAP via `pycocotools` on **COCO val2017** (500 random images, seed 0, 80 classes). The detector was
trained on train2017, so val2017 is unseen data. The script also writes per-class AP, latency, and the 12 images
with the most errors at the app's default operating threshold (0.3), drawn as overlays (TP blue, FP red,
FN yellow) in `failures/`.

**LVIS v1 val** (500 images, 1,203 classes) measures the "annotate anything" claim. LVIS is *federated*: only some
categories are verified per image. Detections of unverified categories are ignored, and unmatched detections of
*not-exhaustively* labelled categories do not count as false positives. AP is reported separately for rare,
common and frequent classes.

### 2. Segmentation quality and clicks: `eval_segmentation.py`
For up to 1,000 COCO instances (area ≥ 32² px):
* **Box prompt → mask IoU.** This is what *Boxes → masks* and *auto-label with masks* do.
* **Simulated clicking** (standard protocol from interactive-segmentation papers). The first click goes to the
  interior point farthest from the boundary. Each further click goes to the centre of the largest error region:
  positive for a missed area, negative for a spurious one. Reported: mIoU after k clicks, **NoC@85/90** (clicks
  needed to reach 85 / 90 % IoU).
* **Manual baseline:** the fewest polygon vertices a perfect annotator needs for the same IoU. This is a lower
  bound on manual effort, so it is biased in favour of manual drawing.
* **Ablation:** first click with the app's whole-object heuristic vs SAM's plain argmax mask.

IoU is measured on the polygon the app stores and exports, not on the raw mask.

### 3. Effort saved, simulated: `simulate_effort.py`
A simulated annotator turns the suggestions into the ground truth with the cheapest edits: accept, adjust,
relabel, delete, or draw a missing object. It reports action counts (no assumptions needed) and time, using
per-action costs from the literature (documented in the script). The draw cost can be calibrated with the real
user study (`--sessions`). A sweep over the confidence threshold justifies the app's slider default.

### 4. Fine-tuning: `finetune_recipe.py` and `finetune_curve.py`
On **African Wildlife** (buffalo and rhino are not COCO classes).
* **Recipe check** (`finetune_recipe.py`, GPU). The same 50 random training images are trained 7 times, changing
  one setting per run: plain Ultralytics defaults; Ultralytics' automatic learning rate with a short or long
  warmup, or a frozen backbone; and fixed AdamW learning rates of 2e-4, 1e-4 and 5e-5 (the app's recipe).
  Selection is on the **val** split (per-epoch val mAP from `results.csv`). Writes
  `finetune/recipe/recipe_k50.json` and `.png`; finished settings are skipped on re-runs.
* **Learning curve** (`finetune_curve.py`). The COCO detector and YOLO-World as zero-shot baselines, against
  YOLO11 fine-tuned with the app's recipe and freezing rule on k = 10, 25, 50, 100 and all training images,
  reported on the unseen **test** split. Random selection is compared with active learning, using the app's own
  scoring function (`app/services/active_learning.py`). Both start from the same 10 random images. After each
  round, the model trained so far scores the remaining pool, and the most uncertain images are added until the
  next k is reached. Both strategies train identically.

Finished runs are stored in `curve.json` and skipped on re-runs (results from an older recipe are recomputed).
The script produces `learning_curve.png` and per-class AP.

### 5. Other image domains, find similar vs. text prompt: `eval_similar.py`
Tests the "any image domain, new classes" requirement on four held-out sets: **African Wildlife** (animals),
**brain-tumor** (MRI), **signature** (scanned documents) and **medical-pills** (product photos).
`python -m eval.datasets domains` downloads the last three (Ultralytics, AGPL-3.0).
* **Text prompt:** YOLO-World with the class name. This is what the app does for a class name it has no model
  for, and it needs zero labels.
* **Find similar:** the app's `VisualPromptDetector` (YOLOE). It uses the ground-truth boxes of *k* = 1, 5 and
  10 random **train** images per class as examples, and is evaluated on the unseen val/test split. There's no
  training at any point. Each *k* is repeated with 3 random draws (mean ± std).

It writes `summary.md`, `plot.png`, and per dataset `metrics.json` (every run, with the reference images used)
and `failures/` (k = 5) into `similar/` by default, or into the folder given with `--out`. The report uses both:
`similar_gpu/` (app's GPU models, YOLOE-11L + YOLO-World v2-x, RTX A6000; what `run_all --profile full` writes) and
`similar/` (app's CPU models, YOLOE-11s + YOLO-World v2-s, laptop CPU). On the Data Lab, first run
`python -m eval.datasets domains` to download the three extra domains.

### 6. Routing in a mixed project: `eval_routing.py`
African Wildlife mixes classes YOLO11 knows (elephant, zebra) with classes it does not (buffalo, rhino). On the
test split, three ways of combining the two detectors are compared with COCO mAP: plain hybrid routing (known
names → YOLO11, rest → YOLO-World), YOLO-World for all classes, and the app's arbitration
(`app/services/detection.py: arbitrate`), where YOLO-World sees all names and decides the class where its boxes
overlap YOLO11's. Raw detections are cached in `raw_detections.json`, so the variants are re-scored without re-running
the models.

### 7. User study, real effort: `analyze_user_study.py`
See the protocol below. The input is the CSV from the project page (*Download session log*) or the SQLite
database directly.

## User study protocol

1. Collect **at least 20 of your own photos** (more gives tighter confidence intervals), mixed everyday scenes
   (street, room, desk, food, campus …). These photos also become **deliverable 4** (exported dataset).
2. Create a project with about 6–10 classes that occur in them (include 2–3 that are *not* COCO classes, e.g.
   `traffic cone`, `plant pot`, `poster`). Enter your name in the *Annotator* field on the project page.
3. Shuffle the photos and split them into **blocks of 5**. Alternate the modes block by block (manual, assisted,
   manual, …) so practice effects affect both modes equally. Switch the mode with the toggle in the editor.
4. Label every object of the project classes. Work normally, and don't rush in one mode. Press `Ctrl+Enter` after
   each image.
5. Download the session log from the project page and run:
   ```bash
   python -m eval.analyze_user_study --csv sessions_project_<id>.csv
   python -m eval.simulate_effort ... --sessions sessions_project_<id>.csv   # calibrate the simulation
   ```

Active time only counts while the tab is visible and you interacted within the last 30 s, so breaks don't inflate
the numbers.
Counting is per image, the same in the app's Effort panel and in `analyze_user_study.py`
(`app/services/effort_log.py`): visits without a labelling action (only looking, or pressing Done) are ignored,
several visits to one image are added up, and an image worked on in both modes is left out. The panel shows the
manual vs. assisted result only from 5 images per mode.

## Running on the data lab (GPU)

```bash
git clone <your-repo-url> ai-vision-annotator && cd ai-vision-annotator

# Option A, Docker (if the NVIDIA container toolkit is available):
docker compose -f docker-compose.yml -f docker-compose.gpu.yml build
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm annotator \
    python -m eval.run_all --profile full

# Option B, plain Python (works on any GPU machine, no admin rights needed):
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.15.0 torchvision==0.29.2          # CUDA build from PyPI
uv pip install -r requirements.txt
# Servers without a display (error "libGL.so.1: cannot open shared object file"):
uv pip uninstall opencv-python && uv pip install --reinstall opencv-python-headless==5.1.0.95
python scripts/download_weights.py --set all
python -m pytest -q                    # expect: all passed
setsid nohup python -u -m eval.run_all --profile full > eval_full.log 2>&1 &   # start it ONCE
grep -E "^=== |^--- " eval_full.log    # progress: steps started / finished
```

Then copy back `eval/results/` (it's small: JSON, CSV, PNG; the large weights are git-ignored) and commit it.
