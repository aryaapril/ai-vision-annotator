# AI-Assisted Image Annotation Platform

A web application that makes labelling images faster by letting computer-vision models propose the labels, so the
annotator only reviews and corrects them. It works for **any image and any object class**: class names that COCO
knows are detected with **YOLO11**, any other name is detected with the open-vocabulary detector **YOLO-World**,
and **SAM** turns a single click into a precise polygon. After a few verified images, the detector can be
**fine-tuned inside the app** on the user's own labels. Annotations are exported as **COCO, YOLO, YOLO-seg or
Pascal VOC**, together with the images.

| Auto-labelling (YOLO11 + YOLO-World) | Click-to-segment (SAM) | Project page with effort statistics |
|---|---|---|
| ![](docs/images/editor_autolabel.png) | ![](docs/images/editor_sam.png) | ![](docs/images/dashboard.png) |

## Links

| | |
|---|---|
| Code | https://github.com/aryaapril/ai-vision-annotator |
| Demo video | *to be added* |
| Annotated dataset (export) | *to be added* |
| Evaluation results | [`eval/results/summary.md`](eval/results/summary.md) |

## Repository layout

| Path | Description |
|---|---|
| `app/main.py` | FastAPI application, serves the API and the frontend |
| `app/routers/` | REST endpoints: projects and export, images and annotations, AI, statistics |
| `app/ai/` | Model wrappers (detector, open-vocabulary detector, SAM), model registry, class-name mapping |
| `app/services/` | Detection engine routing, active-learning ranking, exporters (COCO / YOLO / VOC), background fine-tuning worker |
| `app/db.py`, `app/schemas.py` | SQLite schema (SQLAlchemy) and API models (Pydantic) |
| `frontend/` | Single-page app in plain JavaScript: canvas editor, review workflow, effort tracker |
| `eval/` | Reproducible evaluation: datasets, detection, segmentation, effort, fine-tuning, user study |
| `eval/results/` | Evaluation outputs (tables, plots, failure cases) used in the report |
| `tests/` | pytest suite: API, exports, geometry and end-to-end tests with the real models |
| `scripts/download_weights.py` | Downloads the model weights (used by the Docker build) |
| `Dockerfile`, `docker-compose*.yml` | CPU image (default) and GPU override |

## Setup

**Docker (one command):**

```bash
docker compose up --build
```

Open http://localhost:8000. The first build downloads PyTorch (CPU) and all model weights into the image, which
takes about 5–10 minutes. After that the app starts in seconds and runs offline. Projects, images and annotations
persist in the Docker volume `annotator-data`.

**With an NVIDIA GPU** (requires the NVIDIA Container Toolkit; uses the larger models):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

**Without Docker:**

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -r requirements.txt
uvicorn app.main:app                                     # http://localhost:8000
pytest                                                   # 26 tests
```

**Accounts / API keys:** none. All models run locally.

Optional environment variables: `DEVICE` (`auto`/`cpu`/`cuda`), `DETECTOR_MODEL`, `OPEN_VOCAB_MODEL`,
`SEGMENTER_MODEL` (default `auto`: large models on GPU, small ones on CPU), `PRELOAD_MODELS`, `DATA_DIR`, `PORT`.

## Run the prototype

1. **Create a project** and type the class names you need, e.g. `person, bicycle, traffic cone, graffiti`.
2. **Upload** images (files or a `.zip`). EXIF orientation is applied, so labels match what is displayed.
3. **Annotate.** In *AI-assisted* mode each new image is auto-labelled when it opens. Suggestions appear dashed,
   with their confidence.
4. **Review:** `Tab` jumps to the next suggestion, `A` accepts, `Del` rejects, `1`–`9` change the class, and
   dragging the handles corrects a box. The confidence slider hides uncertain suggestions.
5. **Segment:** `S` opens the smart tool. Click an object (right-click excludes an area), then press `Enter`. `M`
   converts a selected box into a mask.
6. `Ctrl+Enter` marks the image done and opens the next one. Everything autosaves, and `Ctrl+Z` undoes.
7. **Fine-tune** (optional): with 8 or more images marked done, *Start fine-tuning* on the project page trains
   YOLO11 on your labels. The project then uses that model automatically.
8. **Active learning** (optional): under *Labelling order*, choose *Most informative first* and press *Rank images
   now*. The images the model is least sure about are then offered first, and they are re-ranked after every
   fine-tuning.
9. **Export** COCO / YOLO / YOLO-seg / VOC as a zip with the images.

| Editor tool | Key | Purpose |
|---|---|---|
| Select | `V` | select, move, resize, edit polygon vertices |
| Box | `B` | draw a bounding box |
| Polygon | `P` | draw a polygon point by point |
| Smart segment | `S` | SAM: click / box prompt → polygon |
| Auto-label | `D` | run the detector on the current image |

Press `?` in the app for all shortcuts. The interactive API documentation is at http://localhost:8000/docs.

## Reproduce

All numbers in the report come from `eval/`. Each script uses the same model classes as the app.

1. `python -m eval.run_all --profile full` downloads the datasets (COCO val2017 and LVIS v1 subsets, African
   Wildlife) and runs every experiment. It takes about 2–3 h on DataLab (one A6000). Finished steps are skipped on
   re-runs.
2. The tables are compiled into `eval/results/summary.md`, and plots and failure cases into
   `eval/results/**/`.
3. User study: label your own photos alternating *Manual* and *AI-assisted* mode, download the session log from
   the project page, then run `python -m eval.analyze_user_study --csv <log>.csv`.

`python -m eval.run_all --profile quick` is a 50-image CPU sanity check. Details and the study protocol are in
[eval/README.md](eval/README.md).

## Method summary

| Step | Choice |
|---|---|
| Architecture | Single container: FastAPI + SQLite backend; plain-JavaScript canvas frontend (no build step). Models are loaded once per process and called from the API, not from separate scripts |
| Closed-set detection | YOLO11 pretrained on COCO (`yolo11x` on GPU, `yolo11s` on CPU) for class names that map to the 80 COCO classes, with synonyms (people → person, sofa → couch) |
| Open-vocabulary detection | YOLO-World v2 (CLIP text encoder): the project's class names are the text prompts, so any class can be pre-labelled without training |
| Engine routing | `auto`: a fine-tuned project model if one exists; otherwise COCO classes → YOLO11 and all other classes → YOLO-World, merged ("hybrid") |
| Segmentation | SAM 2.1-L (GPU) / MobileSAM (CPU) with click and box prompts. The image embedding is computed once per image (pre-computed when the image opens) and cached, so each click only runs the decoder |
| Single-click ambiguity | Among SAM's 3 candidates, the largest mask within 0.05 of the best score is chosen (whole object rather than a part); evaluated against plain argmax |
| Review workflow | Suggestions are stored as `pending` until a human accepts them; a confidence slider and `Tab` review order (most confident first); unreviewed suggestions are excluded from exports |
| Fine-tuning | Transfer learning of COCO-pretrained YOLO11 on the images marked done (deterministic 80/20 split) in a background thread; the best checkpoint is activated for the project |
| Few-shot rule | With fewer than 50 labelled images, the pretrained backbone (layers 0–9) is frozen and only neck and head are trained, which reduces overfitting; chosen by a freeze ablation (0 vs 10 layers) over 10–1,052 images |
| Active learning | Uncertainty sampling: each unlabelled image is scored by the summed binary entropy of the current model's detection confidences (≥ 0.1); the most uncertain images are labelled first and re-ranked after each fine-tuning. Evaluated against random selection at 10 / 25 / 50 / 100 labelled images |
| Export | COCO JSON (boxes + polygons), YOLO detect, YOLO segment, Pascal VOC, always zipped with the images |
| Effort logging | Per image visit: active time (idle > 30 s and hidden tabs excluded), clicks, keystrokes, created / edited / deleted objects, AI suggestions accepted / rejected, separately for *Manual* and *AI-assisted* mode |
| Evaluation | Detection mAP (pycocotools) on COCO val2017 and LVIS v1 (federated, rare / common / frequent); SAM mIoU and NoC@85/90 against a manual-polygon baseline; simulated annotator effort; fine-tuning learning curves (random vs active selection, frozen vs full backbone); user study with bootstrap CIs and a permutation test; failure cases rendered for each experiment |

## Models and references

| Role | Model | Reference |
|---|---|---|
| Closed-set detector | YOLO11 | Jocher & Qiu, *Ultralytics YOLO11*, 2024 |
| Open-vocabulary detector | YOLO-World v2 | Cheng et al., *YOLO-World: Real-Time Open-Vocabulary Object Detection*, CVPR 2024 |
| Text encoder | CLIP ViT-B/32 | Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021 |
| Segmentation | SAM 2.1 / MobileSAM | Ravi et al., *SAM 2*, 2024; Zhang et al., *Faster Segment Anything*, 2023; Kirillov et al., *Segment Anything*, ICCV 2023 |

Libraries: Ultralytics, PyTorch, FastAPI, SQLAlchemy, Pydantic, OpenCV, NumPy, Pillow, pycocotools, matplotlib.
Evaluation datasets: COCO 2017 (Lin et al., ECCV 2014), LVIS v1 (Gupta et al., CVPR 2019), African Wildlife
(Ultralytics). No existing annotation tool is used or wrapped. The editor, API, exporters and evaluation are
written for this project.

## Limitations

* Single-user design: no accounts or concurrent editing; SQLite and a single process suit one annotator.
* One SAM click can still return a part of an object in cluttered scenes. More clicks or a box prompt fix it.
* Fine-tuning on CPU is slow (minutes per epoch); a GPU is recommended for that feature.
* Open-vocabulary detection is weaker for rare and abstract class names (see APr in the results).

## License

[AGPL-3.0](LICENSE), as required by the Ultralytics library.
