# AI-Assisted Image Annotation Platform

A web application that makes labelling images faster by letting computer-vision models propose the labels, so the
annotator only reviews and corrects them. It works for **any image domain and any user-defined class**. No label
set is hard-coded: class names that the pretrained **YOLO11** already knows (read from the model at runtime) are
detected with it, and any other name is detected with the open-vocabulary detector **YOLO-World**. When a class
can't be described in words (a tumour on an MRI, a signature on a scan, a defect on a part), **Find similar** uses
the user's own boxes as the prompt (**YOLOE** visual prompts). One labelled example is enough, and every further
labelled image improves it, without training. **SAM** turns a single click into a precise polygon. After a few
verified images, the detector can be **fine-tuned inside the app** on the user's own labels. Annotations are
exported as **COCO, YOLO, YOLO-seg or Pascal VOC**, together with the images.

**Insights** answers "is the AI good or bad on *my* images?" It scores every AI engine against the images the user
has verified (AP50, precision, recall, F1, recommended confidence threshold, time saved, a plain verdict, the
hardest images) and checks the dataset's health before export (class balance, box sizes, unreviewed suggestions).

**Demo video (6.5 min, no audio, captions explain each step):** [docs/demo_video.mp4](docs/demo_video.mp4)

| Auto-label: a busy scene, dozens of suggestions to review | Model trained in the app: rhinos found (91 %, 63 %) | "Also in this image": one click adds a class (+ bench) |
|---|---|---|
| ![](docs/images/editor_autolabel.jpg) | ![](docs/images/editor_own_model.jpg) | ![](docs/images/editor_hint.jpg) |

| Project page: "Your model is active" | Insights: model check (warns when the answers came from the AI) | Insights: dataset health and checks before export |
|---|---|---|
| ![](docs/images/project_trained.jpg) | ![](docs/images/insights_check.jpg) | ![](docs/images/insights_health.jpg) |

| Find similar: one example on another image → all players | Model check on scanned documents (CPU models) |
|---|---|
| ![](docs/images/editor_find_similar.png) | ![](docs/images/insights_model_check.png) |

## Key results

| Image domain (held-out images, no training) | Text prompt (YOLO-World) mAP50 | Find similar, 1 labelled image/class | 10 labelled images/class |
|---|---|---|---|
| Animals (African Wildlife) | 0.606 · *0.540* | 0.594 · *0.531* | 0.632 · *0.671* |
| Medical, MRI (Brain Tumor) | 0.000 · *0.000* | **0.599** · *0.634* | **0.709** · *0.691* |
| Documents (Signature) | 0.353 · *0.000* | **0.812** · *0.351* | **0.852** · *0.543* |
| Products (Medical Pills) | 0.832 · *0.731* | **0.849** · *0.788* | **0.868** · *0.796* |

GPU models (YOLOE-11L, YOLO-World v2-x; RTX A6000) · *CPU models (YOLOE-11s, YOLO-World v2-s)*; mean over 3 random
draws of the example images (± std in the report, §5.4).

| Fine-tuning in the app (African Wildlife test split, YOLO11x) | mAP50-95 | mAP50 |
|---|---|---|
| zero-shot: COCO detector / YOLO-World | 0.390 / 0.534 | 0.445 / 0.606 |
| fine-tuned on 10 labelled images | 0.677 | 0.790 |
| fine-tuned on 100 labelled images | 0.816 | 0.956 |
| fine-tuned on all 1,052 images | 0.857 | 0.971 |

Other results on an RTX A6000:
* **Effort, simulated:** YOLO11x suggestions save **48 %** of box-labelling time on COCO (1.93× faster).
* **Effort, measured (user study, 20 photos, one annotator):** AI-assisted labelling took **2.1 s instead of 8.8 s per
  object** (4.1× faster, 4.6× fewer clicks, p < 0.001; `eval/results/user_study/`).
* **Segmentation:** SAM 2.1-L reaches 85 % IoU in 3.7 clicks, against at least 8.4 polygon vertices by hand.
* **Detection:** YOLO11x reaches 0.538 mAP50-95 on COCO; YOLO-World reaches 0.288 on LVIS's 1,203 classes, where
  YOLO11x reaches 0.087.

Everything is in [`eval/results/summary.md`](eval/results/summary.md).

## Links

| | |
|---|---|
| Code | https://github.com/aryaapril/ai-vision-annotator |
| Demo video | [`docs/demo_video.mp4`](docs/demo_video.mp4) |
| Annotated dataset (export, COCO JSON + 20 images) | [`dataset/study_coco.zip`](https://github.com/aryaapril/ai-vision-annotator/raw/main/dataset/study_coco.zip) · [description](dataset/README.md) |
| Report | [`docs/report.md`](docs/report.md) (Word: `docs/report.docx`) |
| Models | No own model on Hugging Face: the app uses the public Ultralytics weights (YOLO11, YOLO-World v2, YOLOE-11, SAM 2.1), downloaded by `scripts/download_weights.py`; models trained in the app stay with the user's project |
| Evaluation results | [`eval/results/summary.md`](eval/results/summary.md) |

## Repository layout

| Path | Description |
|---|---|
| `app/main.py` | FastAPI application, serves the API and the frontend |
| `app/routers/` | REST endpoints: projects and export, images and annotations, AI, statistics |
| `app/ai/` | Model wrappers (detector, open-vocabulary detector, visual-prompt detector, SAM), model registry, class-name matching |
| `app/services/` | Detection engine routing, find-similar example collection, active-learning ranking, exporters (COCO / YOLO / VOC), background fine-tuning worker |
| `app/db.py`, `app/schemas.py` | SQLite schema (SQLAlchemy) and API models (Pydantic) |
| `frontend/` | Single-page app in plain JavaScript: canvas editor, review workflow, effort tracker |
| `eval/` | Reproducible evaluation: datasets, detection, segmentation, effort, fine-tuning, user study |
| `dataset/` | Exported dataset (deliverable 4): `study_coco.zip`, COCO JSON + images, labelled in this app |
| `eval/results/` | Evaluation outputs (tables, plots, failure cases) used in the report |
| `tests/` | pytest suite: API, exports, geometry and end-to-end tests with the real models |
| `scripts/download_weights.py` | Downloads the model weights (used by the Docker build) |
| `Dockerfile`, `docker-compose*.yml` | CPU image (default) and GPU override |

## Setup

**Docker (one command):**

```bash
docker compose up --build
```

Open http://localhost:8000. The first build downloads PyTorch (CPU), the dependencies and the model weights into
the image, so it needs an internet connection and takes a while; later starts reuse the image. Projects, images and
annotations persist in the Docker volume `annotator-data`. Stop with `Ctrl+C` (or `docker compose down`).

**With an NVIDIA GPU** (requires the NVIDIA Container Toolkit; uses the larger models):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

**On the SRH Data Lab (JupyterLab, GPU, no Docker needed):** open a Terminal in the repo folder:

```bash
python -m venv .venv && source .venv/bin/activate        # or: uv venv --python 3.12 .venv
pip install torch==2.15.0 torchvision==0.29.2            # CUDA build from PyPI
pip install -r requirements.txt
pip uninstall -y opencv-python && pip install opencv-python-headless==5.1.0.95   # servers without a display
python scripts/download_weights.py --set gpu
python -m pytest -q                                      # expect: all passed
```

The Data Lab has no Jupyter port proxy, so the browser cannot reach port 8000 directly. To use the UI on the GPU,
start the app with an access key and expose it through a Cloudflare quick tunnel (two terminals):

```bash
# terminal 1: the app, reachable only with the key
export ACCESS_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(16))"); echo "key: $ACCESS_KEY"
PRELOAD_MODELS=1 uvicorn app.main:app --host 127.0.0.1 --port 8000
# terminal 2: the tunnel (prints https://<random>.trycloudflare.com)
curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o ~/vault/cloudflared && chmod +x ~/vault/cloudflared
~/vault/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000
```

Open `https://<random>.trycloudflare.com/?key=<key>` once; the browser keeps the key. The link is public while the
tunnel runs (everyone else gets "Access denied"); stop both terminals when done. Evaluation runs need no UI:
see [eval/README.md](eval/README.md).

**Without Docker (any machine):**

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -r requirements.txt
uvicorn app.main:app                                     # http://localhost:8000
pytest                                                   # API, exports, geometry, real-model tests
```

**Accounts / API keys:** none. All models run locally.

Optional environment variables: `DEVICE` (`auto`/`cpu`/`cuda`), `DETECTOR_MODEL`, `OPEN_VOCAB_MODEL`,
`SEGMENTER_MODEL`, `VISUAL_PROMPT_MODEL` (default `auto`: large models on GPU, small ones on CPU),
`PRELOAD_MODELS`, `DATA_DIR`, `PORT`, `ACCESS_KEY` (when set, every request needs the key: open the app once
with `?key=<key>`, the browser keeps it in a cookie; use it whenever the app is reachable from outside, e.g.
through a tunnel).

## Run the prototype

1. **Create a project** and type any class names you need, e.g. `person, bicycle, traffic cone, graffiti`, or
   `tumor`, `signature`, `scratch`. Classes can be added, renamed and recoloured at any time.
2. **Upload** images (files or a `.zip`). EXIF orientation is applied, so labels match what is displayed.
3. **Annotate.** In *AI-assisted* mode each new image is auto-labelled when it opens. Suggestions appear dashed,
   with their confidence.
4. **Review:** `Tab` jumps to the next suggestion, `A` accepts, `Del` rejects, `1`–`9` change the class, and
   dragging the handles corrects a box. The confidence slider hides uncertain suggestions.
5. **Find similar:** accept (`A`) or draw (`B`) one box of a class, select it and press `G`. Every object that
   looks like it is suggested, using your accepted boxes on this image *and* on your other labelled images of that
   class. This works when the class name means nothing to a text model. Only accepted boxes are used as examples.
6. **"Also in this image":** objects the detector recognises that are not your classes appear as chips under the
   AI panel; one click adds the class and re-labels. Typing a new class re-labels the image too.
7. **Segment:** `S` opens the smart tool. Click an object (right-click excludes an area), then press `Enter`. `M`
   converts a selected box into a mask.
8. `Ctrl+Enter` marks the image done and opens the next one. Everything autosaves, and `Ctrl+Z` undoes.
9. **Fine-tune** (optional): with 8 or more images marked done (the editor's *Teaching the AI* panel counts them), *Start fine-tuning* on the project page trains
   YOLO11 on your labels. The project then uses that model automatically. Classes added after the fine-tuning
   still get suggestions from the pretrained models.
10. **Active learning** (optional): under *Labelling order*, choose *Most informative first* and press *Rank images
   now*. The images the model is least sure about are then offered first, and they are re-ranked after every
   fine-tuning.
11. **Insights** (project page → *Insights*): *Run check* scores the AI on your verified images and tells you
    whether to trust it, which classes are weak and where to set the confidence slider. *Dataset health* lists
    what to fix before exporting.
12. **Export** COCO / YOLO / YOLO-seg / VOC as a zip with the images.

The first time the editor opens, a short guided tour explains these steps (again any time: `?` → *Show the editor
tour*).

| Editor tool | Key | Purpose |
|---|---|---|
| Select | `V` | select, move, resize, edit polygon vertices |
| Box | `B` | draw a bounding box |
| Polygon | `P` | draw a polygon point by point |
| Smart segment | `S` | SAM: click / box prompt → polygon |
| Auto-label | `D` | run the detector on the current image |
| Find similar | `G` | YOLOE: your example boxes → all similar objects |

Press `?` in the app for all shortcuts. The interactive API documentation is at http://localhost:8000/docs.

## Reproduce

All numbers in the report come from `eval/`. Each script uses the same model classes as the app.

1. `python -m eval.run_all --profile full` downloads the datasets (COCO val2017 and LVIS v1 subsets, African
   Wildlife, Brain Tumor, Signature, Medical Pills) and runs every experiment. It takes about 2–3 h on DataLab (one A6000). Finished steps are skipped on
   re-runs.
2. The tables are compiled into `eval/results/summary.md`, and plots and failure cases into
   `eval/results/**/`.
3. User study: label your own photos alternating *Manual* and *AI-assisted* mode, download the session log from
   the project page, then run `python -m eval.analyze_user_study --csv <log>.csv`.

The report is `docs/report.md` (source) → `python scripts/build_report.py` → `docs/report.docx`.

`python -m eval.run_all --profile quick` is a 50-image CPU sanity check. Details and the study protocol are in
[eval/README.md](eval/README.md).

## Method summary

| Step | Choice |
|---|---|
| Architecture | Single container: FastAPI + SQLite backend; plain-JavaScript canvas frontend (no build step; hand-written SVG charts; light and dark theme). Models are loaded once per process and called from the API, not from separate scripts |
| User-defined labels | Each project has its own class list (add / rename / recolour at any time). No label set is hard-coded: a class is routed to YOLO11 only if its name matches one of the model's own class names (read from `model.names` at runtime, ignoring case, separators and a plural "s"); every other name goes to YOLO-World |
| Closed-set detection | YOLO11 pretrained on COCO (`yolo11x` on GPU, `yolo11s` on CPU), used for the user classes it already knows |
| Open-vocabulary detection | YOLO-World v2 (CLIP text encoder): the project's class names are the text prompts, so any nameable class can be pre-labelled without training |
| Find similar (visual prompts) | YOLOE (`yoloe-11l-seg` GPU / `yoloe-11s-seg` CPU). The user's verified boxes (current image + up to 8 other labelled images per class) are encoded into one prototype embedding per class (mean of per-image visual-prompt embeddings), which replaces the class embeddings for one forward pass. This covers classes that text can't describe and other image domains, with one example and no training. Only accepted boxes are used, so AI errors can't reinforce themselves |
| Engine routing | `auto`: the project's fine-tuned model if one exists, with classes it doesn't know (added later) falling back to the pretrained models; otherwise known classes → YOLO11 and all other classes → YOLO-World ("hybrid"). In hybrid projects YOLO-World sees all class names and arbitrates where its boxes overlap YOLO11's, so an unknown class (rhino) isn't suggested as YOLO11's nearest known class (elephant); measured in `eval/eval_routing.py` (+0.011 mAP50-95 over plain hybrid on African Wildlife; YOLO-World alone is 0.005 higher there, see report §5.1) |
| Segmentation | SAM 2.1-L (GPU) / MobileSAM (CPU) with click and box prompts. The image embedding is computed once per image (pre-computed when the image opens) and cached, so each click only runs the decoder |
| Single-click ambiguity | Among SAM's 3 candidates, the largest mask within 0.05 of the best score is chosen (whole object rather than a part); evaluated against plain argmax |
| Review workflow | Suggestions are stored as `pending` until a human accepts them; a confidence slider and `Tab` review order (most confident first); unreviewed suggestions are excluded from exports |
| Fine-tuning | Transfer learning of COCO-pretrained YOLO11 on the images marked done (deterministic 80/20 split) in a background thread; the best checkpoint is activated for the project |
| Small-data recipe | With Ultralytics' automatic learning rate (AdamW 1.25e-3), fine-tuning on 50 images destroyed the pretrained model within a few epochs (val mAP50-95 0.52 → 0.00, also with plain defaults). `train_hparams` uses AdamW with lr 5e-5 (best of 7 settings in `eval/finetune_recipe.py`: val mAP50-95 0.79, still 0.75 at the last epoch), a weight update after every batch, at least 300 updates and a warmup of at least 100 steps; the best validation epoch is kept |
| Few-shot rule | With fewer than 50 labelled images, the pretrained backbone (layers 0–9) is frozen and only neck and head are trained (fewer trainable weights, less overfitting) |
| Active learning | Uncertainty sampling: each unlabelled image is scored by the summed binary entropy of the current model's detection confidences (≥ 0.1); the most uncertain images are labelled first and re-ranked after each fine-tuning. Compared with random selection at 25 / 50 / 100 labelled images, with identical training: no measurable difference on this dataset (within ±0.01 mAP50-95) |
| Model check (in-app validation) | The images marked *done* are ground truth; the chosen engine labels them again and is scored (class-aware greedy matching at IoU ≥ 0.5; AP50 with all-point interpolation; P/R/F1 over thresholds 0.05–0.95; F1-optimal threshold recommended; effort with the simulation's per-action costs). No leakage: find similar is leave-one-out, and a fine-tuned model is scored only on done images it was not trained on (validation split + images done after training) |
| Dataset health | Class balance, box size relative to the image, objects per image, label provenance (hand vs. AI), warnings (imbalance ≥ 10×, classes with < 10 objects, unreviewed suggestions, boxes < 4 px, unlabelled images) |
| Export | COCO JSON (boxes + polygons), YOLO detect, YOLO segment, Pascal VOC, always zipped with the images |
| Effort logging | Per image visit: active time (idle > 30 s and hidden tabs excluded), clicks, keystrokes, created / edited / deleted objects, AI suggestions accepted / rejected, separately for *Manual* and *AI-assisted* mode |
| Evaluation | Detection mAP (pycocotools) on COCO val2017 and LVIS v1 (federated, rare / common / frequent); SAM mIoU and NoC@85/90 against a manual-polygon baseline; simulated annotator effort; fine-tuning recipe check and learning curve (random vs active selection); find similar vs text prompt on four image domains (animals, MRI, documents, products); user study with bootstrap CIs and a permutation test; failure cases rendered for each experiment |

## Models and references

| Role | Model | Reference |
|---|---|---|
| Closed-set detector | YOLO11 | Jocher & Qiu, *Ultralytics YOLO11*, 2024 |
| Open-vocabulary detector | YOLO-World v2 | Cheng et al., *YOLO-World: Real-Time Open-Vocabulary Object Detection*, CVPR 2024 |
| Visual-prompt detector (find similar) | YOLOE-11 seg | Wang et al., *YOLOE: Real-Time Seeing Anything*, ICCV 2025 |
| Text encoder | CLIP ViT-B/32 | Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021 |
| Segmentation | SAM 2.1 / MobileSAM | Ravi et al., *SAM 2*, 2024; Zhang et al., *Faster Segment Anything*, 2023; Kirillov et al., *Segment Anything*, ICCV 2023 |

Libraries: Ultralytics, PyTorch, FastAPI, SQLAlchemy, Pydantic, OpenCV, NumPy, Pillow, pycocotools, matplotlib.
Evaluation datasets: COCO 2017 (Lin et al., ECCV 2014), LVIS v1 (Gupta et al., CVPR 2019); African Wildlife,
Brain Tumor, Signature and Medical Pills (Ultralytics, AGPL-3.0). No existing annotation tool is used or wrapped. The editor, API, exporters and evaluation are
written for this project.

## Limitations

* Single-user design: no accounts or concurrent editing; SQLite and a single process suit one annotator.
* One SAM click can still return a part of an object in cluttered scenes. More clicks or a box prompt fix it.
* Fine-tuning on CPU is slow (minutes per epoch); a GPU is recommended for that feature.
* Open-vocabulary detection is weaker for rare and abstract class names (see APr in the results), and fails
  completely outside everyday photos (MRI: mAP50 0.0; signatures on documents: 0.0 with the small model, 0.35 with the large one). Find similar covers that case but
  needs at least one labelled example per class.
* Find similar compares appearance, not meaning: it confuses classes that look alike, and a single unusual
  example gives a narrow prototype. Labelling a few more varied images fixes this.

## License

[AGPL-3.0](LICENSE), as required by the Ultralytics library.
