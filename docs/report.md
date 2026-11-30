# AI-Assisted Image Annotation Platform

**Module:** AI Vision (m_ADSA_028-HD), SRH University Heidelberg · **Examiner:** Prof. Dr.-Ing. Binh Vu
**Author:** Arya Deepak Shinde · **Code:** https://github.com/aryaapril/ai-vision-annotator · **Date:** 30 November 2026

> Every number in this report is produced by a script in `eval/` (full GPU run on an NVIDIA RTX A6000 unless stated
> otherwise; collected in `eval/results/summary.md`); the command is given next to each table.

---

## 1. Problem and target users

Supervised computer vision needs labelled images, and labelling is the bottleneck: drawing one bounding box takes
about 7 s even with an optimised interface (Papadopoulos et al., 2017), and a polygon takes several times longer.
A dataset of a few thousand images with several objects each costs days of manual work, so labelling effort, not
model training, decides whether many vision projects happen at all.

**Target users** are people who need a *custom* labelled dataset and have no labelling team:

* students and researchers building a dataset for a thesis or a paper (street scenes, wildlife, lab images);
* domain experts such as physicians, biologists or quality engineers, who know *what* to label but whose classes
  (a tumour, a cell type, a surface defect) are not in any public model;
* small companies preparing training data for one product (packages, documents, parts on a conveyor).

What these users share: their **image domain and label set are unknown in advance**, they label alone, and they
need a standard export to train their own model. The platform therefore makes three promises:

1. **Any image, any label set.** Users create projects with their own classes. Nothing about the domain or the
   labels is built into the code.
2. **The AI proposes and the human decides.** Models pre-label; the user only verifies and corrects. Unverified
   suggestions are excluded from the export (unless the user explicitly ticks *include unreviewed AI suggestions*).
3. **It gets better with use.** Every verified image makes the assistance better, from the first labelled
   example (find similar) to a project-specific fine-tuned detector.

### 1.1 Existing tools and what this project takes from them

Platforms such as **Roboflow Annotate**, **CVAT** and **Label Studio** show what users of a general-purpose
annotation tool expect: projects with their own classes, model-assisted pre-labelling ("Label Assist"),
SAM-based "smart polygons", dataset health statistics, model evaluation and standard exports. I studied these
*ideas*, but **no existing tool is used, forked or wrapped**. The exam rules forbid it, and the point of this
project is to build the pipeline myself. Each idea is re-implemented here and, where possible, taken further:

* pre-labelling routes every user class to the model that can handle it, with no hard-coded labels (§4.1);
* *find similar* learns a class prototype from all verified boxes of the project, not only from one image (§4.2);
* the *model check* scores the AI on the user's own verified images without leakage and turns the scores into
  advice (which threshold to use, which classes are weak), not just a number (§4.6).

## 2. Features and why each helps the user

| Feature | Problem it solves for the user | Section |
|---|---|---|
| Projects with user-defined classes; upload of images or a `.zip` (EXIF orientation applied) | Any domain and label set; labels appear exactly where the image is displayed | 3 |
| Canvas editor: boxes, polygons, vertex editing, zoom/pan, undo/redo, autosave, keyboard shortcuts for every action | Manual correction must be fast, because the AI is never perfect | 3 |
| **Auto-label** (`D`): closed-set YOLO11 for classes it knows, YOLO-World for any other class name; where they overlap, YOLO-World (which saw every class name) decides the class | Most objects are proposed before the user touches the image; the user only reviews | 4.1, 5.1 |
| **"Also in this image" hints**: objects YOLO11 recognises that are not project classes are offered as one-click chips (adds the class and re-labels) | An image never stays silently empty; the label set grows with what is actually in the data | 4.1 |
| **Find similar** (`G`): one example box → all similar objects, learnt from all verified boxes of the project | Classes that can't be named in words (medical findings, signatures, defects) still get suggestions | 4.2, 5.4 |
| **Smart segment** (`S`, SAM): a click or a box becomes a polygon; *Boxes → masks* converts all boxes | Polygons cost a few clicks instead of dozens of vertices | 4.3, 5.2 |
| **Review workflow**: suggestions are *pending* (dashed, with confidence); `Tab` jumps through them (most confident first), `A` accepts, `Del` rejects, `1`–`9` relabels; confidence slider | Review is fast, and no model error enters the dataset unseen | 3 |
| **In-app fine-tuning** of YOLO11 on the images marked *done*, with a training recipe made for small datasets | From about ten labelled images the suggestions are specific to the user's data and beat the zero-shot models | 4.4, 5.3 |
| **Active learning**: offer the images the current model is least sure about first | Aims to make each labelled image count; on our test dataset it was no better than random order (§5.3), so it is optional | 4.5, 5.3 |
| **Export** COCO JSON, YOLO detect, YOLO segment, Pascal VOC (zip with images); unreviewed suggestions excluded by default | Output plugs directly into common training frameworks | 3 |
| **Insights: model check**: the AI re-labels the user's verified images and is scored (AP50, precision, recall, F1, time saved), with a verdict, the best slider value and the hardest images | The user learns whether to trust the AI on *their* data, and what to do if it is weak | 4.6 |
| **Insights: dataset health**: class balance, box sizes, objects per image, AI vs. hand-drawn labels, warnings before export | Problems (rare classes, unreviewed suggestions, degenerate boxes) are found before training, not after | 4.6 |
| **Guided tour** of the editor (first visit, and from the help) and a **"Teaching the AI" progress panel** (done images, when fine-tuning unlocks) | A new user understands the AI workflow in half a minute, and sees how verifying images improves the assistance | 3 |
| **Light and dark theme**, keyboard-first editor, corner-bracket visual language taken from bounding boxes | Long labelling sessions stay comfortable; the tool looks and feels like one product | 3 |
| **Effort logging** per image visit (active time, clicks, keys, created/edited/deleted, AI accepted/rejected) with a *Manual / AI-assisted* switch | The saving can be measured on real work, not only claimed | 5.5 |

## 3. System architecture and model integration

```
 Browser (plain JavaScript SPA, no build step)                          FastAPI process (Python)
 ┌──────────────────────────────────────────┐   REST/JSON   ┌───────────────────────────────────────────┐
 │ project page · canvas editor · review UI │ ────────────▶ │ routers: projects · images · ai · stats   │
 │ insights (SVG charts) · effort tracker   │ ◀──────────── │ services: detection routing · find similar│
 └──────────────────────────────────────────┘               │   fine-tuning worker · active learning ·  │
                                                            │   model check · exporters (COCO/YOLO/VOC) │
                                                            │ model registry (lazy, loaded once, locked)│
                                                            │   YOLO11 · YOLO-World · YOLOE · SAM ·     │
                                                            │   fine-tuned YOLO11 per project (LRU)     │
                                                            ├───────────────────────────────────────────┤
                                                            │ SQLite (projects, classes, images,        │
                                                            │ annotations, sessions, runs) · image files│
                                                            └───────────────────────────────────────────┘
```

* **One process, one command.** `docker compose up` builds an image with PyTorch, all dependencies and the model
  weights, and starts the app on port 8000, with no accounts or API keys. A GPU override file switches to CUDA and
  to larger models.
* **Models are part of the application, not scripts.** A registry loads each model on first use (or at start-up),
  keeps it in memory and serialises access with one lock per model. Endpoints such as
  `POST /api/images/{id}/ai/detect`, `/ai/similar`, `/ai/segment` and `/ai/boxes-to-masks` call the models
  directly. Long jobs (fine-tuning, active-learning ranking) run in background threads with progress polling.
* **Latency is designed for interaction.** SAM's image encoder (the expensive part) runs once when an image is
  opened and is cached, so every click only runs the light mask decoder. YOLO-World re-encodes its text prompts only
  when the class list changes, with the CLIP text encoder loaded once and kept in memory. Find similar caches the embedding of every reference image.
* **Data model.** Every annotation stores its `source` (manual, detector, open_vocab, visual_prompt, segmenter,
  finetuned), its score and a `status` (`pending` or `accepted`). Exports and all training/example data use only
  accepted annotations.
* **Tech stack and why.** FastAPI + Pydantic gives typed, documented endpoints (`/docs`). SQLite needs no server and
  suits a single annotator. Ultralytics provides one interface for YOLO11, YOLO-World, YOLOE and SAM, so all models
  share pre-processing and device handling. The frontend is plain JavaScript and Canvas 2D: no build step, and full
  control over the editor's interaction design.

The editor, API, exporters, routing, find-similar pipeline, training recipe and evaluation are written for this
project. No annotation tool is forked or wrapped, and no model is called through a hosted API.

## 4. Model choices and fine-tuning

### 4.1 Pre-labelling: closed-set + open-vocabulary detection

* **YOLO11** (Jocher & Qiu, 2024), COCO-pretrained: `yolo11x` on GPU, `yolo11s` on CPU. It is accurate and real-time
  for its 80 classes (§5.1).
* **YOLO-World v2** (Cheng et al., 2024) uses a CLIP text encoder, so the project's class names become the
  detector's vocabulary. Any class that can be named can be pre-labelled without training.
* **Routing (`auto`).** Labels are never hard-coded. A user class is sent to YOLO11 only if its name equals one of
  the model's own class names, read from the loaded model at runtime (normalising case, separators and a plural
  "s"). Every other class goes to YOLO-World. I deliberately did not use fuzzy matching (e.g. text-embedding
  similarity): it maps "van" to "truck" and then attaches the wrong label to correct boxes, whereas YOLO-World
  handles "van" directly.
* **Arbitration in mixed projects.** A closed-set model cannot say "I don't know": YOLO11 has never seen a rhino and
  labels it with its closest class ("elephant 97 %"). In projects that mix known and unknown names, YOLO-World
  therefore receives *all* class names, and where its boxes overlap a YOLO11 box it decides the class: if it rates
  the region higher as an unknown class, the YOLO11 box is dropped; otherwise overlapping duplicates are dropped.
  YOLO11 boxes without an overlapping YOLO-World box are kept, since YOLO11 is the stronger detector on its own classes.
  Measured in §5.1.
* **"Also in this image".** YOLO11 runs over all 80 of its classes (Ultralytics assigns each box its best class
  before any class filter, so the project-class candidates are the same as in a filtered run; only the cap of 300
  boxes per image is shared); confident detections (≥ 0.5) of classes the project does not have are
  returned as hints. One click adds the class and re-labels, so a user who forgot a class is told instead of seeing
  an empty image.

### 4.2 Find similar: visual prompts (YOLOE)

Text prompts fail when the class name means nothing to a text encoder trained on web photos. YOLO-World finds
**no** signature on scanned documents (mAP50 = 0.000, §5.4). The professor's requirement that the assistance
"must still help on new image types and new classes" needs a mechanism that does not depend on words.

**YOLOE** (Wang et al., 2025) can be prompted with boxes instead of text. My pipeline (`app/ai/visual_prompt.py`,
`app/services/similar.py`):

1. Collect examples: the boxes currently on the canvas plus the **accepted** boxes of up to 8 other images of the
   project **per class** (images marked *done* first, then the most recently edited; per class, so a class absent
   from the latest images still gets examples). Unreviewed suggestions are never used,
   so model errors cannot reinforce themselves.
2. For every reference image, YOLOE's prompt encoder turns the boxes of each class into a visual-prompt embedding
   (VPE).
3. The VPEs of a class from all reference images are **averaged and re-normalised into one prototype** per class
   (the idea of prototypical networks, Snell et al., 2017). One image already works, and each verified image
   refines the prototype, without training.
4. The prototypes replace the detector's class embeddings for one forward pass on the target image. Detections
   that coincide with the user's own examples (IoU > 0.7) are dropped. The rest are shown as pending suggestions,
   optionally with YOLOE's instance masks.

![Find similar in the editor: one "player" box on another image finds the people on this one](images/editor_find_similar.png)

The design choice is the *averaging across images*. Ultralytics' `YOLOE.predict` takes its visual prompts from
one reference image. Combining several labelled images into one prototype is added here. Averaging makes the
prototype robust to one atypical example, and the effect is measured as k = 1 → 5 → 10 in §5.4.

### 4.3 Segmentation: SAM

**SAM 2.1-L** on GPU and **MobileSAM** on CPU (Ravi et al., 2024; Zhang et al., 2023), with click and box
prompts. For a single click, SAM returns three candidate masks, and its top-scored mask is often a *part* (a
shirt, a wheel). The app picks the **largest mask whose score is within 0.05 of the best**, because annotators
almost always want the whole object. This rule is evaluated against plain argmax in §5.2. Masks are converted to
polygons (Douglas–Peucker, 1 px), so they remain editable.

### 4.4 Fine-tuning inside the app

With at least 8 images marked *done*, the user can fine-tune COCO-pretrained YOLO11 on the project (transfer
learning, background thread, deterministic 80/20 train/val split; the checkpoint with the best validation
mAP50-95, Ultralytics' selection criterion, becomes the project's default model). Ultralytics' defaults assume
large datasets, and the recipe (`train_hparams`) changes three things for small ones:

* **Learning rate.** Ultralytics chooses AdamW with lr ≈ 1.25·10⁻³ for small datasets. In our first runs on 50
  images, validation mAP was highest after 1–2 epochs and then collapsed to ≈ 0 while the training loss *rose*: the
  update steps destroyed the pretrained features. This happened with plain Ultralytics defaults too. A controlled
  comparison (§5.3) found a fixed lr of 5·10⁻⁵ best: it keeps most of what the COCO model knows and learns the new
  classes.
* **Enough, gentle updates.** One weight update per batch (no accumulation to 64 images), at least 300 updates in
  total and a warmup of at least 100 steps.
* **Overfitting.** Below 50 labelled images the pretrained backbone (layers 0–9) is frozen and only neck and head
  are trained (fewer trainable weights).

Ultralytics copies the classifier weights of class names that also exist in COCO, so a project with, e.g.,
"elephant" starts from the pretrained detector for that class; the low learning rate largely preserves it.

After fine-tuning, classes the fine-tuned model does not know (for example, added later) are still routed to the
pretrained models, so no class is left without suggestions.

### 4.5 Active learning

Uncertainty sampling: each unlabelled image is scored by the summed binary entropy of the current model's
detection confidences (≥ 0.1). The most uncertain images are offered first and re-ranked after every fine-tuning.
§5.3 compares this to random selection.

### 4.6 In-app validation: model check and dataset health

Benchmarks (§5) describe public datasets. A physician labelling MRI scans needs to know how the AI does on
*their* scans. The images the user marked *done* are human-verified, so the app uses them as ground truth
(`app/services/model_check.py`):

1. The chosen engine (auto-label, find similar, YOLO-World, YOLO11) labels each verified image again, through the
   same code path as the editor.
2. Suggestions are matched to the user's boxes (same class, IoU ≥ 0.5, greedy by score). The check reports AP50
   per class (all-point interpolated PR curve), plus precision, recall and F1 for every confidence threshold from
   0.05 to 0.95.
3. The F1-optimal threshold is recommended as the editor's *Min. confidence*. At that threshold, the annotation time
   is estimated with the same per-action costs as the simulation in §5.5 (draw 7 s, verify 1.6 s, adjust 3 s,
   delete 1 s).
4. A verdict (strong / good / fair / weak) is given, with advice that follows the precision–recall balance: "right
   but misses objects" calls for different action than "finds everything but with false alarms". The images with
   the most errors link straight into the editor.

**Leakage is prevented by design.** Find similar is scored *leave-one-out*: the image being scored never prompts
the model with its own boxes. A fine-tuned model is scored only on done images that are not in its training set
(read from the run's dataset folder): its validation split and every image marked done after the training.

**Circular ground truth is flagged.** Every verified box remembers its source (hand, SAM click, or which model
proposed it). If at least 80 % of the ground truth consists of the graded engine's own accepted suggestions, the
objects it missed and nobody drew are absent from the ground truth, so recall and AP are only upper bounds. The check
then reports this share and replaces the verdict with "probably overestimated" and the advice to draw the missing
objects. This was found in testing: on 13 LVIS images whose 100 verified boxes were all accepted AI suggestions,
auto-label scored 98 % recall and 95.5 % AP50, far above what the LVIS benchmark suggests (YOLO-World-x: 0.38
mAP50 over 1,203 classes, §5.1; a different class set, so the comparison is only indicative).

*Dataset health* summarises class balance, box size relative to the image (comparable across domains), objects
per image and label provenance (hand-drawn vs. AI-proposed and verified). It warns about class imbalance (≥ 10×),
classes with fewer than 10 objects (too few to fine-tune), unreviewed suggestions (not exported), boxes under 4 px
and unlabelled images.

**Example (scanned documents, CPU models).** On 12 verified signature scans, *auto-label* is rated **weak** (AP50 0.0: YOLO-World
does not understand "signature" on a document). *Find similar* is rated **strong**: AP50 73 %, F1 0.80 at threshold
0.55, precision 100 %, recall 67 %, and **51 % of labelling time saved**. The advice is "suggestions are almost always
right but 33 % of objects are missed: accept all, then draw the missing ones". This is the professor's
"generalises to new image types" requirement, measured inside the product.

![Insights: model check on scanned documents](images/insights_model_check.png)

## 5. Evaluation

All experiments call the same model classes as the app, so the numbers describe what a user gets. Everything is
reproduced with `python -m eval.run_all --profile full` (several hours on one RTX A6000; the time of each step is
logged in `eval/results/summary.md`). Environment details are stored next to each result.

### 5.1 Pre-labelling quality (detection mAP)

COCO val2017 (500 random images, seed 0, unseen by the detector), COCO-standard mAP via pycocotools; LVIS v1 val
(500 images, 1,203 classes, federated protocol) for the "any class name" claim.

| Model | Dataset | mAP50-95 | mAP50 | APr / APc / APf | ms / image |
|---|---|---|---|---|---|
| YOLO11x (GPU default) | COCO val | 0.538 | 0.701 | – | 13 |
| YOLO11s (CPU default) | COCO val | 0.454 | 0.614 | – | 9 |
| YOLO-World v2-x | COCO val | 0.480 | 0.637 | – | 11 |
| YOLO11x | LVIS val | 0.087 | 0.110 | 0.000 / 0.000 / 0.114 | 13 |
| YOLO-World v2-x | LVIS val | 0.288 | 0.381 | 0.200 / 0.146 / 0.329 | 13 |

Latency on an RTX A6000 (`python -m eval.run_all --profile full`; all YOLO11 sizes n–x and YOLO-World s are in
`eval/results/summary.md`).

**Interpretation.**

* **On classes it was trained for, the closed-set detector is best**: YOLO11x beats YOLO-World-x on COCO by 0.058
  mAP50-95. This is why the app routes class names that YOLO11 knows to YOLO11 (§4.1).
* **Beyond those 80 classes it has nothing to offer**: on LVIS (1,203 classes) YOLO11x scores 0.087, and 0.000 on
  rare and common classes. YOLO-World with the class names as prompts reaches 0.288, more than 3× as much. This is why
  every other class name goes to YOLO-World.
* **Text prompts weaken for unusual classes**: YOLO-World's AP falls from 0.329 (frequent) to 0.200 (rare). (Common
  classes score lower than rare ones in this 500-image sample; with few rare-class objects these sub-scores are
  noisy.) For classes or domains that text describes poorly, the app has find similar (§5.4) and fine-tuning (§5.3).

**Combining the two models in a mixed project** (`python -m eval.eval_routing`; African Wildlife test split, 227
images; elephant and zebra are COCO classes, buffalo and rhino are not; YOLO11x and YOLO-World v2-x):

| Routing | mAP50-95 | mAP50 | elephant | zebra | buffalo | rhino |
|---|---|---|---|---|---|---|
| hybrid (known → YOLO11, rest → YOLO-World) | 0.512 | 0.583 | 0.682 | **0.871** | 0.492 | 0.005 |
| YOLO-World for every class | **0.528** | **0.601** | **0.754** | 0.848 | **0.511** | 0.000 |
| **arbitrated (app)** | 0.524 | 0.595 | 0.717 | **0.871** | 0.507 | 0.000 |

Per-class columns are AP50-95. Arbitration removed 20 contradicting YOLO11 boxes and 10 duplicate YOLO-World boxes
and improves on plain hybrid routing (+0.011 mAP50-95), mainly through fewer false "elephants" (elephant AP 0.682 →
0.717). On this dataset, YOLO-World alone is slightly better still (+0.005 overall; better on elephant, worse on zebra:
0.848 vs 0.871). Arbitration is kept as the default because the main reason for routing known names to YOLO11 is
measured on COCO, where YOLO11x is clearly stronger (0.538 vs 0.480 mAP50-95); a single mixed dataset with two known
classes does not overturn that, but it shows the margin is small. The decisive observation is the last
column: **no text-based routing finds rhinos** (AP ≈ 0), because neither model recognises "rhino" from its name.
That is the gap find similar and fine-tuning close (§5.3: 0.44 after 10 labelled images, 0.85 after 100).

### 5.2 Segmentation quality and clicks (SAM vs manual polygons)

Up to 1,000 COCO instances (area ≥ 32² px). The click simulation follows the standard interactive-segmentation
protocol: first click at the interior point farthest from the boundary, each further click at the centre of the
largest error region. The manual baseline is the fewest polygon vertices a perfect annotator needs for the same
IoU (a lower bound, favourable to manual drawing). IoU is measured on the stored polygon.

| Model | mIoU box prompt | mIoU 1 click (app rule) | 1 click (argmax) | NoC@85 | NoC@90 | manual vertices@85 | click reduction |
|---|---|---|---|---|---|---|---|
| SAM 2.1-L (GPU default) | 0.837 | 0.713 | 0.711 | 3.67 | 5.70 | 8.4 | 2.3× |
| SAM 2.1-B | 0.834 | 0.707 | 0.705 | 4.03 | 6.02 | 8.4 | 2.1× |
| SAM 2.1-T | 0.821 | 0.658 | 0.653 | 4.16 | 6.21 | 8.4 | 2.0× |
| MobileSAM (CPU default) | 0.795 | 0.632 | 0.558 | 4.86 | 6.87 | 8.4 | 1.7× |

1,000 instances per model. NoC@k: clicks until IoU ≥ k % (at most 10). Click reduction = manual vertices@85 / NoC@85.

**Interpretation.**

* **A box is the best prompt**: 0.84 mIoU from one box with SAM 2.1-L. This is what *Boxes → masks* uses, so turning
  the detector's boxes into polygons costs no clicks at all.
* **Clicking is 2.3× cheaper than drawing**: SAM 2.1-L reaches 85 % IoU in 3.7 clicks on average, while even a perfect
  manual annotator needs 8.4 polygon vertices for the same IoU. Real manual polygons need more, so this understates
  the saving.
* **The whole-object rule matters for the small model only.** It raises MobileSAM's single-click mIoU from 0.558 to
  0.632; for SAM 2.1 the difference is negligible (0.711 vs 0.713), presumably because SAM 2.1's top-scored mask is
  already the whole object in most cases. The rule is kept because it did not hurt any of the four models.
* **Model size**: SAM 2.1-L is the most accurate and still fast (15 ms to encode an image, 5 ms per click on the
  A6000), so it is the GPU default; MobileSAM keeps the CPU version usable.

### 5.3 Fine-tuning and active learning (African Wildlife)

African Wildlife (Ultralytics; buffalo and rhino are not COCO classes). Two experiments:

**Recipe check** (`eval/finetune_recipe.py`). Fifty random training images, YOLO11x, the app's schedule, and one
setting changed per run. Selection uses the **validation** split, so the test split stays unseen. One seed per
setting, so only large differences are meaningful.

| Recipe (50 images) | best val mAP50-95 (epoch) | last val mAP50-95 | train cls loss first → last |
|---|---|---|---|
| Ultralytics defaults (auto lr 1.25·10⁻³, 3-epoch warmup, accumulate to 64) | 0.459 (2) | 0.000 | 1.77 → 3.44 |
| auto lr, update per batch, 3-epoch warmup | 0.018 (1) | 0.001 | 1.77 → 3.28 |
| auto lr, warmup ≥ 100 steps | 0.520 (1) | 0.000 | 1.77 → 2.36 |
| auto lr, warmup ≥ 100 steps, frozen backbone | 0.516 (1) | 0.118 | 1.50 → 0.98 |
| lr 2·10⁻⁴, warmup ≥ 100 steps | 0.687 (4) | 0.339 | 1.77 → 0.76 |
| lr 10⁻⁴, warmup ≥ 100 steps | 0.776 (9) | 0.620 | 1.77 → 0.54 |
| **lr 5·10⁻⁵, warmup ≥ 100 steps (app recipe)** | **0.786** (12) | **0.753** | 1.77 → 0.44 |

The learning rate decides: every run at Ultralytics' automatic learning rate loses the pretrained model, whatever
the warmup, accumulation or freezing. With a 25× smaller rate, training is stable. 10⁻⁴ and 5·10⁻⁵ peak at about
the same score (a difference of 0.01 is within the noise of one seed), but 5·10⁻⁵ *stays* there (0.753 at the end vs
0.620). That matters in the app: its validation split is only 20 % of a few dozen images, so picking the best
epoch is noisy, and a stable run makes that choice uncritical.

![Fine-tuning recipe check: validation mAP50-95 per epoch, 50 labelled images](../eval/results/finetune/recipe/recipe_k50.png)

**Learning curve** (`eval/finetune_curve.py`). Zero-shot baselines against YOLO11x fine-tuned with the app's recipe
and freezing rule on k = 10, 25, 50, 100 and all 1,052 train images, reported on the held-out **test** split.
*Active learning* starts from the same 10 random images; after each round the model trained so far ranks the
remaining images and the most uncertain are added. Both strategies train identically, so the only difference is
which images were labelled. Two caveats make these numbers optimistic for the app: the best epoch is selected on the
dataset's 225-image validation split (in the app, on 20 % of the user's own images), and the learning rate was
chosen on the validation split of the same dataset (recipe check). The test split is never used for either choice.

| Setting | mAP50-95 (test) | mAP50 (test) |
|---|---|---|
| COCO detector (YOLO11x), zero-shot (can only output elephant and zebra) | 0.390 | 0.445 |
| YOLO-World v2-x, zero-shot | 0.534 | 0.606 |
| fine-tuned, 10 images | 0.677 | 0.790 |
| fine-tuned, 25 images (random / active) | 0.765 / 0.761 | 0.897 / 0.879 |
| fine-tuned, 50 images (random / active) | 0.794 / 0.800 | 0.927 / 0.940 |
| fine-tuned, 100 images (random / active) | 0.816 / 0.824 | 0.956 / 0.953 |
| fine-tuned, all 1,052 images | **0.857** | **0.971** |

Per class (AP50-95, random selection):

| Images | buffalo (new) | rhino (new) | elephant (COCO) | zebra (COCO) |
|---|---|---|---|---|
| 10 | 0.648 | 0.439 | 0.785 | 0.834 |
| 25 | 0.788 | 0.738 | 0.715 | 0.818 |
| 50 | 0.787 | 0.797 | 0.764 | 0.830 |
| 100 | 0.744 | 0.853 | 0.820 | 0.849 |
| 1,052 | 0.860 | 0.891 | 0.840 | 0.837 |

![Learning curve: suggestion quality vs. labelled images](../eval/results/finetune/wildlife/learning_curve.png)

**Interpretation.**

* **Ten labelled images already beat both zero-shot models** (0.677 vs 0.534 for YOLO-World and 0.390 for the COCO
  detector). With 100 images the fine-tuned model reaches 0.816, **95 % of what all 1,052 images give** (0.857), at
  under a tenth of the labelling.
* **New classes are learned; known classes are mostly kept.** Rhino, which COCO does not contain, rises from 0.44 to
  0.85 AP50-95 between 10 and 100 images (zero-shot: 0.000). Elephant improves over the zero-shot detector (0.688 →
  0.785 after 10 images). Zebra loses a little: 0.871 zero-shot, 0.834 after 10 images, 0.849 after 100. With
  Ultralytics' automatic learning rate, the known classes were lost entirely (recipe check above); the low rate keeps
  them close to the pretrained level.
* **Active learning gives no measurable gain here.** Differences to random selection are below 0.01 mAP50-95 at every
  k (−0.004, +0.005, +0.007), within the noise of a single seed and a single dataset, which cannot separate a small
  effect from noise. Active learning is kept as an option (uncertainty sampling is a standard technique, Settles,
  2009, and costs the user nothing), but this evaluation does not show a benefit and the report does not claim one.
* Individual per-class values are noisy (buffalo dips from 0.79 to 0.74 between 50 and 100 images); the overall trend is
  what one run can support.

### 5.4 Other image domains: find similar vs. text prompt

The professor's scope clarification asks for help on *any* image domain and *new* classes. Four held-out sets:
animals (African Wildlife, test split), **medical** (brain-tumor MRI), **documents** (signatures on scans) and
**products** (medical pills), all evaluated on images never used as examples. *Text prompt* is YOLO-World with the
class name, which is what the app does for an unknown name. *Find similar* uses the boxes of k random **train**
images per class (3 random draws per k). There is no training in either case. Command:
`python -m eval.eval_similar`, run once with the app's GPU models (YOLOE-11L, YOLO-World v2-x; RTX A6000;
`--out similar_gpu`) and once with its CPU models (YOLOE-11s, YOLO-World v2-s; laptop CPU).

**GPU models (the app's default on a GPU):**

| Domain (dataset, eval images) | Text prompt mAP50 | Find similar k = 1 | k = 5 | k = 10 |
|---|---|---|---|---|
| Animals (African Wildlife, 227) | 0.606 | 0.594 ± 0.071 | **0.708** ± 0.046 | 0.632 ± 0.023 |
| Medical, MRI (Brain Tumor, 121) | 0.000 | 0.599 ± 0.033 | 0.706 ± 0.033 | **0.709** ± 0.011 |
| Documents (Signature, 35) | 0.353 | 0.812 ± 0.026 | 0.846 ± 0.008 | **0.852** ± 0.015 |
| Products (Medical Pills, 23) | 0.832 | 0.849 ± 0.026 | 0.863 ± 0.005 | **0.868** ± 0.007 |

**CPU models (the app's default without a GPU):**

| Domain (dataset, eval images) | Text prompt mAP50 | Find similar k = 1 | k = 5 | k = 10 |
|---|---|---|---|---|
| Animals (African Wildlife, 227) | 0.540 | 0.531 ± 0.047 | 0.635 ± 0.024 | **0.671** ± 0.027 |
| Medical, MRI (Brain Tumor, 121) | 0.000 | **0.634** ± 0.043 | 0.679 ± 0.024 | **0.691** ± 0.003 |
| Documents (Signature, 35) | 0.000 | 0.351 ± 0.112 | 0.542 ± 0.037 | **0.543** ± 0.016 |
| Products (Medical Pills, 23) | 0.731 | 0.788 ± 0.039 | 0.783 ± 0.014 | **0.796** ± 0.009 |

mAP50 on held-out images; mean ± std over 3 random draws of the k example images per class. mAP50-95 is in
`eval/results/similar*/*/metrics.json`.

![Find similar vs. text prompt (GPU models; the text-prompt line for MRI lies on 0)](../eval/results/similar_gpu/plot.png)

**Interpretation.**

* **Text prompts break outside everyday photos.** On MRI scans, YOLO-World finds nothing with either model
  (0.000). On documents the small model finds nothing (its best signature prediction scored 0.8 % confidence) and
  the large one finds some signatures (0.353). On these domains, find similar is the assistance that works:
  0.71 on MRI and 0.85 on documents with the GPU models.
* **One example is enough to start.** With a single labelled image per class, find similar already reaches
  0.60 (MRI) and 0.81 (documents) on the GPU, 0.63 and 0.35 on the CPU. More examples mostly add stability: the
  spread across random draws shrinks (GPU signature ± 0.026 → ± 0.015, MRI ± 0.033 → ± 0.011). Averaging the prototype
  over images (§4.2) makes the result robust to which example the user happened to label first.
* **More examples do not always help.** On animals with the GPU model, k = 10 (0.632) is below k = 5 (0.708); with
  three draws per k this is a measured result, not noise we can explain away. A plausible cause is that one averaged
  prototype per class blurs classes with varied appearance; we did not test this.
* **Find similar also beats text on domains text handles.** It is better than the class name on pills from k = 1
  and on animals from k = 5 (GPU: 0.708 vs 0.606). On animals, one example is about as good as the name (GPU 0.594 vs
  0.606), so the app's auto-label remains the right first step there, and find similar takes over once a few
  images are labelled.
* **The larger model is the better default on a GPU.** It wins 9 of the 12 find-similar cells and all four text
  cells except MRI (0 either way); of its three losses, two are within about one standard deviation.
* **No training is involved.** These gains come before any fine-tuning, and work from the first labelled image.
  Fine-tuning (§5.3) is the next step: from about ten labelled images it raises quality further (on the animals,
  0.790 mAP50 with YOLO11x after 10 images).

### 5.5 Effort saved: manual vs. assisted

**(a) Simulated annotator** (`eval/simulate_effort.py`, COCO val, boxes). For each image, a simulated annotator
turns the suggestions above the confidence slider into the ground truth with the cheapest edits: accept, adjust,
relabel, delete, or draw a missing object. The manual baseline draws every object. Action counts need no
assumptions. Time uses literature costs that are deliberately favourable to manual labelling (draw 7.0 s,
Papadopoulos et al. 2017; verify 1.6 s, Papadopoulos et al. 2016). A sweep over the confidence threshold found 0.15
optimal for both YOLO11n and YOLO11x, and that is the app's default slider value.

| Detector (dataset) | threshold | manual s/object | assisted s/object | time saved | speed-up | objects drawn by hand |
|---|---|---|---|---|---|---|
| YOLO11x (COCO, 3,400 objects) | 0.15 (app default) | 7.00 | 3.62 | **48.2 %** | 1.93× | 25.0 % |
| YOLO11n (COCO) | 0.15 (app default) | 7.00 | 4.44 | 36.6 % | 1.58× | 38.6 % |
| YOLO-World v2-x (LVIS, 6,728 objects) | 0.05 (best) | 7.00 | 5.44 | 22.3 % | 1.29× | 64.8 % |
| YOLO-World v2-x (LVIS) | 0.3 | 7.00 | 6.06 | 13.4 % | 1.15× | 81.4 % |

**Interpretation.** On everyday classes the AI almost halves the labelling time: with YOLO11x, three in four objects
come from a suggestion (accepted, adjusted or relabelled), and the annotator draws the remaining 25 %. On LVIS's long
tail of 1,203 classes the saving is smaller (22 %), because two thirds of the objects still have to be drawn, but it
is positive at both thresholds measured. That gap is what find similar and fine-tuning close for a user's own
classes (§5.3–5.4). The best threshold also differs between the two settings (0.15 vs 0.05), which is why the in-app
model check (§4.6) recommends a threshold per project instead of relying on one global value.

**(b) User study with the app's own effort log.** I labelled 20 everyday photos (COCO val2017 images not used
anywhere else in this report, shuffled, `test_uploads/study_20.zip`) in one project on the GPU app, in blocks of
Manual and AI-assisted mode (images 1–3 and 13–17 manual, 4–12 and 18–20 assisted). Active time excludes idle
periods > 30 s and hidden tabs. Counting follows `app/services/effort_log.py`: visits without a labelling action are
ignored, visits to one image are added up, and 2 images are left out because their manual visit accepted
suggestions made before switching modes. Analysis: `python -m eval.analyze_user_study --csv
eval/results/user_study/sessions.csv` (bootstrap 95 % CIs, permutation test); results in `eval/results/user_study/`.

| Mode | images | objects | active s / object (95 % CI) | clicks / object | AI suggestions accepted |
|---|---|---|---|---|---|
| Manual | 6 | 49 | 8.77 (6.90–14.02) | 1.86 | – |
| AI-assisted | 12 | 137 | 2.12 (1.54–4.16) | 0.40 | 42 % |

AI assistance was **4.1× faster per object (75.8 % less time) with 4.6× fewer clicks** (permutation test p = 0.0007
for time, 0.0005 for clicks). This is larger than the simulation's 48.2 % (§5.5a), for reasons that limit the result:
one annotator (the author, who knows the tool); only 6 manual images; in assisted mode the classes of accepted
suggestions were partly added from the "also in this image" hints, so the assisted images contain more objects
per image; and the quality of the final labels was not checked against an independent ground truth, so quick
acceptance may hide errors that a careful reviewer would fix. The simulation (no human, exact ground truth) and
this study (real time, real clicks) therefore bracket the saving rather than pin it down.

### 5.6 Failure cases

Each experiment saves the images with the most errors at the app's operating threshold (TP blue, FP red, FN
yellow): `eval/results/detection/*/failures/`, `eval/results/similar/*/failures/`. Typical failures:

* **Missed objects are the main remaining cost.** Even with YOLO11x at the app's threshold, 25 % of COCO objects get
  no usable suggestion and are drawn by hand (§5.5); the 12 images with the most errors per model are in
  `eval/results/detection/*/failures/`.
* **Unusual class names:** YOLO-World's AP drops from 0.329 on frequent to 0.200 on rare LVIS classes (§5.1), and on
  MRI scans a class name finds nothing at all, and on documents only the large model finds some signatures (0.353 mAP50, §5.4).
* **New classes with very few labels:** after fine-tuning on 10 images, rhino reaches only 0.44 AP50-95 while the
  COCO classes are near 0.8 (§5.3); it takes about 25 labelled images to catch up.
* **Look-alike classes in find similar.** It matches appearance, not meaning. On African Wildlife, the worst images
  confuse the large grey animals: rhino ↔ elephant ↔ buffalo. For example, on `3 (209).jpg` (k = 5, threshold 0.3)
  all 3 rhinos are missed and 3 boxes labelled "elephant" are wrong.
  More examples per class, or fine-tuning, separate them.
* **Ambiguous box extent.** On signatures, many "errors" are one wrong box plus one miss of the *same* signature.
  The ground-truth box includes the long pen stroke leading into the signature, while the prediction covers only
  the signature itself, so IoU falls below 0.5 (`Frame_184.jpg`). This is a labelling-convention question rather
  than a missed object. It also explains why mAP50-95 (≈ 0.26 at k = 5 and 10) is much lower than mAP50 (≈ 0.54) on that dataset. A
  team should agree on box extent in its labelling guidelines.

![Find similar failure: box extent on a signature (yellow = missed ground truth, red = prediction)](../eval/results/similar/signature/failures/03err_Frame_184.jpg)
* **Part masks:** a single SAM click on a textured object can still select a part. A second click or a box prompt
  fixes it (NoC, §5.2).

## 6. Limitations

* **Single user.** There are no accounts or concurrent editing. SQLite and one process suit one annotator, not a
  labelling team. The app is meant to run locally; for remote use an optional access key (`ACCESS_KEY`) protects
  every request, but it is a shared secret, not user management.
* **Find similar needs one labelled example per class** and compares appearance only. It confuses classes that look
  alike, and a single atypical example gives a narrow prototype.
* **Open-vocabulary detection depends on the class name.** It is weak for rare names and useless outside the
  text encoder's domain (documents, §5.4).
* **CPU-only deployment** works for annotation, but fine-tuning is slow (minutes per epoch). A GPU is recommended for
  that feature.
* **The user study** has one participant (the author), who knows the tool, only 6 manual images, and no independent
  check of label quality, so it shows the effect size rather than a general result. The simulation complements it with assumption-free action counts.
* **Evaluation data** for the other domains comes from small public sets (35–227 test images), so per-dataset
  numbers have wide uncertainty. The variation across random example draws is reported.
* **Fine-tuning, active learning and routing are evaluated on one dataset** (African Wildlife) with one seed. The
  learning rate was chosen on that dataset's validation split, and checkpoints were selected on a larger validation
  set than a user would have, so the curve is an optimistic estimate for a new project. Rhinos are not found by any
  text-based method; on such classes the app relies on find similar and fine-tuning.

## 7. References

**Models**
* Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11*. https://github.com/ultralytics/ultralytics
* Cheng, T., et al. (2024). YOLO-World: Real-Time Open-Vocabulary Object Detection. *CVPR*.
* Wang, A., et al. (2025). YOLOE: Real-Time Seeing Anything. *ICCV*.
* Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision (CLIP). *ICML*.
* Kirillov, A., et al. (2023). Segment Anything. *ICCV*.
* Ravi, N., et al. (2024). SAM 2: Segment Anything in Images and Videos. *arXiv:2408.00714*.
* Zhang, C., et al. (2023). Faster Segment Anything: Towards Lightweight SAM for Mobile Applications. *arXiv:2306.14289*.

**Methods**
* Snell, J., Swersky, K., & Zemel, R. (2017). Prototypical Networks for Few-shot Learning. *NeurIPS*.
* Settles, B. (2009). *Active Learning Literature Survey*. University of Wisconsin–Madison, TR 1648.
* Papadopoulos, D. P., et al. (2017). Extreme Clicking for Efficient Object Annotation. *ICCV*.
* Papadopoulos, D. P., et al. (2016). We Don't Need No Bounding-Boxes: Training Object Class Detectors Using Only
  Human Verification. *CVPR*.

**Datasets**
* Lin, T.-Y., et al. (2014). Microsoft COCO: Common Objects in Context. *ECCV*.
* Gupta, A., Dollár, P., & Girshick, R. (2019). LVIS: A Dataset for Large Vocabulary Instance Segmentation. *CVPR*.
* Ultralytics datasets (AGPL-3.0): African Wildlife, Brain Tumor, Signature, Medical Pills.
  https://docs.ultralytics.com/datasets/detect/

**Libraries**: Ultralytics, PyTorch, FastAPI, Uvicorn, SQLAlchemy, Pydantic, OpenCV, NumPy, Pillow, pycocotools,
matplotlib, pandas, pytest, httpx, python-docx (builds this report from Markdown).
