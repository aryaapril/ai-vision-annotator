# AI-Assisted Image Annotation Platform

**Module:** AI Vision (m_ADSA_028-HD), SRH University Heidelberg · **Examiner:** Prof. Dr.-Ing. Binh Vu
**Author:** Arya Deepak Shinde · **Date:** 30 November 2026

**Public links**

1. **Source code (GitHub):** https://github.com/aryaapril/ai-vision-annotator
2. **Annotated dataset:** https://github.com/aryaapril/ai-vision-annotator/raw/main/dataset/study_coco.zip
   (COCO JSON with 20 images, 196 checked objects, 49 classes; description in `dataset/README.md`)
   **Demo video:** https://github.com/aryaapril/ai-vision-annotator/blob/main/docs/demo_video.mp4
3. **Models:** I did not upload a model of my own to Hugging Face. The app uses the public pretrained weights
   from Ultralytics (YOLO11, YOLO-World v2, YOLOE-11, SAM 2.1, https://docs.ultralytics.com/models/), which it
   downloads on first start. Models trained inside the app stay with the user's project.

> Every number in this report comes from a script in `eval/`. Unless I say otherwise, it was run on one NVIDIA RTX
> A6000 GPU. All results are collected in `eval/results/summary.md`, and the command for each table is given next
> to it.

---

## 1. The problem and who it is for

To train a computer vision model you need labelled images, and labelling is slow. Drawing one box takes about 7
seconds even in a good tool (Papadopoulos et al., 2017), and drawing an outline (a polygon) takes several times
longer. A dataset of a few thousand images with several objects each means days of clicking. For many projects,
this labelling work, not the training, is what decides whether the project happens at all.

**Who I built it for:** people who need their *own* labelled dataset and have nobody to help them label:

* students and researchers who need a dataset for a thesis or a paper (street scenes, wild animals, lab images);
* experts such as doctors, biologists or quality engineers. They know *what* to label, but their classes (a
  tumour, a cell type, a scratch on a part) are not in any public model;
* small companies that need training data for one product (packages, documents, parts on a conveyor belt).

What these users have in common: **nobody knows their images or their classes in advance**, they label alone, and
they need a standard file format to train their own model. So the app makes three promises:

1. **Any images, any classes.** The user creates a project and types in their own classes. No domain and no class
   name is built into the code.
2. **The AI suggests, the person decides.** The models make suggestions; the user only checks and fixes them.
   Suggestions that nobody checked are left out of the export (unless the user ticks *include unreviewed AI
   suggestions*).
3. **It gets better the more you use it.** Every checked image makes the help better: from the very first example
   (find similar) up to a model that is trained on the project itself.

### 1.1 Existing tools and what I took from them

Tools such as **Roboflow Annotate**, **CVAT** and **Label Studio** show what people expect from a labelling tool:
projects with their own classes, AI pre-labelling, one-click outlines with SAM, statistics about the dataset,
checking how good a model is, and standard export formats. I looked at these *ideas*, but **I did not use, copy or
wrap any existing tool**. The exam rules do not allow it, and the point of the project is to build the pipeline
myself. I built each idea again, and in some places I went further:

* pre-labelling sends each of the user's classes to the model that can handle it, with no class names written
  into the code (§4.1);
* *find similar* learns what a class looks like from all checked boxes in the project, not from one image only
  (§4.2);
* the *model check* tests the AI on the user's own checked images in a fair way (the AI never sees the answer)
  and turns the scores into advice, for example which confidence setting to use and which classes are weak (§4.6).

## 2. Features and why each one helps

| Feature | What it does for the user | Section |
|---|---|---|
| Projects with your own classes; upload single images or a `.zip` (photos are turned the right way up) | Works for any domain and any set of classes; boxes sit exactly where the object is on screen | 3 |
| Canvas editor: boxes, polygons, moving points, zoom and pan, undo and redo, autosave, a keyboard shortcut for every action | Fixing the AI's mistakes has to be fast, because the AI is never perfect | 3 |
| **Auto-label** (`D`): YOLO11 for the classes it knows, YOLO-World for every other class name; where both find the same object, YOLO-World (which saw all class names) decides the class | Most objects are already suggested before the user touches the image; the user only checks them | 4.1, 5.1 |
| **"Also in this image" hints**: objects YOLO11 sees that are not project classes are shown as buttons (one click adds the class and labels again) | An image is never silently empty; the class list grows with what is really in the images | 4.1 |
| **Find similar** (`G`): one example box → all similar objects, learnt from all checked boxes in the project | Classes that you cannot describe in words (medical findings, signatures, defects) still get suggestions | 4.2, 5.4 |
| **Smart segment** (`S`, SAM): a click or a box becomes an outline; *Boxes → masks* turns all boxes into outlines | An outline costs a few clicks instead of dozens of points | 4.3, 5.2 |
| **Review**: suggestions are *pending* (dashed, with a confidence value); `Tab` jumps to the next one (most confident first), `A` accepts, `Del` rejects, `1`–`9` changes the class; a confidence slider | Checking is fast, and no AI mistake gets into the dataset without being seen | 3 |
| **Training inside the app**: YOLO11 is trained on the images marked *done*, with settings made for small datasets | From about ten labelled images, the suggestions fit the user's own data and are better than the general models | 4.4, 5.3 |
| **Most informative first** (active learning): show first the images the current model is least sure about | Meant to make each labelled image count more; on my test data it was no better than random order (§5.3), so it is optional | 4.5, 5.3 |
| **Export** as COCO JSON, YOLO detect, YOLO segment or Pascal VOC (zip with the images); unchecked suggestions left out by default | The files work directly with common training tools | 3 |
| **Insights: model check**: the AI labels the user's checked images again and gets a score (AP50, precision, recall, F1, time saved), a verdict, the best slider value and the hardest images | The user learns whether to trust the AI on *their* images, and what to do if it is weak | 4.6 |
| **Insights: dataset health**: objects per class, box sizes, objects per image, AI vs. hand-drawn labels, warnings before export | Problems (rare classes, unchecked suggestions, tiny boxes) are found before training, not after | 4.6 |
| **Guided tour** of the editor (on the first visit and from the help button) and a **"Teaching the AI" panel** (how many images are done, when training becomes possible) | A new user understands the workflow in half a minute and sees how checking images makes the AI better | 3 |
| **Light and dark theme**, keyboard-first editor, a corner-bracket design taken from bounding boxes | Long labelling sessions stay comfortable, and the tool feels like one product | 3 |
| **Effort log** for every image visit (active time, clicks, keys, boxes drawn/edited/deleted, AI suggestions accepted/rejected) with a *Manual / AI-assisted* switch | The time saved can be measured on real work instead of only claimed | 5.5 |

## 3. How the system is built

```
 Browser (plain JavaScript, no build step)                               FastAPI server (Python)
 ┌──────────────────────────────────────────┐   REST/JSON   ┌───────────────────────────────────────────┐
 │ project page · canvas editor · review    │ ────────────▶ │ routers: projects · images · ai · stats   │
 │ insights (SVG charts) · effort tracker   │ ◀──────────── │ services: auto-label routing · find similar│
 └──────────────────────────────────────────┘               │   training worker · active learning ·     │
                                                            │   model check · export (COCO/YOLO/VOC)    │
                                                            │ model registry (each model loaded once)   │
                                                            │   YOLO11 · YOLO-World · YOLOE · SAM ·     │
                                                            │   trained YOLO11 per project              │
                                                            ├───────────────────────────────────────────┤
                                                            │ SQLite (projects, classes, images,        │
                                                            │ annotations, sessions, runs) · image files│
                                                            └───────────────────────────────────────────┘
```

* **One program, one command.** `docker compose up` builds an image with PyTorch, all libraries and the model
  weights, and starts the app on port 8000. No accounts or API keys are needed. A second file switches to the GPU
  and to the larger models.
* **The models are part of the app, not separate scripts.** A model registry loads each model the first time it is
  needed (or at start-up), keeps it in memory, and lets only one request use a model at a time. Endpoints such as
  `POST /api/images/{id}/ai/detect`, `/ai/similar`, `/ai/segment` and `/ai/boxes-to-masks` call the models
  directly. Long jobs (training, ranking images for active learning) run in the background, and the page shows
  their progress.
* **Built to feel fast.** The expensive part of SAM (reading the whole image) runs once when an image is opened and
  is kept, so each click only runs the small, fast part. YOLO-World only re-reads the class names when the class
  list changes, and the text model it uses (CLIP) stays loaded. Find similar keeps the result for every example
  image it has already read.
* **What is stored.** Every annotation remembers where it came from (`source`: manual, detector, open_vocab,
  visual_prompt, segmenter, finetuned), its score, and whether it was checked (`status`: `pending` or `accepted`).
  Exports, training and find-similar examples only use checked (accepted) annotations.
* **Why these tools.** FastAPI and Pydantic give clear, typed endpoints with automatic documentation (`/docs`).
  SQLite needs no database server and is enough for one person. Ultralytics gives one interface for YOLO11,
  YOLO-World, YOLOE and SAM, so all models share the same image handling and GPU handling. The frontend is plain
  JavaScript with a Canvas: no build step, and full control over how the editor behaves.

I wrote the editor, the API, the exporters, the routing, the find-similar pipeline, the training settings and the
evaluation for this project. No labelling tool is copied or wrapped, and no model is called through an online API.

## 4. Model choices and training

### 4.1 Auto-label: a fixed-class model plus an "any name" model

* **YOLO11** (Jocher & Qiu, 2024), trained on COCO: `yolo11x` on the GPU, `yolo11s` on the CPU. It is accurate and
  fast, but it only knows 80 classes (§5.1).
* **YOLO-World v2** (Cheng et al., 2024) reads the class names with a text model (CLIP), so it can look for any
  class the user types in. Any class you can name can be pre-labelled without training.
* **Routing (`auto`).** No class names are written into the code. A user class goes to YOLO11 only if its name is
  exactly one of YOLO11's own class names. The app reads these names from the loaded model and ignores upper/lower
  case, separators and a plural "s". Every other class goes to YOLO-World. On purpose, I did not use fuzzy
  matching (for example, "these words mean almost the same"). It would send "van" to "truck" and then put the wrong
  name on correct boxes, while YOLO-World can look for "van" directly.
* **When both models find the same object.** A fixed-class model cannot say "I don't know". YOLO11 has never seen a
  rhino, so it calls it the closest thing it knows ("elephant 97 %"). So in projects that mix known and unknown
  names, YOLO-World gets *all* class names. Where its box overlaps a YOLO11 box, YOLO-World decides: if it rates the
  object higher as one of the unknown classes, the YOLO11 box is removed; otherwise only the duplicate is removed.
  YOLO11 boxes with no YOLO-World box on top are kept, because YOLO11 is the stronger model for its own classes.
  The effect is measured in §5.1.
* **"Also in this image".** YOLO11 looks for all 80 of its classes. Ultralytics gives each box its best class
  before any filtering, so the boxes for the project classes are the same as in a filtered run; only the limit of
  300 boxes per image is shared. Confident boxes (≥ 0.5) of classes that are not in the project are shown as hints.
  One click adds the class and labels the image again. So a user who forgot a class is told about it, instead of
  looking at an empty image.

### 4.2 Find similar: learning from example boxes (YOLOE)

Class names stop working when the text model has never seen anything like it on the web. YOLO-World with the small
model finds **no** signature on scanned documents (mAP50 = 0.000, §5.4). The professor asked that the help "must
still help on new image types and new classes", so I needed a method that does not depend on words.

**YOLOE** (Wang et al., 2025) can be given example boxes instead of words. My pipeline
(`app/ai/visual_prompt.py`, `app/services/similar.py`):

1. Collect examples: the boxes on the current image plus the **accepted** boxes from up to 8 other images of the
   project **per class** (images marked *done* first, then the most recently edited ones). It is per class so that
   a class that is not in the latest images still gets examples. Unchecked suggestions are never used, so the
   AI's own mistakes cannot teach it more mistakes.
2. For each example image, YOLOE turns the boxes of each class into a vector that describes what the class looks
   like (a "visual prompt embedding").
3. The vectors of one class from all example images are **averaged into one summary per class** (the idea of
   prototypical networks, Snell et al., 2017). One image is already enough, and each new checked image makes the
   summary better, without any training.
4. These summaries replace the class names of the detector for one run on the current image. Boxes that sit on
   the user's own examples (IoU > 0.7) are removed. The rest are shown as pending suggestions, with outlines if the
   user wants them.

![Find similar in the editor: one "player" box on another image finds the people on this one](images/editor_find_similar.png)

The part I added is the *averaging across images*. Ultralytics' `YOLOE.predict` takes its example boxes from one
image only. I combine several labelled images into one summary. This makes the result less dependent on one
unusual example. The effect of using 1, 5 and 10 example images is measured in §5.4.

### 4.3 Outlines: SAM

**SAM 2.1-L** on the GPU and **MobileSAM** on the CPU (Ravi et al., 2024; Zhang et al., 2023). The user can click
or draw a box. For one click, SAM returns three possible masks, and the one with the top score is often only a
*part* of the object (a shirt, a wheel). The app takes the **largest mask whose score is within 0.05 of the best
one**, because people almost always want the whole object. I compare this rule with simply taking the top score
in §5.2. Masks are turned into polygons (Douglas–Peucker, 1 px), so the user can still edit them.

### 4.4 Training inside the app

When at least 8 images are marked *done*, the user can train YOLO11 (starting from the COCO model) on the project.
It runs in the background. The images are split about 80/20 into training and validation images, always the same
way for the same image. The epoch with the best validation mAP50-95 (Ultralytics' rule) becomes the project's model.
Ultralytics' default settings are made for large datasets. My settings (`train_hparams`) change three things for
small ones:

* **Learning rate.** For small datasets, Ultralytics picks AdamW with a learning rate of about 1.25·10⁻³. In my first
  runs on 50 images, the score was best after 1–2 epochs and then dropped to about 0, while the training loss went
  *up*: the large steps were wiping out what the model had learnt on COCO. This also happened with the plain
  Ultralytics defaults. A controlled test (§5.3) showed that a fixed learning rate of 5·10⁻⁵ works best: the model
  keeps most of what it knew and still learns the new classes.
* **Enough small steps.** The weights are updated after every batch (not only after 64 images), with at least 300
  updates in total and a slow start (warmup) of at least 100 steps.
* **Overfitting.** With fewer than 50 labelled images, the first part of the network (the backbone, layers 0–9) is
  frozen, and only the later layers are trained. Fewer weights to train means less overfitting.

Ultralytics copies the weights of class names that also exist in COCO. So a project with "elephant" starts with
the COCO model's knowledge of elephants, and the low learning rate mostly keeps it.

After training, classes that the new model does not know (for example, classes added later) are still sent to the
general models, so no class is left without suggestions.

### 4.5 Most informative first (active learning)

The app scores every unlabelled image by how unsure the current model is about it (the sum of the entropy of the
model's confidences ≥ 0.1). The most uncertain images are shown first, and the order is updated after each training.
§5.3 compares this with a random order.

### 4.6 Checking the AI on the user's own images: model check and dataset health

The benchmarks in §5 describe public datasets. A doctor labelling MRI scans needs to know how the AI does on
*their* scans. The images the user marked *done* have been checked by a person, so the app uses them as the
correct answers (`app/services/model_check.py`):

1. The chosen engine (auto-label, find similar, YOLO-World or YOLO11) labels each checked image again, using exactly
   the same code as the editor.
2. Each suggestion is matched to one of the user's boxes (same class, overlap IoU ≥ 0.5, highest score first). The
   check reports AP50 per class (area under the precision–recall curve), and precision, recall and F1 for every
   confidence threshold from 0.05 to 0.95.
3. The threshold with the best F1 is recommended for the editor's *Min. confidence* slider. At that threshold, the
   labelling time is estimated with the same costs as the simulation in §5.5 (draw 7 s, check 1.6 s, adjust 3 s,
   delete 1 s).
4. A verdict (strong / good / fair / weak) is shown with advice that depends on the kind of error. "Correct but
   misses objects" needs a different fix than "finds everything but also gives false alarms". The images with the
   most errors link straight into the editor.

**The AI never sees the answer it is graded on.** Find similar is tested *leave-one-out*: the image being scored is
never used as an example for itself. A trained project model is only scored on done images that were not in its
training set (the app reads this from the training folder): its validation images and every image marked done
after the training.

**A warning when the answers came from the AI itself.** Every checked box remembers where it came from (drawn by
hand, a SAM click, or which model suggested it). If at least 80 % of the correct answers are the graded engine's own
accepted suggestions, then the objects it missed and nobody drew are also missing from the answers. In that case
recall and AP can only be too high. The check then shows this share, replaces the verdict with "probably
overestimated", and advises drawing the missing objects. I found this problem while testing: on 13 LVIS images whose
100 checked boxes were all accepted AI suggestions, auto-label scored 98 % recall and 95.5 % AP50. That is far above
what the LVIS benchmark suggests (YOLO-World-x: 0.38 mAP50 over 1,203 classes, §5.1; a different set of classes, so
this comparison is only a hint).

*Dataset health* shows how many objects each class has, box size compared with the image size (so it can be
compared across domains), objects per image, and where labels came from (drawn by hand, or suggested by AI and
checked). It warns about classes that are 10× or more apart in size, classes with fewer than 10 objects (too few to
train), unchecked suggestions (not exported), boxes smaller than 4 px, and images without labels.

**Example (scanned documents, CPU models).** On 12 checked signature scans, *auto-label* is rated **weak** (AP50 0.0:
YOLO-World does not understand "signature" on a document). *Find similar* is rated **strong**: AP50 73 %, F1 0.80 at
threshold 0.55, precision 100 %, recall 67 %, and **51 % of labelling time saved**. The advice is "suggestions are
almost always right but 33 % of objects are missed: accept all, then draw the missing ones". This is the professor's
"works on new image types" requirement, measured inside the app itself.

![Insights: model check on scanned documents](images/insights_model_check.png)

## 5. Evaluation

All tests use the same model code as the app, so the numbers show what a user really gets. Everything can be
repeated with `python -m eval.run_all --profile full` (several hours on one RTX A6000; the time of each step is in
`eval/results/summary.md`). Details of the environment are saved next to each result.

**A few terms used below.** *Precision*: how many suggestions are correct. *Recall*: how many of the real objects
are found. *F1*: one number that combines both. *IoU*: how much a suggested box overlaps the correct box (1 =
perfect). *mAP50*: the average quality of the boxes when 50 % overlap counts as a hit; *mAP50-95* is stricter and
also rewards very exact boxes. Higher is better for all of them.

### 5.1 How good are the suggestions? (detection mAP)

COCO val2017 (500 random images, seed 0, not used to train the detector), with the standard COCO mAP from
pycocotools. LVIS v1 val (500 images, 1,203 classes, federated protocol) tests the "any class name" claim.

| Model | Dataset | mAP50-95 | mAP50 | APr / APc / APf | ms / image |
|---|---|---|---|---|---|
| YOLO11x (GPU default) | COCO val | 0.538 | 0.701 | – | 13 |
| YOLO11s (CPU default) | COCO val | 0.454 | 0.614 | – | 9 |
| YOLO-World v2-x | COCO val | 0.480 | 0.637 | – | 11 |
| YOLO11x | LVIS val | 0.087 | 0.110 | 0.000 / 0.000 / 0.114 | 13 |
| YOLO-World v2-x | LVIS val | 0.288 | 0.381 | 0.200 / 0.146 / 0.329 | 13 |

Time per image on an RTX A6000 (`python -m eval.run_all --profile full`). All YOLO11 sizes (n–x) and YOLO-World s
are in `eval/results/summary.md`. APr / APc / APf are the scores for rare, common and frequent LVIS classes.

**What this shows.**

* **For the classes it was trained on, the fixed-class model is best.** YOLO11x beats YOLO-World-x on COCO by 0.058
  mAP50-95. That is why the app sends class names that YOLO11 knows to YOLO11 (§4.1).
* **Outside those 80 classes it is useless.** On LVIS (1,203 classes) YOLO11x scores 0.087, and 0.000 on rare and
  common classes. YOLO-World with the class names reaches 0.288, more than 3× as much. That is why every other class
  name goes to YOLO-World.
* **Class names work less well for unusual classes.** YOLO-World drops from 0.329 (frequent classes) to 0.200 (rare
  classes). (In this 500-image sample, common classes score lower than rare ones; there are few rare-class objects,
  so these sub-scores are noisy.) For classes or image types that words describe badly, the app has find similar
  (§5.4) and training (§5.3).

**Combining both models in a mixed project** (`python -m eval.eval_routing`; African Wildlife test split, 227 images;
elephant and zebra are COCO classes, buffalo and rhino are not; YOLO11x and YOLO-World v2-x):

| Routing | mAP50-95 | mAP50 | elephant | zebra | buffalo | rhino |
|---|---|---|---|---|---|---|
| simple split (known → YOLO11, rest → YOLO-World) | 0.512 | 0.583 | 0.682 | **0.871** | 0.492 | 0.005 |
| YOLO-World for every class | **0.528** | **0.601** | **0.754** | 0.848 | **0.511** | 0.000 |
| **YOLO-World decides on overlaps (app)** | 0.524 | 0.595 | 0.717 | **0.871** | 0.507 | 0.000 |

The class columns are AP50-95. Letting YOLO-World decide on overlaps removed 20 contradicting YOLO11 boxes and 10
duplicate YOLO-World boxes. It is better than the simple split (+0.011 mAP50-95), mostly because there are fewer
false "elephants" (elephant AP 0.682 → 0.717). On this dataset, YOLO-World alone is still a little better (+0.005
overall; better on elephant, worse on zebra: 0.848 vs 0.871). I kept the app's method as the default because the
main reason to send known names to YOLO11 comes from COCO, where YOLO11x is clearly stronger (0.538 vs 0.480
mAP50-95). One mixed dataset with two known classes does not change that, but it shows that the difference is small.
The most important column is the last one: **no method based on class names finds rhinos** (AP ≈ 0), because
neither model recognises "rhino" from its name. Find similar and training close this gap (§5.3: 0.44 after 10
labelled images, 0.85 after 100).

### 5.2 Outlines: SAM vs. drawing polygons by hand

Up to 1,000 COCO objects (area ≥ 32² px). The clicks are simulated in the standard way for interactive
segmentation: the first click goes to the point inside the object that is farthest from its edge, and each next
click goes to the centre of the biggest wrong area. For the manual baseline I count the fewest polygon points a
perfect person would need for the same IoU. This is a lower limit and favours manual drawing. IoU is measured on the
stored polygon.

| Model | mIoU box prompt | mIoU 1 click (app rule) | 1 click (top score) | NoC@85 | NoC@90 | manual points@85 | click reduction |
|---|---|---|---|---|---|---|---|
| SAM 2.1-L (GPU default) | 0.837 | 0.713 | 0.711 | 3.67 | 5.70 | 8.4 | 2.3× |
| SAM 2.1-B | 0.834 | 0.707 | 0.705 | 4.03 | 6.02 | 8.4 | 2.1× |
| SAM 2.1-T | 0.821 | 0.658 | 0.653 | 4.16 | 6.21 | 8.4 | 2.0× |
| MobileSAM (CPU default) | 0.795 | 0.632 | 0.558 | 4.86 | 6.87 | 8.4 | 1.7× |

1,000 objects per model. NoC@k: number of clicks until IoU ≥ k % (at most 10). Click reduction = manual
points@85 / NoC@85.

**What this shows.**

* **A box is the best prompt**: 0.84 mIoU from one box with SAM 2.1-L. *Boxes → masks* uses exactly this, so turning
  the detector's boxes into outlines costs no clicks at all.
* **Clicking is 2.3× cheaper than drawing.** SAM 2.1-L reaches 85 % IoU in 3.7 clicks on average, while even a
  perfect person needs 8.4 polygon points for the same result. Real people need more points, so the real saving is
  bigger than this.
* **The whole-object rule only matters for the small model.** It raises MobileSAM's one-click mIoU from 0.558 to
  0.632. For SAM 2.1 the difference is tiny (0.711 vs 0.713), probably because SAM 2.1's top mask is already the
  whole object in most cases. I kept the rule because it did not hurt any of the four models.
* **Model size.** SAM 2.1-L is the most accurate and still fast (15 ms to read an image, 5 ms per click on the
  A6000), so it is the GPU default. MobileSAM keeps the CPU version usable.

### 5.3 Training and active learning (African Wildlife)

African Wildlife (Ultralytics; buffalo and rhino are not COCO classes). Two experiments:

**Finding the right training settings** (`eval/finetune_recipe.py`). Fifty random training images, YOLO11x, the
app's schedule, and one setting changed per run. The best epoch is picked on the **validation** split, so the test
split stays unseen. There is one run (seed) per setting, so only big differences mean something.

| Settings (50 images) | best val mAP50-95 (epoch) | last val mAP50-95 | training class loss first → last |
|---|---|---|---|
| Ultralytics defaults (auto lr 1.25·10⁻³, 3-epoch warmup, update every 64 images) | 0.459 (2) | 0.000 | 1.77 → 3.44 |
| auto lr, update every batch, 3-epoch warmup | 0.018 (1) | 0.001 | 1.77 → 3.28 |
| auto lr, warmup ≥ 100 steps | 0.520 (1) | 0.000 | 1.77 → 2.36 |
| auto lr, warmup ≥ 100 steps, frozen backbone | 0.516 (1) | 0.118 | 1.50 → 0.98 |
| lr 2·10⁻⁴, warmup ≥ 100 steps | 0.687 (4) | 0.339 | 1.77 → 0.76 |
| lr 10⁻⁴, warmup ≥ 100 steps | 0.776 (9) | 0.620 | 1.77 → 0.54 |
| **lr 5·10⁻⁵, warmup ≥ 100 steps (app settings)** | **0.786** (12) | **0.753** | 1.77 → 0.44 |

The learning rate is what matters. Every run with Ultralytics' automatic learning rate loses what the model knew,
no matter the warmup, the update size or the freezing. With a 25× smaller rate, training is stable. 10⁻⁴ and 5·10⁻⁵
reach about the same best score (a difference of 0.01 is within the noise of one run), but 5·10⁻⁵ *stays* there
(0.753 at the end vs 0.620). This matters in the app: there, the validation split is only 20 % of a few dozen
images, so picking the best epoch is unreliable. A stable run means it does not matter much which epoch is picked.

![Finding the training settings: validation mAP50-95 per epoch, 50 labelled images](../eval/results/finetune/recipe/recipe_k50.png)

**Learning curve** (`eval/finetune_curve.py`). The general models (no training) against YOLO11x trained with the
app's settings and freezing rule on k = 10, 25, 50, 100 and all 1,052 training images, scored on the unseen **test**
split. *Active learning* starts from the same 10 random images. After each round, the model trained so far ranks the
remaining images and the most uncertain ones are added. Both ways train in exactly the same way, so the only
difference is which images were labelled. Two things make these numbers a bit too good compared with the app: the
best epoch is picked on the dataset's 225 validation images (in the app, on 20 % of the user's own images), and the
learning rate was chosen on the validation split of the same dataset. The test split was never used for either
choice.

| Setting | mAP50-95 (test) | mAP50 (test) |
|---|---|---|
| COCO detector (YOLO11x), no training (can only output elephant and zebra) | 0.390 | 0.445 |
| YOLO-World v2-x, no training | 0.534 | 0.606 |
| trained, 10 images | 0.677 | 0.790 |
| trained, 25 images (random / active) | 0.765 / 0.761 | 0.897 / 0.879 |
| trained, 50 images (random / active) | 0.794 / 0.800 | 0.927 / 0.940 |
| trained, 100 images (random / active) | 0.816 / 0.824 | 0.956 / 0.953 |
| trained, all 1,052 images | **0.857** | **0.971** |

Per class (AP50-95, random order):

| Images | buffalo (new) | rhino (new) | elephant (COCO) | zebra (COCO) |
|---|---|---|---|---|
| 10 | 0.648 | 0.439 | 0.785 | 0.834 |
| 25 | 0.788 | 0.738 | 0.715 | 0.818 |
| 50 | 0.787 | 0.797 | 0.764 | 0.830 |
| 100 | 0.744 | 0.853 | 0.820 | 0.849 |
| 1,052 | 0.860 | 0.891 | 0.840 | 0.837 |

![Learning curve: suggestion quality vs. labelled images](../eval/results/finetune/wildlife/learning_curve.png)

**What this shows.**

* **Ten labelled images are already better than both general models** (0.677 vs 0.534 for YOLO-World and 0.390 for
  the COCO detector). With 100 images the trained model reaches 0.816, **95 % of what all 1,052 images give**
  (0.857), with less than a tenth of the labelling.
* **New classes are learnt, and known classes are mostly kept.** Rhino, which is not in COCO, goes from 0.44 to 0.85
  AP50-95 between 10 and 100 images (without training: 0.000). Elephant gets better than the COCO detector (0.688 →
  0.785 after 10 images). Zebra loses a little: 0.871 without training, 0.834 after 10 images, 0.849 after 100. With
  Ultralytics' automatic learning rate, the known classes were lost completely (see the settings test above); the
  low rate keeps them close to where they started.
* **Active learning gave no measurable gain here.** The differences to random order are below 0.01 mAP50-95 for
  every k (−0.004, +0.005, +0.007). With one run and one dataset, I cannot tell such a small difference from noise.
  I kept it as an option (it is a standard method, Settles, 2009, and costs the user nothing), but this test does
  not show a benefit, and I do not claim one.
* Single per-class values are noisy (buffalo drops from 0.79 to 0.74 between 50 and 100 images). One run can only
  support the overall trend.

### 5.4 Other kinds of images: find similar vs. class names

The professor's scope note asks for help on *any* kind of image and on *new* classes. I used four test sets:
animals (African Wildlife, test split), **medical** (brain tumour MRI), **documents** (signatures on scans) and
**products** (medical pills). All scores are on images that were never used as examples. *Class name* means
YOLO-World with the class name, which is what the app does for a name YOLO11 does not know. *Find similar* uses the
boxes of k random **training** images per class (3 random draws for each k). There is no training in either case.
Command: `python -m eval.eval_similar`, run once with the app's GPU models (YOLOE-11L, YOLO-World v2-x; RTX A6000;
`--out similar_gpu`) and once with its CPU models (YOLOE-11s, YOLO-World v2-s; my laptop CPU).

**GPU models (the app's default with a GPU):**

| Domain (dataset, test images) | Class name mAP50 | Find similar k = 1 | k = 5 | k = 10 |
|---|---|---|---|---|
| Animals (African Wildlife, 227) | 0.606 | 0.594 ± 0.071 | **0.708** ± 0.046 | 0.632 ± 0.023 |
| Medical, MRI (Brain Tumor, 121) | 0.000 | 0.599 ± 0.033 | 0.706 ± 0.033 | **0.709** ± 0.011 |
| Documents (Signature, 35) | 0.353 | 0.812 ± 0.026 | 0.846 ± 0.008 | **0.852** ± 0.015 |
| Products (Medical Pills, 23) | 0.832 | 0.849 ± 0.026 | 0.863 ± 0.005 | **0.868** ± 0.007 |

**CPU models (the app's default without a GPU):**

| Domain (dataset, test images) | Class name mAP50 | Find similar k = 1 | k = 5 | k = 10 |
|---|---|---|---|---|
| Animals (African Wildlife, 227) | 0.540 | 0.531 ± 0.047 | 0.635 ± 0.024 | **0.671** ± 0.027 |
| Medical, MRI (Brain Tumor, 121) | 0.000 | **0.634** ± 0.043 | 0.679 ± 0.024 | **0.691** ± 0.003 |
| Documents (Signature, 35) | 0.000 | 0.351 ± 0.112 | 0.542 ± 0.037 | **0.543** ± 0.016 |
| Products (Medical Pills, 23) | 0.731 | 0.788 ± 0.039 | 0.783 ± 0.014 | **0.796** ± 0.009 |

mAP50 on unseen images; average ± standard deviation over 3 random choices of the k example images per class.
mAP50-95 is in `eval/results/similar*/*/metrics.json`.

![Find similar vs. class name (GPU models; the class-name line for MRI lies on 0)](../eval/results/similar_gpu/plot.png)

**What this shows.**

* **Class names fail outside everyday photos.** On MRI scans, YOLO-World finds nothing with either model (0.000). On
  documents the small model finds nothing (its best signature guess had 0.8 % confidence), and the large one finds
  some signatures (0.353). On these image types, find similar is the help that works: 0.71 on MRI and 0.85 on
  documents with the GPU models.
* **One example is enough to start.** With one labelled image per class, find similar already reaches 0.60 (MRI)
  and 0.81 (documents) on the GPU, and 0.63 and 0.35 on the CPU. More examples mostly make it more stable: the
  spread between random choices gets smaller (GPU signatures ± 0.026 → ± 0.015, MRI ± 0.033 → ± 0.011). Averaging
  over images (§4.2) means the result depends less on which example the user happened to label first.
* **More examples do not always help.** On animals with the GPU model, k = 10 (0.632) is lower than k = 5 (0.708).
  With three draws per k, this is a real measured result, not noise I can explain away. A possible reason is that
  one averaged summary per class blurs classes that look very different from image to image. I did not test this.
* **Find similar also beats class names where names do work.** It is better than the class name on pills from
  k = 1, and on animals from k = 5 (GPU: 0.708 vs 0.606). On animals, one example is about as good as the name (GPU
  0.594 vs 0.606), so auto-label is still the right first step there, and find similar takes over once a few images
  are labelled.
* **The larger model is the better choice on a GPU.** It wins 9 of the 12 find-similar cells and all four
  class-name cells except MRI (0 for both). Of its three losses, two are within about one standard deviation.
* **No training is involved.** These gains come before any training and work from the first labelled image.
  Training (§5.3) is the next step: from about ten labelled images it improves the quality further (on the animals,
  0.790 mAP50 with YOLO11x after 10 images).

### 5.5 How much effort is saved? Manual vs. AI-assisted

**(a) Simulated person** (`eval/simulate_effort.py`, COCO val, boxes). For each image, a simulated person turns the
suggestions above the confidence slider into the correct answer with the cheapest edits: accept, adjust, change the
class, delete, or draw a missing object. In the manual case, the person draws every object. Counting actions needs
no assumptions. For time I use costs from the literature that are on purpose favourable to manual labelling (draw
7.0 s, Papadopoulos et al. 2017; check 1.6 s, Papadopoulos et al. 2016). Trying every confidence threshold showed
that 0.15 is best for both YOLO11n and YOLO11x, so that is the app's default slider value.

| Detector (dataset) | threshold | manual s/object | assisted s/object | time saved | speed-up | objects drawn by hand |
|---|---|---|---|---|---|---|
| YOLO11x (COCO, 3,400 objects) | 0.15 (app default) | 7.00 | 3.62 | **48.2 %** | 1.93× | 25.0 % |
| YOLO11n (COCO) | 0.15 (app default) | 7.00 | 4.44 | 36.6 % | 1.58× | 38.6 % |
| YOLO-World v2-x (LVIS, 6,728 objects) | 0.05 (best) | 7.00 | 5.44 | 22.3 % | 1.29× | 64.8 % |
| YOLO-World v2-x (LVIS) | 0.3 | 7.00 | 6.06 | 13.4 % | 1.15× | 81.4 % |

**What this shows.** On everyday classes, the AI almost halves the labelling time. With YOLO11x, three out of four
objects come from a suggestion (accepted, adjusted or relabelled), and the person draws the other 25 %. On LVIS's
1,203 classes the saving is smaller (22 %), because two thirds of the objects still have to be drawn, but it is
still positive at both thresholds. That gap is what find similar and training close for a user's own classes
(§5.3–5.4). The best threshold is also different in the two cases (0.15 vs 0.05). That is why the model check (§4.6)
recommends a threshold for each project instead of using one value for everything.

**(b) My own user study with the app's effort log.** I labelled 20 everyday photos (COCO val2017 images not used
anywhere else in this report, shuffled, `test_uploads/study_20.zip`) in one project in the GPU app. I switched
between Manual and AI-assisted mode in blocks (images 1–3 and 13–17 manual, 4–12 and 18–20 assisted). Active time
leaves out pauses longer than 30 s and time when the tab was hidden. The counting follows `app/services/effort_log.py`:
visits where nothing was labelled are ignored, several visits to one image are added up, and 2 images are left out
because in their manual visit I accepted suggestions that were made before I switched modes. Analysis:
`python -m eval.analyze_user_study --csv eval/results/user_study/sessions.csv` (bootstrap 95 % confidence intervals,
permutation test); results in `eval/results/user_study/`.

| Mode | images | objects | active s / object (95 % CI) | clicks / object | AI suggestions accepted |
|---|---|---|---|---|---|
| Manual | 6 | 49 | 8.77 (6.90–14.02) | 1.86 | – |
| AI-assisted | 12 | 137 | 2.12 (1.54–4.16) | 0.40 | 42 % |

With AI help I was **4.1× faster per object (75.8 % less time) and needed 4.6× fewer clicks** (permutation test
p = 0.0007 for time, 0.0005 for clicks). This is more than the 48.2 % of the simulation (§5.5a), and there are
reasons to be careful with it: there was one person (me, and I know the tool well); there were only 6 manual images;
in assisted mode, some classes of the accepted suggestions were added from the "also in this image" hints, so the
assisted images have more objects per image; and I did not compare the final labels with an independent correct
answer, so fast accepting may hide mistakes that a careful reviewer would fix. So the simulation (no person, exact
correct answers) and this study (real time, real clicks) give a range for the saving, not one exact number.

The 20 labelled images from this study are the exported dataset that I submit with this report
(`dataset/study_coco.zip`: COCO JSON, 20 images, 196 checked objects, 49 classes).

### 5.6 Where it fails

Each experiment saves the images with the most errors at the app's threshold (correct = blue, wrong = red,
missed = yellow): `eval/results/detection/*/failures/`, `eval/results/similar/*/failures/`. Typical failures:

* **Missed objects are the biggest remaining cost.** Even with YOLO11x at the app's threshold, 25 % of COCO objects
  get no usable suggestion and have to be drawn by hand (§5.5). The 12 worst images per model are in
  `eval/results/detection/*/failures/`.
* **Unusual class names:** YOLO-World drops from 0.329 on frequent to 0.200 on rare LVIS classes (§5.1). On MRI
  scans a class name finds nothing at all, and on documents only the large model finds some signatures (0.353
  mAP50, §5.4).
* **New classes with very few labels:** after training on 10 images, rhino only reaches 0.44 AP50-95, while the COCO
  classes are near 0.8 (§5.3). It takes about 25 labelled images to catch up.
* **Classes that look alike in find similar.** It compares how things look, not what they are. On African Wildlife,
  the worst images mix up the large grey animals: rhino ↔ elephant ↔ buffalo. For example, on `3 (209).jpg` (k = 5,
  threshold 0.3) all 3 rhinos are missed and 3 boxes called "elephant" are wrong. More examples per class, or
  training, separate them.
* **Where does the box end?** On signatures, many "errors" are one wrong box plus one miss of the *same* signature.
  The correct box includes the long pen stroke that leads into the signature, while the suggestion only covers the
  signature itself, so the IoU falls below 0.5 (`Frame_184.jpg`). This is a question of labelling rules, not a missed
  object. It also explains why mAP50-95 (≈ 0.26 at k = 5 and 10) is much lower than mAP50 (≈ 0.54) on that dataset.
  A team should agree on where a box ends in its labelling guidelines.

![Find similar failure: where the box ends on a signature (yellow = missed correct box, red = suggestion)](../eval/results/similar/signature/failures/03err_Frame_184.jpg)

* **Part masks:** one SAM click on an object with a busy texture can still select only a part. A second click or a
  box fixes it (NoC, §5.2).

## 6. Limitations

* **One user.** There are no accounts and no editing by several people at once. SQLite and one server process are
  fine for one person, not for a labelling team. The app is meant to run locally. For remote use, an optional access
  key (`ACCESS_KEY`) protects every request, but it is one shared password, not real user management.
* **Find similar needs one labelled example per class** and only compares how things look. It mixes up classes
  that look alike, and one unusual example gives a narrow picture of the class.
* **Class-name detection depends on the name.** It is weak for rare names and useless where the text model has no
  idea what the images show (documents, §5.4).
* **Without a GPU** labelling works, but training is slow (minutes per epoch). A GPU is recommended for training.
* **The user study** had one person (me), who knows the tool, only 6 manual images, and no independent check of the
  label quality. It shows how big the effect can be, not a general result. The simulation adds action counts that
  need no assumptions.
* **The test data** for the other image types comes from small public datasets (35–227 test images), so the numbers
  for each dataset are uncertain. I report how much they vary between random example choices.
* **Training, active learning and routing were tested on one dataset** (African Wildlife) with one run. The
  learning rate was chosen on that dataset's validation split, and the best epoch was picked on a bigger validation
  set than a user would have. So the learning curve is an optimistic estimate for a new project. No method based on
  class names finds rhinos; for such classes the app relies on find similar and training.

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
