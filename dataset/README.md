# Exported dataset (deliverable 4)

`study_coco.zip` is a dataset labelled with this app and exported unchanged from it (*Export → COCO JSON, only
images marked done*). It is the user-study project of the report (§5.5b).

* **Format:** COCO JSON (`annotations.json`, boxes and polygons) with the 20 images in `images/` and an export
  `README.md`.
* **Content:** 20 images, 196 verified objects, 49 classes (project classes plus classes added from the app's
  "also in this image" hints). Only accepted annotations are included; unreviewed AI suggestions are not.
* **Labels:** made in this app, partly by hand (Manual mode) and partly by accepting and correcting AI suggestions
  (AI-assisted mode). They were not checked against an independent ground truth.
* **Images:** from COCO val2017 (Lin et al., 2014), used under their Flickr licences as listed in the COCO dataset;
  the COCO annotations are CC BY 4.0. The labels in this zip are new and were not copied from COCO.
