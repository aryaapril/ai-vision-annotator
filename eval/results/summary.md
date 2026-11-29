# Evaluation summary

Profile: (rebuilt from existing results) · generated 2026-11-29 13:32

Environment: `{"python": "3.12.3", "torch": "2.15.0+cu132", "ultralytics": "8.4.219", "device": "cuda:0", "gpu": "NVIDIA RTX A6000", "cpu": "x86_64", "time": "2026-11-29 13:32:09"}`

## Detection (pre-labelling quality)

| dataset | engine | model | images | mAP50-95 | mAP50 | APr | APc | APf | ms/img | device |
|---|---|---|---|---|---|---|---|---|---|---|
| coco_val500 | detector | yolo11l.pt | 500 | 0.521 | 0.682 |  |  |  | 13 | NVIDIA RTX A6000 |
| coco_val500 | detector | yolo11m.pt | 500 | 0.504 | 0.665 |  |  |  | 10 | NVIDIA RTX A6000 |
| coco_val500 | detector | yolo11n.pt | 500 | 0.387 | 0.540 |  |  |  | 11 | NVIDIA RTX A6000 |
| coco_val500 | detector | yolo11s.pt | 500 | 0.454 | 0.614 |  |  |  | 9 | NVIDIA RTX A6000 |
| coco_val500 | detector | yolo11x.pt | 500 | 0.538 | 0.701 |  |  |  | 13 | NVIDIA RTX A6000 |
| coco_val500 | open_vocab | yolov8s-worldv2.pt | 500 | 0.390 | 0.536 |  |  |  | 11 | NVIDIA RTX A6000 |
| coco_val500 | open_vocab | yolov8x-worldv2.pt | 500 | 0.480 | 0.637 |  |  |  | 11 | NVIDIA RTX A6000 |
| lvis_val500 | detector | yolo11x.pt | 500 | 0.087 | 0.110 | 0.000 | 0.000 | 0.114 | 13 | NVIDIA RTX A6000 |
| lvis_val500 | open_vocab | yolov8s-worldv2.pt | 500 | 0.203 | 0.294 | 0.082 | 0.146 | 0.222 | 13 | NVIDIA RTX A6000 |
| lvis_val500 | open_vocab | yolov8x-worldv2.pt | 500 | 0.288 | 0.381 | 0.200 | 0.146 | 0.329 | 13 | NVIDIA RTX A6000 |

APr/APc/APf: LVIS rare/common/frequent classes (federated protocol, see eval_detection.py).

## Segmentation (SAM click-to-segment vs manual polygons)

| model | instances | mIoU box | mIoU 1 click | 1 click (argmax) | NoC@85 | NoC@90 | manual vertices@85 | click reduction@85 | encode ms | decode ms |
|---|---|---|---|---|---|---|---|---|---|---|
| mobile_sam.pt | 1000 | 0.795 | 0.632 | 0.558 | 4.86 | 6.87 | 8.4 | 1.7x | 9 | 3.9 |
| sam2.1_b.pt | 1000 | 0.834 | 0.707 | 0.705 | 4.03 | 6.02 | 8.4 | 2.1x | 10 | 4.7 |
| sam2.1_l.pt | 1000 | 0.837 | 0.713 | 0.711 | 3.67 | 5.70 | 8.4 | 2.3x | 15 | 5.2 |
| sam2.1_t.pt | 1000 | 0.821 | 0.658 | 0.653 | 4.16 | 6.21 | 8.4 | 2.0x | 7 | 4.4 |

NoC@k: clicks until IoU >= k% (max 10). Manual vertices: fewest polygon points a perfect annotator needs for the same IoU.

## Effort saved (simulated annotator, boxes)

| run | setting | threshold | objects | manual s/obj | assisted s/obj | time saved % | speed-up | drawn by hand % |
|---|---|---|---|---|---|---|---|---|
| coco_val500_detector_yolo11n | app default | 0.3 | 3400 | 7.00 | 4.64 | 33.7 | 1.51x | 49.3 |
| coco_val500_detector_yolo11n | best | 0.15 | 3400 | 7.00 | 4.44 | 36.6 | 1.58x | 38.6 |
| coco_val500_detector_yolo11x | app default | 0.3 | 3400 | 7.00 | 3.77 | 46.1 | 1.86x | 33.0 |
| coco_val500_detector_yolo11x | best | 0.15 | 3400 | 7.00 | 3.62 | 48.2 | 1.93x | 25.0 |
| lvis_val500_open_vocab_yolov8x-worldv2 | app default | 0.3 | 6728 | 7.00 | 6.06 | 13.4 | 1.15x | 81.4 |
| lvis_val500_open_vocab_yolov8x-worldv2 | best | 0.05 | 6728 | 7.00 | 5.44 | 22.3 | 1.29x | 64.8 |

## Fine-tuning recipe check (50 labelled images, yolo11x, val split)

| recipe | best val mAP50-95 | best epoch | last val mAP50-95 | epochs run | cls loss first -> last | minutes |
|---|---|---|---|---|---|---|
| ultralytics_warmup | 0.018 | 1 | 0.001 | 36 | 1.77 -> 3.28 | 2.3 |
| app | 0.520 | 1 | 0.000 | 36 | 1.77 -> 2.36 | 2.1 |
| app_low_lr | 0.687 | 4 | 0.339 | 39 | 1.77 -> 0.76 | 2.4 |
| app_frozen | 0.516 | 1 | 0.118 | 36 | 1.50 -> 0.98 | 1.9 |
| ultralytics_default | 0.459 | 2 | 0.000 | 37 | 1.77 -> 3.44 | 2.2 |
| app_lr_1e-4 | 0.776 | 9 | 0.620 | 44 | 1.77 -> 0.54 | 2.9 |
| app_lr_5e-5 | 0.786 | 12 | 0.753 | 47 | 1.77 -> 0.44 | 3.3 |

![](finetune/recipe/recipe_k50.png)

## Fine-tuning case study (African Wildlife, test split)

Protocol: test-split/recipe-3 (AdamW lr 5e-5, warmup >= 100 steps, app freeze rule). Random selection vs active learning; per-class columns are AP50-95.

| setting | mAP50-95 | mAP50 | buffalo | elephant | rhino | zebra |
|---|---|---|---|---|---|---|
| COCO detector (zero-shot) | 0.390 | 0.445 | 0.000 | 0.688 | 0.000 | 0.871 |
| YOLO-World (zero-shot) | 0.534 | 0.606 | 0.523 | 0.761 | 0.000 | 0.853 |
| random · 10 images · frozen backbone | 0.677 | 0.790 | 0.648 | 0.785 | 0.439 | 0.834 |
| random · 25 images · frozen backbone | 0.765 | 0.897 | 0.788 | 0.715 | 0.738 | 0.818 |
| random · 50 images | 0.794 | 0.927 | 0.787 | 0.764 | 0.797 | 0.830 |
| random · 100 images | 0.816 | 0.956 | 0.744 | 0.820 | 0.853 | 0.849 |
| random · 1052 images | 0.857 | 0.971 | 0.860 | 0.840 | 0.891 | 0.837 |
| uncertainty · 10 images · frozen backbone | 0.677 | 0.790 | 0.648 | 0.785 | 0.439 | 0.834 |
| uncertainty · 25 images · frozen backbone | 0.761 | 0.879 | 0.699 | 0.813 | 0.697 | 0.835 |
| uncertainty · 50 images | 0.800 | 0.940 | 0.818 | 0.764 | 0.810 | 0.808 |
| uncertainty · 100 images | 0.824 | 0.953 | 0.724 | 0.840 | 0.872 | 0.859 |

![](finetune/wildlife/learning_curve.png)

## Find similar vs. text prompt (unseen images, no training)



mAP50 on the held-out split; find similar uses the boxes of k labelled train images per class (mean ± std over random draws).



| dataset | eval images | text prompt mAP50 | similar k=1 mAP50 | similar k=5 mAP50 | similar k=10 mAP50 |

|---|---|---|---|---|---|

| wildlife (animals) | 227 | 0.540 | 0.531 ± 0.047 | 0.635 ± 0.024 | 0.671 ± 0.027 |

| brain-tumor (medical (MRI)) | 121 | 0.000 | 0.634 ± 0.043 | 0.679 ± 0.024 | 0.691 ± 0.003 |

| signature (documents) | 35 | 0.000 | 0.351 ± 0.112 | 0.542 ± 0.037 | 0.543 ± 0.016 |

| medical-pills (products) | 23 | 0.731 | 0.788 ± 0.039 | 0.783 ± 0.014 | 0.796 ± 0.009 |


![](similar/plot.png)
