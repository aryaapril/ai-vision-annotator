# Find similar vs. text prompt (unseen images, no training)

mAP50 on the held-out split; find similar uses the boxes of k labelled train images per class (mean ± std over random draws).

| dataset | eval images | text prompt mAP50 | similar k=1 mAP50 | similar k=5 mAP50 | similar k=10 mAP50 |
|---|---|---|---|---|---|
| wildlife (animals) | 227 | 0.540 | 0.531 ± 0.047 | 0.635 ± 0.024 | 0.671 ± 0.027 |
| brain-tumor (medical (MRI)) | 121 | 0.000 | 0.634 ± 0.043 | 0.679 ± 0.024 | 0.691 ± 0.003 |
| signature (documents) | 35 | 0.000 | 0.351 ± 0.112 | 0.542 ± 0.037 | 0.543 ± 0.016 |
| medical-pills (products) | 23 | 0.731 | 0.788 ± 0.039 | 0.783 ± 0.014 | 0.796 ± 0.009 |
