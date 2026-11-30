# Find similar vs. text prompt (unseen images, no training)

mAP50 on the held-out split; find similar uses the boxes of k labelled train images per class (mean ± std over random draws).

| dataset | eval images | text prompt mAP50 | similar k=1 mAP50 | similar k=5 mAP50 | similar k=10 mAP50 |
|---|---|---|---|---|---|
| wildlife (animals) | 227 | 0.606 | 0.594 ± 0.071 | 0.708 ± 0.046 | 0.632 ± 0.023 |
| brain-tumor (medical (MRI)) | 121 | 0.000 | 0.599 ± 0.033 | 0.706 ± 0.033 | 0.709 ± 0.011 |
| signature (documents) | 35 | 0.353 | 0.812 ± 0.026 | 0.846 ± 0.008 | 0.852 ± 0.015 |
| medical-pills (products) | 23 | 0.832 | 0.849 ± 0.026 | 0.863 ± 0.005 | 0.868 ± 0.007 |
