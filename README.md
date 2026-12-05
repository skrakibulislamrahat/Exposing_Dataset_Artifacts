# Auditing Shortcut Learning from Dataset Artifacts in Diabetic Retinopathy Classification

SK Rakib Ul Islam Rahat · CS 7830 Machine Learning · Wright State University · Fall 2026

I compared ResNet-18 and EfficientNet-B0 trained on original and cropped APTOS retinal photographs. Cropping reduced EfficientNet-B0’s response to background edits by 49.4%, but its ROC-AUC on 1,744 processed Messidor-2 images fell from 0.6118 to 0.5722.

[Read the final project report (PDF)](report/CS7830_Report.pdf)

## Reproduce the results

Run from the repository root with the included predictions and labels.

```bash
python -m pip install -r requirements.txt
python analysis/report_tables.py
python analysis/audit_predictions.py
```

`report_tables.py` prints Tables I and II. `audit_predictions.py` checks the saved scores and writes the paired bootstrap intervals to `analysis/independent_audit/`.

## Training and image evaluation

[training.ipynb](training.ipynb) uses PyTorch 2.11.0, torchvision 0.26.0, OpenCV (`opencv-python`), `tqdm` and Jupyter. Set `APTOS_DIR` to the folder containing `train.csv` and `train_images/`. The defaults are `APTOS_2019/` for input and `training_output/` for checkpoints and logs.

To repeat the image-level evaluation, set `MESSIDOR_IMAGE_DIR` to the processed photographs and `MESSIDOR_GRADES` to the adjudicated grades CSV. Matching the original scores requires the same processed images and checkpoints.

[APTOS 2019 dataset](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) · [Messidor-2 dataset](https://www.adcis.net/en/third-party/messidor2/)
