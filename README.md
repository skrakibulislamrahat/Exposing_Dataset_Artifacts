# Auditing Shortcut Learning from Dataset Artifacts in Diabetic Retinopathy Classification

SK Rakib Ul Islam Rahat · CS 7830 Machine Learning · Wright State University · Fall 2026

Does cropping away the dark frame of a retinal photograph help a classifier recognize diabetic retinopathy on a different dataset? I compared ResNet-18 and EfficientNet-B0 with original and cropped APTOS images, then evaluated both conditions on the same 1,744 processed Messidor-2 photographs. Cropping reduced EfficientNet-B0’s response to background edits by 49.4%, but its external ROC-AUC fell from 0.6118 to 0.5722.

[Read the final project report (PDF)](report/CS7830_Report.pdf)

## Reproduce the results

From the repository root, run the following with Python. The saved model scores and labels are included.

```bash
python -m pip install -r requirements.txt
python analysis/report_tables.py
python analysis/audit_predictions.py
```

The first script prints the dataset counts and the accuracy, F1 and ROC-AUC in the report. It calculates each metric per seed before averaging. The second checks 72 performance metrics and 12 background-sensitivity measurements, then estimates the uncertainty in the external ROC-AUC change using 10,000 paired bootstrap samples. It writes two CSV files under `analysis/independent_audit/`.

## Training and image evaluation

[training.ipynb](training.ipynb) contains the image preprocessing, model training, checkpoint selection, and image-level evaluation code. To train, install `torch`, `torchvision`, `opencv-python`, `tqdm`, and Jupyter in addition to the analysis requirements. The original training runs used PyTorch 2.11.0 and torchvision 0.26.0. Set `APTOS_DIR` to the directory containing `train.csv` and `train_images/`, or place that directory at `APTOS_2019/` next to the notebook. Checkpoints and logs are written to `training_output/` by default.

The optional external evaluation uses `MESSIDOR_IMAGE_DIR` for the processed photographs and `MESSIDOR_GRADES` for the adjudicated grading CSV. Reproducing the original image-level scores requires the same processed images and checkpoints. The included CPU analysis works directly from the saved predictions. Reference [1] in the report identifies their source.

[APTOS 2019 dataset](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) · [Messidor-2 dataset](https://www.adcis.net/en/third-party/messidor2/)
