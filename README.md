# Auditing Shortcut Learning from Dataset Artifacts in Diabetic Retinopathy Classification

SK Rakib Ul Islam Rahat · CS 7830 Machine Learning · Wright State University · Fall 2026

A retinal photograph often has a dark frame around the eye. If editing that frame changes a model's diabetic retinopathy (DR) score while the visible retina stays the same, the model is using a clue outside the retina. **Does cropping the frame during training help the model recognize DR in photographs from a different dataset?**

[Final project report (PDF)](report/CS7830_Report.pdf)

## Experiment

I compared two ImageNet-pretrained models, ResNet-18 and EfficientNet-B0. Each was fine-tuned on APTOS 2019 using either the original photographs (RAW) or the same photographs cropped around the retinal field (CLEAN). Each condition used the same split and three random seeds, for 12 runs. Grade 0 counted as no DR and any higher grade counted as DR.

I tested two things separately. First, I gave every model the same APTOS test photographs and changed only the pixels outside the estimated retinal field. I measured how much the predicted DR probability moved. Second, I tested how well each model ranked DR cases on 1,744 processed Messidor-2 photographs. Messidor-2 was held out of training and checkpoint selection.

![Two APTOS photographs before and after cropping, two processed Messidor-2 photographs, and examples of gray-background and peripheral-ring edits.](report/fundus-examples.jpg)

## Results

Each value is the mean over three seeds. A smaller response to the background edits means the prediction changed less. A higher external ROC-AUC means the model more often ranked a photograph with DR above one without DR.

| Model | Training images | Mean absolute change in DR probability after the strongest background edits | Messidor-2 ROC-AUC |
| --- | --- | ---: | ---: |
| ResNet-18 | Original | 0.0227 | 0.6347 |
| ResNet-18 | Cropped | 0.0204 | 0.6305 |
| EfficientNet-B0 | Original | 0.1477 | 0.6118 |
| EfficientNet-B0 | Cropped | 0.0748 | 0.5722 |

Cropping reduced EfficientNet-B0's response to the strongest background edits by **49.4%**, yet its Messidor-2 ROC-AUC fell in all three runs. After excluding 203 APTOS test photographs flagged as possible duplicates of training or validation images, the models still scored 0.9972–0.9986 AUC on the 347 remaining photographs. On processed Messidor-2, the RAW ResNet-18 model scored 0.502 AUC for grade 1 versus grade 0 and 0.933 for grade 3 versus grade 0.

## Reproduce the results

These commands use the predictions and labels included in the repository. Run them from the repository root.

```bash
python -m pip install -r requirements.txt
python analysis/report_tables.py
python analysis/audit_predictions.py
python analysis/image_audit.py
python analysis/test_set_comparison.py
```

The first two scripts reproduce the course model rows in Table II, check the background responses, and calculate the paired external AUC intervals. The published comparator in Table II comes from [Boumeshed et al.](https://doi.org/10.3390/diagnostics16213596).

The third script refits the background and dataset-source classifiers, checks for duplicates, and calculates the paired Grad-CAM results. Its inputs in `analysis/data/` include per-image measurements for both cohorts, the frozen APTOS background features, and ten binary retinal field masks drawn from the APTOS test set (two per original grade). The original photographs are available through the dataset providers below.

`test_set_comparison.py` reproduces Table III and the external AUCs by grade. To draw Figure 5, run `python analysis/test_set_comparison.py --figure grade_auc.png`.

For image-level runs, [training.ipynb](training.ipynb) uses PyTorch 2.11.0, torchvision 0.26.0, OpenCV (`opencv-python`), `tqdm` and Jupyter. Run it from the repository root. Set `APTOS_DIR` to the folder containing `train.csv` and `train_images/`. The notebook uses the saved split and writes checkpoints to `training_output/checkpoints/`. External inference also uses `MESSIDOR_IMAGE_DIR` and `MESSIDOR_GRADES`. Matching the original external scores requires the same checkpoints and processed photographs. Set `REBUILD_IMAGE_AUDIT=1` to regenerate measurements, then run `python analysis/image_audit.py --data training_output/image_audit`.

[APTOS 2019 dataset](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) · [Messidor-2 dataset](https://www.adcis.net/en/third-party/messidor2/)
