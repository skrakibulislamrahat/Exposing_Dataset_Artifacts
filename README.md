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

Cropping reduced EfficientNet-B0's response to the strongest background edits by **49.4%**, yet its Messidor-2 ROC-AUC fell in all three runs. ResNet-18 was less sensitive to the background from the start, and its external results varied by seed. The internal APTOS scores warrant caution because 30 test images exactly matched a training or validation image. The external scores apply to the processed Messidor-2 images used here.

## Reproduce the results

These commands use the predictions and labels included in the repository. Run them from the repository root.

```bash
python -m pip install -r requirements.txt
python analysis/report_tables.py
python analysis/audit_predictions.py
```

The first script prints the dataset counts and external performance in Tables I and II of the report. The second checks the prediction metrics and background responses and writes paired bootstrap intervals to `analysis/independent_audit/`.

For image-level runs, [training.ipynb](training.ipynb) uses PyTorch 2.11.0, torchvision 0.26.0, OpenCV (`opencv-python`), `tqdm` and Jupyter. Set `APTOS_DIR` to the folder containing `train.csv` and `train_images/`. The defaults are `APTOS_2019/` for input and `training_output/` for checkpoints and logs. Matching the original external scores requires the original checkpoints, processed photographs (`MESSIDOR_IMAGE_DIR`) and adjudicated grades CSV (`MESSIDOR_GRADES`).

[APTOS 2019 dataset](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) · [Messidor-2 dataset](https://www.adcis.net/en/third-party/messidor2/)
