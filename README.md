<div align="center">

# Cloud-Type Classification from 180° All-Sky Images

**TU Berlin Machine Learning Hackathon**

![Held-out macro-F1](https://img.shields.io/badge/held--out_macro--F1-0.942-2f74b5) ![Accuracy](https://img.shields.io/badge/accuracy-95.0%25-2f74b5) ![Validation leaderboard](https://img.shields.io/badge/validation_leaderboard-98.15%25-1f9e8f) ![Networks trained](https://img.shields.io/badge/networks_trained-193-5f6b76) ![Compute](https://img.shields.io/badge/compute-15.8_GPU--hours-5f6b76)

<img src="docs/figures/banner.jpg" width="100%" alt="One sky per class with the image regions the model relies on">

<sub>Top row, one unlabelled test image per predicted class. Bottom row, where EfficientNetV2-M looks. Brighter means more influence.</sub>

</div>

## Summary

Cloud type controls how much sunlight reaches the ground, which matters for solar forecasting. We classify fisheye sky photos into seven cloud types from **1,381 labelled images**, scored by macro-F1.

- **Best model.** EfficientNetV2-M and DINOv3 ViT-L, three runs each, blended with equal weights, reach **macro-F1 0.942** (95% interval 0.921 to 0.958) and **95.0% accuracy** on images the models did not train on.
- **Scale.** 193 networks from eight model families in about four hours, on 15.8 GPU-hours.
- **What worked.** Blending model families and adding class frequencies back at prediction time. Of 12 single changes to EfficientNetV2-M, only self-training showed a gain.
- **Explainable.** Focus maps for seven models and three controlled tests show what the classifier relies on.

[Data](#data) | [Method](#method) | [Models and compute](#models-and-compute) | [Results](#results) | [Explainability](#explainability) | [Leaderboard](#leaderboard) | [Reproduce](#reproduce)

## Data

1,733 images (769 × 769) from one fixed 180° camera, with 1,381 for training, 175 for validation and 177 for testing, split by day. Only training labels are public.

<img src="docs/figures/examples.jpg" width="100%" alt="Ten random training images for each of the seven classes, with the number of labelled images">

**Figure 1. The seven classes.** Ten random training images per class, with the number of labelled images. Cb/Ns is cumulonimbus and nimbostratus, Sc/As is stratocumulus and altostratus, Cs/Ci is cirrostratus and cirrus, Ac/Cc is altocumulus and cirrocumulus.

## Method

| Step | Choice |
|---|---|
| **Validation** | 5 folds that keep visually similar images together ([`folds.csv`](data/folds.csv)), because dates were removed |
| **Input** | Full sky circle, 384 to 768 px, no crop |
| **Augmentation** | Any-angle rotation, flips, mild scale and brightness changes, Mixup 0.2 |
| **Training** | Class-balanced cross-entropy, label smoothing 0.1, AdamW, cosine schedule, EMA weights, mixed precision |
| **Model selection** | Fixed schedule, last epoch scored. No epoch is picked on validation data |
| **Prediction** | Average of 8 rotated or flipped views, then add the log class frequency |
| **Ensemble** | Equal weight per model group. No weights are tuned |

### Preprocessing

<img src="docs/figures/preprocessing.jpg" width="100%" alt="Six preprocessing methods applied to four skies, with the change in macro-F1 for each">

**Figure 2. Preprocessing we tested.** Each column is one method, with its change in macro-F1 against plain EfficientNetV2-M. None gave a clear gain, so **the best ensemble uses the original images**. Sky colour replaces RGB with red-blue ratio, brightness and local contrast, so its colours are not natural.

### Spherical input

<img src="docs/figures/healpix.jpg" width="100%" alt="Fisheye image split into eight HEALPix faces">

**Figure 3. The sky as a sphere.** The fisheye image is resampled onto eight HEALPix faces with equal-area pixels, so clouds near the horizon are not squeezed. Pale areas lie below the horizon and are masked. A SwinV2-T that reads these faces scores 0.909, against 0.915 for its twin on the flat image.

## Models and compute

We trained **193 networks** (168 in the cloud, 25 on a local GPU) from eight model families. Every score below is held-out, which means each image is predicted only by models that did not train on it. Intervals come from 2,000 bootstrap resamples of image groups.

**Table 1. The ten best models by held-out macro-F1.**

| # | Model | Input (px) | Macro-F1 | 95% interval | Accuracy | MCC | ROC-AUC |
|:-:|---|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | **EfficientNetV2-M ×3 + DINOv3 ViT-L ×3** (ensemble) | 480 to 704 | **0.942** | 0.921 to 0.958 | **95.0%** | 0.937 | 0.997 |
| 2 | The same plus six more models (ensemble) | 384 to 704 | 0.941 | 0.921 to 0.957 | 94.9% | 0.936 | 0.998 |
| 3 | EVA-02 Base † | 448 | 0.936 | 0.915 to 0.952 | 94.6% | 0.932 | 0.992 |
| 4 | EVA-02 Base with pseudo-labels † | 448 | 0.935 | 0.913 to 0.951 | 94.7% | 0.933 | 0.992 |
| 5 | EfficientNetV2-M, self-trained | 480 | 0.934 | 0.912 to 0.952 | 94.3% | 0.929 | 0.995 |
| 6 | DINOv2 Base † | 448 | 0.932 | 0.909 to 0.948 | 94.4% | 0.929 | 0.997 |
| 7 | EfficientNetV2-M at 704 px | 704 | 0.930 | 0.907 to 0.949 | 94.3% | 0.928 | 0.996 |
| 8 | DINOv3 ViT-L with LoRA (3 seeds) | 512 | 0.930 | 0.909 to 0.946 | 94.0% | 0.924 | 0.997 |
| 9 | SwinV2-B (3 seeds) | 512 | 0.929 | 0.907 to 0.946 | 94.1% | 0.926 | 0.996 |
| 10 | EfficientNetV2-M (2 seeds) | 480 | 0.929 | 0.905 to 0.946 | 93.8% | 0.922 | 0.995 |

<sub>† Trained on the local GPU with a separate set of grouped folds and scored with the same decision rule. Self-trained scores may be slightly optimistic. The frozen ResNet50 baseline scores 0.881. Figure 5 shows the wider field, and every model is in <a href="results/tables/all_models.csv"><code>all_models.csv</code></a>.</sub>

<img src="docs/figures/compute.png" width="100%" alt="Training time against score for 24 cloud runs, training hours by GPU, and cloud jobs launched over time">

**Figure 4. Runs and compute.** (a) Every cloud run with all 5 folds and a logged time. Slower runs did not score higher. Times come from different GPUs, so compare them loosely. (b) Logged training hours. (c) Cloud jobs launched during the afternoon.

| GPU | Where | Hours | Used for |
|---|---|:-:|---|
| H200 | Hugging Face Jobs | 5.1 | DINOv3, self-training, preprocessing tests, fisheye views, SwinV2-B |
| A100 | Hugging Face Jobs | 4.0 | First run of every base model |
| L40S | Hugging Face Jobs | 3.4 | EfficientNetV2-M variants, SwinV2-B |
| RTX PRO 6000 | Hugging Face Jobs | 0.4 | Two preprocessing runs |
| RTX 5070 Ti | Local PC | 2.8 | EVA-02 Base, DINOv2, ConvNeXt-S, frozen features |

Of 83 cloud jobs, 39 completed, 34 were cancelled and 10 failed. Hours are logged training time, without setup, cancelled or failed jobs. One extra self-training seed ran on a Nebius H100 (36 minutes) and is not part of any score or total here. The cloud runs used PyTorch 2.9.1 and timm 1.0.21.

## Results

<img src="docs/figures/results.png" width="100%" alt="Held-out macro-F1 of 18 models with confidence intervals, and the confusion matrix of the best ensemble">

**Figure 5. Model comparison.** (a) Held-out macro-F1 with 95% intervals. The top ensembles are statistically tied. (b) Confusion matrix of the best ensemble. The largest confusion is Sc/As taken for Stratus.

### What helped

<img src="docs/figures/gains.png" width="100%" alt="Effect of single changes, blend size and the class-frequency step">

**Figure 6. Sources of gain.** (a) Twelve single changes to EfficientNetV2-M, in points of macro-F1 against seed 0. The exposure fix covers 4 of 5 folds. (b) Every equal-weight blend of seven model families. The line is the mean. (c) Training is class-balanced, so adding the real class frequencies back at prediction time helps every model shown.

<img src="docs/figures/transfer.png" width="100%" alt="Frozen features against fine-tuning, score on each fold, and self-training gain by class">

**Figure 7. What training adds.** (a) Fine-tuning lifts every backbone by 3 to 9 points over a linear classifier on its frozen features. (b) Each dot is one fold and the bar is their mean. (c) Self-training on the unlabelled images helps the rain-cloud class most, by 2.9 points.

### Training

<img src="docs/figures/training.png" width="100%" alt="Validation macro-F1 per epoch for eight models">

**Figure 8. Validation score by epoch.** The line is the mean over logged folds and the band spans the lowest to the highest fold. Grey lines are the other models. Most of the gain comes in the first third of training. Scores are before the class-frequency step and view averaging.

<img src="docs/figures/loss.png" width="100%" alt="Training and validation loss for eight models">

**Figure 9. Loss by epoch.** Training loss is higher than validation loss because it includes Mixup and label smoothing.

### By class

<img src="docs/figures/agreement.png" width="100%" alt="F1 by class and model, and correlation of errors between models">

**Figure 10. Classes and agreement.** (a) F1 by class for the best ensemble and ten model families. (b) Correlation of errors between models. A lower value makes a better blend partner.

<img src="docs/figures/roc_pr.png" width="100%" alt="ROC and precision-recall curves for each class">

**Figure 11. ROC and precision-recall by class.** Blue is the best ensemble and grey are single models. Axes are zoomed.

### When to trust it

<img src="docs/figures/reliability.png" width="100%" alt="Score by class, calibration, and error rate when unsure images are skipped">

**Figure 12. Reliability of the best ensemble.** (a) Rare classes have the widest intervals. (b) The ensemble is underconfident, so it is right more often than it claims. Dot size shows the number of images. (c) Answering only the most confident 80% of images cuts the error rate from 5.0% to 1.4%.

## Explainability

<img src="docs/figures/model_focus.jpg" width="100%" alt="Grad-CAM focus maps of seven models on one sky per class">

**Figure 13. Focus of seven models on the same skies.** Grad-CAM for held-out images that all seven classify correctly, one per class with median confidence. Brighter means more influence. The percentage is the share of focus inside the top 10% of the sky, averaged over 1,196 images.

- **The EfficientNets give the clearest maps.** 58 to 59% of their focus sits in a tenth of the sky.
- **EVA-02 ViT-L is almost uniform** (16%). Grad-CAM suits this transformer poorly, so its map says little about what it uses.
- **A clear map is not proof of good reasoning.** On the plain clear and Stratus skies here, the EfficientNets light up around the camera mast.

<img src="docs/figures/explainability.jpg" width="100%" alt="Image edits, their effect on the score, the raindrop test, and confidence as the sky is revealed">

**Figure 14. Tests on EfficientNetV2-M.** (a) Layout and texture matter more than colour. (b) Real raindrops added to Stratus skies raise the rain-cloud probability from 7.0% to 37.6%. Blank blobs of the same shape barely do. (c) Showing only the 10% of sky the model ranks highest gives 69% confidence, against 25% for a random 10%.

<img src="docs/figures/geography.png" width="100%" alt="Model focus by angle from overhead for each class">

**Figure 15. Where the model looks, by angle from overhead.** A value of 1 means average focus.

<p align="center"><img src="docs/figures/faithfulness.png" width="70%" alt="Faithfulness of thirteen explanation methods and controls"></p>

**Figure 16. Which explanation method is most faithful.** Tested on 14 held-out skies with an early ResNet50 model, so the order among the top methods is uncertain.

## Leaderboard

<img src="docs/figures/leaderboard.png" width="100%" alt="Held-out score against leaderboard score, and all uploads over time">

**Figure 17. Public validation set.** (a) Held-out score does not reliably rank uploads. (b) Best score after each upload.

Our best upload reached **98.15%**, but treat it with care. The set has only 175 images, and that file was picked from 1,585 candidate blends using feedback from earlier uploads. It scores 0.935 held-out. **The 0.942 held-out score is the fairer estimate.** Test scores were not available when this was written. The score of every upload is in [`uploads.csv`](results/tables/uploads.csv).

## Reproduce

```bash
pip install -r requirements.txt

# Recompute every score and redraw the figures (no GPU needed)
python src/readme_assets.py

# Train one model, 5 folds
python src/train.py --config configs/d_effnetv2_m.json --data data --out out --seed 0
```

Held-out predictions of 30 models are in [`results/predictions.npz`](results/predictions.npz), so every score here can be recomputed. The dataset is not included. Place it in `data/skyclass-dataset/` to train, or to redraw the figures that show photos. Model weights (about 12 GB) are stored privately, so set `"repo"` to `null` in a config to train without uploading.

| Path | Content |
|---|---|
| [`src/`](src) | Trainer, preprocessing, scoring and [figure code](src/figures.py) |
| [`configs/`](configs) | One file per base model, named like the run |
| [`experiments/`](experiments) | Trainers and configs for the follow-up experiments (input size and loss, preprocessing, self-training, fisheye views) and the local GPU runs |
| [`explainability/`](explainability) | Attribution methods, with faithfulness and shortcut tests |
| [`data/`](data) | Fold assignment and sample submission |
| [`results/`](results) | Held-out predictions and the tables behind every figure |
| [`docs/figures/`](docs/figures) | The figures shown here |

## Limitations

- **Folds are a stand-in.** The official split is by day, but dates were removed. We group similar images instead, so held-out scores may be optimistic.
- **Many models, one set of labels.** We compared many blends on the same 1,381 images, which adds mild optimism to the best one.
- **Label ambiguity.** In 42 of the 69 remaining errors, at least 8 of 10 model families give the same answer and it is not the label. We have no second set of labels to confirm which is right.
- **Raindrops.** Drops on the camera dome push the model towards rain clouds.
- **One camera, one site.** Nothing here shows that the models transfer to another location.
- **HEALPix model.** It assumes an ideal equidistant lens and is not a reproduction of HEAL-SWIN.

## References

- Siméoni et al. *DINOv3.* 2025.
- Tan & Le. *EfficientNetV2: Smaller Models and Faster Training.* ICML 2021.
- Fang et al. *EVA-02: A Visual Representation for Neon Genesis.* 2023.
- Liu et al. *Swin Transformer V2.* CVPR 2022.
- Liu et al. *A ConvNet for the 2020s.* CVPR 2022.
- Carlsson et al. *HEAL-SWIN: A Vision Transformer on the Sphere.* CVPR 2024.
- Menon et al. *Long-Tail Learning via Logit Adjustment.* ICLR 2021.
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.

> **Note** The images come from the 180° sky camera of the Chair of Lighting Technology at TU Berlin and belong to the hackathon organisers.
