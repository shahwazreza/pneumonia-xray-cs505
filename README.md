# Pneumonia detection in pediatric chest X-rays: handcrafted features vs. transfer learning under dataset shift

CS505 (Data Mining) final project by **Reza Shahwaz** (S02054823) and **Dillen Risher** (S02051767),
undergraduate students at Southeast Missouri State University. We compare classical data-mining pipelines (HOG / LBP /
PCA features with logistic regression, RBF-SVM, random forest and XGBoost) against CNNs
(a small CNN, ResNet-18 from scratch, ImageNet-pretrained ResNet-18) on
[PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2), and we analyse why every model loses
performance between the validation and the test split.

Everything runs on a CPU; no GPU is needed.

## Results at a glance

Test split (624 images), threshold chosen on the validation split; deep models are mean ± SD over 3 seeds.

| Model | Test AUC | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| RBF-SVM on HOG+LBP (best of 16 classical) | 0.974 | 0.883 | 0.995 | 0.697 |
| Small CNN (0.29 M params) | 0.988 ± 0.002 | 0.943 ± 0.023 | 0.992 ± 0.003 | 0.860 ± 0.064 |
| ResNet-18, from scratch | 0.985 ± 0.001 | 0.924 ± 0.019 | 0.991 ± 0.006 | 0.813 ± 0.060 |
| ResNet-18, ImageNet-pretrained | 0.989 ± 0.005 | 0.933 ± 0.024 | 0.991 ± 0.006 | 0.836 ± 0.074 |
| Deep ensemble (9 models) | 0.990 | 0.954 | 0.990 | 0.893 |

Main findings

* Deep models beat the best handcrafted pipeline (ΔAUC +0.017, 95% CI [0.008, 0.027]); ImageNet
  pretraining does not beat training from scratch significantly, and a 0.29 M-parameter CNN is enough.
* Every model scores validation AUC ≥ 0.996 but makes many false positives on test. Adversarial
  validation shows a covariate shift between train and test that is strongest for normal images
  (split-discrimination AUC 0.75 vs. 0.49 for the train/val control), on top of a prevalence drop
  from 74.2% to 62.5% pneumonia.
* The near-separable validation split leaves the decision threshold almost unconstrained. EM label-shift
  correction does not fix it; re-selecting the threshold on 50–100 labeled test-site images recovers most
  of the gap to the oracle threshold.

Ablations of the pretrained ResNet-18 (one factor at a time):

| Setting | Val AUC | Test AUC | Accuracy | Specificity | Accuracy @ 0.5 |
|---|---|---|---|---|---|
| Reference (64 px, augmentation, class weighting) | 0.998 | 0.989 ± 0.005 | 0.933 ± 0.024 | 0.836 ± 0.074 | 0.943 ± 0.015 |
| No augmentation | 0.998 | 0.975 ± 0.011 | 0.907 ± 0.027 | 0.772 ± 0.086 | 0.890 ± 0.021 |
| No class weighting | 0.998 | 0.990 ± 0.000 | 0.932 ± 0.022 | 0.828 ± 0.059 | 0.924 ± 0.017 |
| 128 px input (1 seed) | 0.999 | 0.993 | 0.965 | 0.919 | 0.963 |

All numbers are generated into `results/summary.md` by `python -m src.evaluate`.

## Repository layout

```
src/
  common.py     paths, data loading, metrics, bootstrap CI, McNemar, bookkeeping
  style.py      figure style (print-safe, colour-vision-deficiency-checked palette)
  eda.py        class balance, example images, pipeline schematic, t-SNE of HOG features
  features.py   HOG, LBP and pixel descriptors (cached)
  classical.py  16 classical models, 5-fold stratified CV grid search on train
  deep.py       small CNN / ResNet-18 (scratch, ImageNet) training, 3 seeds, ablations
  shift.py      adversarial validation (train vs val / test, overall and per class)
  gradcam.py    Grad-CAM saliency maps and a central-region saliency check
  evaluate.py   tables, bootstrap CIs, paired tests, label-shift EM, all result figures
results/        CSV/JSON tables, per-model predictions, training histories, summary.md
figures/        every figure in the report (PNG + PDF)
run_all.sh      reproduces every number and figure
```

## How to reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # CPU PyTorch is enough
./run_all.sh                             # ~3.5 h on a 4-core laptop CPU; downloads the data (~100 MB)
```

Individual steps:

```bash
python -m src.eda
python -m src.classical
python -m src.shift
python -m src.deep --config small_cnn resnet18_scratch resnet18_imagenet --seeds 0 1 2
python -m src.deep --config abl_imagenet_noaug abl_imagenet_noweight --seeds 0 1 2
python -m src.deep --config abl_imagenet_128px --seeds 0     # 4x the compute: one seed
python -m src.gradcam                                             # 64 px model
python -m src.gradcam --run abl_imagenet_128px_s0 --layer layer3  # 128 px model, figure in the report
python -m src.evaluate        # writes results/summary.md and the result figures
python -m src.deep --list     # show every training configuration
```

## Protocol

* Official MedMNIST splits: train 4,708 / val 524 / test 624. Train and validation are a random
  9:1 split of the source training set; the test split is the source dataset's held-out test set.
* Classical hyper-parameters: 5-fold stratified CV on the training split (ROC-AUC).
* Deep models: AdamW, one-cycle cosine schedule, 15 epochs, batch 64, class-weighted BCE,
  affine + intensity augmentation (no horizontal flips), checkpoint with the best validation AUC,
  seeds 0, 1, 2.
* Decision threshold: Youden's J on the validation split. The test split is used only for reporting.
* Uncertainty: mean ± SD over seeds, 2,000-sample bootstrap 95% CIs, paired bootstrap for AUC
  differences, exact McNemar test for paired accuracy.

## Data and ethics

PneumoniaMNIST is an open-access, de-identified derivative of the pediatric chest X-ray
dataset of Kermany et al. (Cell, 2018), distributed under CC BY 4.0. Data are downloaded
automatically by `medmnist`; no data are stored in this repository.

## Citation of the data

* J. Yang et al., "MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical
  image classification," *Scientific Data*, 10(41), 2023.
* D. S. Kermany et al., "Identifying medical diagnoses and treatable diseases by image-based
  deep learning," *Cell*, 172(5):1122-1131, 2018.
