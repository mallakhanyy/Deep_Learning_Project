# Arabic Handwritten Letter Classification: Paper Reimplementation, Baseline and Improved CNN

TensorFlow/Keras reimplementation of **Wagaa, Kallel & Mellouli (2022), "Improved Arabic Alphabet Characters Classification Using Convolutional Neural Networks (CNN)", *Computational Intelligence and Neuroscience*, 2022, 1-16**, trained on a **different public dataset (AHAWP)**, compared with a simple **MLP baseline** and with our own **improved CNN**.

- Paper (open access): https://pmc.ncbi.nlm.nih.gov/articles/PMC8767385/
- Paper DOI: https://doi.org/10.1155/2022/9965426
- Paper dataset (AHCD, 28 classes): https://data.mendeley.com/datasets/2h76672znt/1 is **not** AHCD. AHCD is the Arabic Handwritten Characters Dataset (16,800 images, 28 classes, 60 participants) used by the paper. Download it from its public source (Kaggle: `mloey1/ahcd1`) and attach it to the Kaggle notebook.
- Our dataset (AHAWP, isolated alphabets): https://data.mendeley.com/datasets/2h76672znt/1 (DOI 10.17632/2h76672znt.1, licence CC BY-NC 3.0)
- Repository: https://github.com/mallakhanyy/Deep_Learning_Project

> Team: **College Team**. Course: Deep Learning. Report: `Final_Report_Arabic_Handwriting_CNN.pdf`. Slides: `Arabic_Handwriting_CNN_Presentation.pptx`.

---

## 1. What this project does

1. **Reproduces the paper's CNN** (2 x Conv16, MaxPool, 2 x Conv32, MaxPool, Dense 128/64, ELU, dropout 0.6, Adam 0.001, batch 16, 40 epochs) in TensorFlow/Keras.
2. **Applies it to a new public dataset (AHAWP)** that belongs to the same task (isolated Arabic letter recognition).
3. **Trains a simple MLP baseline** with concepts from the course.
4. **Proposes an improved CNN** (batch normalisation, GlobalAveragePooling, L2, in-model augmentation, Nadam, learning-rate schedule).
5. **Runs the improved CNN on the paper's own dataset (AHCD)** for a like-for-like comparison with the paper's published numbers.
6. Compares everything in one table and explains the differences.

The task is isolated letter classification, not OCR of words or sentences.

---

## 2. Final results

All numbers are real outputs of the notebooks. The "3 seeds" rows are the **mean of seeds 1, 2, 3**. No seed was chosen using the test set, and no model was tuned on test errors. The test split was read once per model.

### 2.1 AHCD (paper's dataset, 28 classes, official test = 3,360)

| Model | Seeds | Val acc | Test acc | Std (test) | Note |
|---|---|---|---|---|---|
| Paper (published, Adam) | - | - | 96.66% | - | Table 4 of the paper |
| Paper (published, Nadam) | - | - | 96.73% | - | Table 4 of the paper |
| Paper CNN (our reimplementation) | 3 | 91.68% | 92.62% | 0.38 pp | seeds: 92.08 / 92.83 / 92.95 |
| **Improved CNN (ours)** | 3 | 97.69% | **97.89%** | 0.21 pp | seeds: 98.04 / 98.04 / 97.59 |

The improved CNN is **+1.23 pp above the paper's Adam result** and +5.3 pp above our own paper-CNN reproduction.

### 2.2 AHAWP (our dataset, 18 classes, test = 2,211)

| Model | Seeds | Val acc | Test acc | Note |
|---|---|---|---|---|
| Baseline MLP | 1 | 86.93% | 88.87% | macro F1 0.8881 |
| Paper CNN (file 2, seed 42) | 1 | 86.30% | 84.62% | macro F1 0.8467 |
| Paper CNN (file 3) | 3 | 84.98% | 83.72% | std 0.75 pp |
| **Improved CNN (ours)** | 3 | 98.09% | **98.03%** | std 0.06 pp |

Optimizer selection for the improved CNN was done on **validation only**: Adam 97.74% vs Nadam 98.33% (seed 42), so Nadam was chosen.

### 2.3 Honest notes

- The **MLP (88.87%)** and the **paper CNN (83.72% mean)** do **not** reach 90% on AHAWP. The real numbers are reported as they are.
- Our reproduction of the paper CNN on AHCD (92.62%) is about 4 pp below the paper (96.66%). Likely cause (not proven): the paper does not specify dense-layer widths, so 128/64 were assumed.
- The split is **image-level and stratified, not writer-independent**. Handwriting from the same writer can appear in train and test, so the numbers do not measure generalisation to unseen writers.
- Some earlier test results were seen during development; the official AHCD test set was read once in file 1 and once in file 4.
- AHAWP is reduced to the **18 `_regular` letter classes** (14,740 images). This is not a full 28-letter classifier.
- Retrained runs are new experiments; their numbers differ slightly from earlier runs and each run's real numbers are recorded separately.

---

## 3. Datasets

| Item | AHCD (paper) | AHAWP (ours) |
|---|---|---|
| Full name | Arabic Handwritten Characters Dataset | Arabic Handwritten Alphabets, Words and Paragraphs Per User |
| Source | Kaggle `mloey1/ahcd1` | https://data.mendeley.com/datasets/2h76672znt/1 |
| Writers | 60 | 82 |
| Images | 16,800 | 53,199 isolated-alphabet images (14,740 used) |
| Classes | 28 | 65 variations in the original; **18** `_regular` classes used |
| Image size used | 32x32x1 | 64x64x1 |
| Split | official 13,440 train / 3,360 test; 15% of train held out for validation | stratified 70/15/15 = 10,318 / 2,211 / 2,211 |
| Seed | 42 | 42 |

AHAWP classes used: `ain, alif, beh, dal, feh, heh, jeem, kaf, lam, meem, noon, qaf, raa, sad, seen, tah, waw, yaa`.

AHAWP file names follow `user<ID>_<letter>_<form>_<number>.png`. Only folders ending in `_regular` are used.

---

## 4. Preprocessing

**AHAWP** (original images are not downscaled first):

1. Load as grayscale, scale to [0, 1].
2. Find the ink bounding box (gray < 0.95) and crop it with a 1 px border. Dots are kept.
3. Invert to ink = 1, `resize_with_pad` to 52x52, pad 6 px on each side to a 64x64 canvas, invert back.
4. Inversion is applied inside the model (`Rescaling 1-x` for the MLP).

**AHCD**: 32x32x1, scaled to [0, 1], no cropping.

Comparison figures: `original_crop_comparison.png`, `preprocessing_comparison.png`.

---

## 5. Models

### 5.1 Paper CNN

```
Input (H x W x 1)
-> Conv2D 16 (3x3, same, ELU) x2 -> MaxPool 2x2
-> Conv2D 32 (3x3, same, ELU) x2 -> MaxPool 2x2
-> Flatten
-> Dense 128 (ELU) -> Dropout 0.6
-> Dense 64  (ELU) -> Dropout 0.6
-> Dense N (softmax)
```

### 5.2 Baseline MLP (AHAWP)

```
Input 64x64x1 -> Rescaling (1-x) -> Flatten
-> Dense 256 + LeakyReLU(0.1) + Dropout 0.3 (L2 1e-4)
-> Dense 128 + LeakyReLU(0.1) + Dropout 0.2 (L2 1e-4)
-> Dense 18 (softmax)
```
Light augmentation. Trained in two stages: phase 1 (80 epochs, lr 3e-4), then a continuation (60 epochs, lr 1.875e-5); the checkpoint with the best validation score is selected.

### 5.3 Improved CNN

```
Input -> 3 blocks (32 / 64 / 128 filters)
   each block: 2 x [Conv3x3 + L2 1e-4 + BatchNorm + ReLU] -> MaxPool -> Dropout 0.25
-> GlobalAveragePooling
-> Dense 128 (L2) + Dropout 0.3
-> Dense N (softmax)
```
In-model augmentation: rotation 15 deg (AHAWP) / 10 deg (AHCD), translation 2 px / 1 px, zoom 0.1 / 0.05, no flips.

### 5.4 Hyperparameters

| Setting | Paper | Paper CNN (ours) | MLP | Improved CNN |
|---|---|---|---|---|
| Optimizer | Adam / Nadam | Adam | Adam | Nadam (chosen on validation) |
| Learning rate | 0.001 | 0.001 | 3e-4, then 1.875e-5 | 0.001 with ReduceLROnPlateau (x0.5, patience 3, min 1e-6) |
| Batch size | 16 | 16 | - | 32 |
| Max epochs | 40 | 40 | 80 + 60 | 80 |
| Early stopping | - | val_loss, patience 6, restore best | val-based selection | val_loss, patience 12, restore best |
| Dropout | 0.6 | 0.6 | 0.3 / 0.2 | 0.25 (blocks), 0.3 (dense) |
| Loss | cross-entropy | sparse cross-entropy | sparse cross-entropy | sparse cross-entropy |
| Input | 32x32 | 32x32 (AHCD), 64x64 (AHAWP) | 64x64 | 32x32 (AHCD), 64x64 (AHAWP) |
| Seeds | - | 1, 2, 3 | 1 | 1, 2, 3 |

---

## 6. Deviations from the paper (documented)

- Input 64x64 on AHAWP instead of 32x32.
- Dense widths 128/64 assumed (the paper does not give them); `padding='same'`.
- Early stopping added; 15% of the AHCD training set held out as validation.
- Only the `_regular` AHAWP forms (18 classes).
- Sparse cross-entropy instead of one-hot categorical cross-entropy.
- MLP baseline uses augmentation and in-model inversion.
- Improved model changes architecture, optimizer, and augmentation, and uses a lighter augmentation on AHCD.

---

## 7. Repository layout

```
.
├── 1_paper_cnn_ahcd_train.ipynb               # File 1: paper CNN on AHCD
├── 2_paper_cnn_and_mlp_ahawp_train.ipynb      # File 2: paper CNN + MLP baseline on AHAWP
├── 3_improved_cnn_ahawp_train.ipynb           # File 3: optimizer search + improved CNN on AHAWP (3 seeds)
├── 4_improved_cnn_ahcd_train.ipynb            # File 4: improved CNN vs paper CNN on AHCD (3 seeds)
├── *_standalone.ipynb                         # Archive versions (show saved results, no retraining)
├── main.py                                    # Single-script version
├── app.py                                     # Gradio demo
├── requirements.txt
├── results/                                   # curves.png, confusion.png, summaries, reports
├── Evidence_*.txt                             # Raw training / test logs
├── preprocessing_comparison.png
├── original_crop_comparison.png
├── Final_Report_Arabic_Handwriting_CNN.pdf
└── Arabic_Handwriting_CNN_Presentation.pptx
```

Each `*_train.ipynb` is **standalone**: it contains all imports, functions and model definitions and trains and tests itself from scratch. No `common.py`.

---

## 8. How to run (Kaggle)

1. Create a Kaggle notebook with a GPU.
2. Add the dataset(s) as input:
   - AHAWP isolated alphabets (`isolated_alphabets_per_alphabet`) for files 2 and 3.
   - AHCD for files 1 and 4.
3. Upload one notebook (Kaggle's upload box takes one file at a time) and run all cells in order.
4. Read the `FINAL TABLE` printed at the end.
5. Run the last (zip) cell to package the weights, curves and reports (for example `file4_package.zip`).

Tested environment: TensorFlow 2.21, 2 GPUs.

**Important**
- The test split is read **once per model**. Do not re-run the test cells; retraining is a new experiment and its numbers must be recorded as such.
- Model selection (optimizer, checkpoint) uses validation only.

### Local run

```bash
pip install -r requirements.txt
python main.py            # trains the models and writes results/
python app.py             # Gradio demo
```

---

## 9. Demo (Gradio)

`app.py` loads the improved CNN (`improved_cnn.keras`, seed 1 chosen **beforehand**, not by test accuracy) and applies the same preprocessing (crop, resize, 64x64). It displays class scores, not calibrated confidence. The trained `.keras` weights from file 3 must be present.

```bash
python app.py
```

## Run the Demo (Gradio UI)

The demo classifies a single handwritten Arabic letter (18 classes) using the
Improved CNN, seed 1 (`3/improved_cnn.keras`). It runs on CPU; no GPU is needed.

### 1. Create and activate a virtual environment

```bash
cd Deep_Learning_Project
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

---

## 10. Limitations

- Image-level split: results do not prove generalisation to unseen writers.
- 18 letters only; not a full 28-letter classifier.
- Our paper-CNN reproduction on AHCD is below the paper; the claim of beating the paper is supported by the improved CNN's mean over 3 seeds, with the caveats above (selection on validation, same official test seen in files 1 and 4).
- The MLP and the paper CNN do not reach 90% on AHAWP.

---

## 11. References

1. Wagaa, N.; Kallel, H.; Mellouli, N. (2022). *Improved Arabic Alphabet Characters Classification Using Convolutional Neural Networks (CNN).* Computational Intelligence and Neuroscience, 2022, 1-16. https://doi.org/10.1155/2022/9965426
2. AHAWP, Mendeley Data, Version 1. https://data.mendeley.com/datasets/2h76672znt/1 (DOI 10.17632/2h76672znt.1, CC BY-NC 3.0)
3. Course brief: Deep Learning Project (paper reimplementation on a different public dataset).

## 12. Licence

Code: for course use. The AHAWP data is licensed CC BY-NC 3.0; check the licence of AHCD before redistribution.
