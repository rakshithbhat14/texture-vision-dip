# Final Evaluation Report

**Project:** AI-Based Intelligent Image Processing and Analysis System (DSC4019 mini project, student ID 20262DSC0027)

**Domain:** bark texture classification (BARKVN50 subset, 8 classes x ~40 images)
**Selected model:** random_forest on Stage-5 descriptors (68 features: GLCM + LBP + wavelet energy + colour moments + shape/Hu moments)

## 1. Classification performance on unseen data

Held-out test set of 80 images (25% stratified split, seed 42):

| Metric | Value |
|---|---|
| Accuracy | 0.950 |
| Precision (macro) | 0.952 |
| Recall (macro) | 0.950 |
| F1 (macro) | 0.950 |
| F1 (weighted) | 0.950 |
| Inference time | 0.42 ms/image |

## 2. Baseline comparison (test set during training)

| Model | Accuracy | F1 macro | F1 weighted | Fit time (s) | CV F1 (mean ± std) |
|---|---|---|---|---|---|
| random_forest | 0.950 | 0.950 | 0.950 | 0.41 | 0.929 ± 0.029 |
| knn | 0.925 | 0.927 | 0.927 | 0.00 | 0.929 ± 0.022 |
| svm | 0.938 | 0.937 | 0.937 | 0.01 | 0.971 ± 0.031 |

The selected model **random_forest** is saved to `models/texture_classifier.joblib`.

## 3. Computational efficiency (this machine)

| Pipeline stage | ms / image |
|---|---|
| Feature extraction (Stage 5) | 40.97 |
| CLAHE (Stage 2) | 4.63 |
| Non-local means denoise (Stage 2) | 150.86 |
| FFT spectrum (Stage 3) | 8.70 |
| JPEG encode q=50 (Stage 3) | 2.73 |
| Otsu threshold (Stage 4) | 0.27 |
| Canny edges (Stage 4) | 0.61 |
| Morphology close (Stage 4) | 0.42 |
| Foreground segmentation (Stages 2-4) | 0.48 |

## 4. Enhancement quality (representative texture image)

| Operation | MSE | PSNR (dB) | SSIM |
|---|---|---|---|
| Histogram equalisation | 288.4 | 23.53 | 0.910 |
| CLAHE | 1061.1 | 17.87 | 0.826 |
| Unsharp mask | 329.8 | 22.95 | 0.828 |
| Non-local means | 130.3 | 26.98 | 0.746 |
| Median blur | 161.8 | 26.04 | 0.739 |

## 5. Per-class performance (unseen test set)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Adenium_species | 0.91 | 1.00 | 0.95 | 10 |
| Anacardium_occidentale | 1.00 | 1.00 | 1.00 | 10 |
| Artocarpus_heterophyllus | 0.89 | 0.80 | 0.84 | 10 |
| Carica_papaya | 1.00 | 1.00 | 1.00 | 10 |
| Dipterocarpus_alatus | 1.00 | 1.00 | 1.00 | 10 |
| Ficus_microcarpa | 0.82 | 0.90 | 0.86 | 10 |
| Musa | 1.00 | 0.90 | 0.95 | 10 |
| Veitchia_merrilli | 1.00 | 1.00 | 1.00 | 10 |

## 6. Known limitations

- The bundled dataset is a **curated subset** (8 classes × 40 images) of BARKVN50 for repo size and training speed; the full 50-class, 5,578-image dataset can be used by re-running `prepare_dataset.py` with different parameters. Accuracy will differ on the full dataset.
- The classifier is **feature-based** (hand-crafted descriptors), so it is sensitive to extreme scale, rotation and lighting changes; a CNN (e.g. ResNet transfer learning) would be more robust but heavier and harder to run in a lightweight deployment.
- GLCM/LBP are computed on a 256×256 central area; very large textures may lose fine detail, and strongly directional textures (vertical bark striations) can favour certain classes irrespective of species.
- Shape features assume a blob-like Otsu foreground; on texture-only images they carry little information (the model mostly relies on the texture block, as the feature-importance figure shows).
- Evaluation uses a fixed random seed; results on entirely different external photo collections will be lower than the held-out test figures reported here.
