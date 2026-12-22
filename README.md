# 🔬 TextureVision — AI-Based Intelligent Image Processing and Analysis System

**DSC4019 – Digital Image Processing · Mini Project (Student ID: 20262DSC0027)**
**Domain: Texture Images — bark texture classification on the [BARKVN50 Kaggle dataset](https://www.kaggle.com/datasets/saurabhshahane/barkvn50)**

A single integrated platform that implements the complete required workflow —
image acquisition → preprocessing & enhancement → frequency-domain analysis &
compression → segmentation & morphology → shape/texture/colour feature
extraction → intelligent classification → evaluation → result export — with a
Streamlit dashboard interface.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![OpenCV](https://img.shields.io/badge/CV-OpenCV-green)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange)

---

## 1. What the system does

| Stage | Implementation | Module |
|---|---|---|
| 1. Image acquisition | Upload/read, validation of file type, dimensions, colour channels, shared input for every stage | `src/acquisition.py` |
| 2. Preprocessing & enhancement | Resize, RGB/gray/HSV conversion, histogram equalisation, CLAHE, gamma/log transforms, Gaussian/median/bilateral/NLM denoising, unsharp/Laplacian sharpening | `src/enhancement.py` |
| 3. Frequency analysis | 2-D DFT/FFT log-magnitude spectrum, ideal/Gaussian/Butterworth low- & high-pass filters, wavelet decomposition (DWT), wavelet denoising & compression, JPEG rate–distortion demo | `src/frequency.py` |
| 4. Segmentation | Otsu/adaptive/fixed thresholding, Canny/Sobel/Prewitt/Laplacian edges, 7 morphological operations, connected components, marker-based watershed, contour analysis | `src/segmentation.py` |
| 5. Feature extraction | **Texture:** GLCM (contrast, dissimilarity, homogeneity, energy, correlation, entropy) + uniform LBP histogram + wavelet energies · **Colour:** RGB/HSV moments · **Shape:** area, perimeter, circularity, solidity, extent, aspect ratio, Hu moments — 96 features total | `src/features.py` |
| 6. Intelligent analytics | SVM-RBF vs RandomForest vs k-NN, 5-fold cross-validation, best model persisted | `src/classifier.py` |
| 7. Integration & interface | Streamlit dashboard connecting all modules + CSV session-result export | `app.py` |
| 8. Final evaluation | Unseen-data metrics, efficiency benchmark (ms/image per stage), limitations report | `evaluate.py` |

### Evaluation metrics used

- **Image quality:** MSE, PSNR, SSIM, entropy, RMS contrast
- **Classification:** accuracy, precision/recall/F1 (macro & weighted), confusion matrix, 5-fold cross-validated F1, per-class report
- **Computational efficiency:** training time, inference ms/image, per-stage processing benchmark

## 2. Dataset

| | |
|---|---|
| Source | [saurabhshahane/barkvn50](https://www.kaggle.com/datasets/saurabhshahane/barkvn50) — *Bark Texture Images Classification* (CC-BY-SA 4.0), assignment search: `texture images` |
| Raw dataset | 50 classes, 5,578 JPEG images of tree-bark textures |
| Bundled subset | `data/dataset/` — **8 classes × 40 images (320 total, max side 512 px)** |
| Classes | Anacardium occidentale, Carica papaya, Dipterocarpus alatus, Veitchia merrilli, Ficus microcarpa, Adenium species, Artocarpus heterophyllus, Musa |

The subset ships with the repository so the project runs out of the box; the
full 50-class dataset can be curated with one command (see §4.2).

## 3. Project structure

```text
texture-vision-dip/
├── app.py                    # Streamlit integrated dashboard (main entry)
├── train.py                  # trains + compares models, saves artefacts & figures
├── evaluate.py               # unseen-data evaluation + efficiency benchmark + report
├── prepare_dataset.py        # curates the subset from the raw Kaggle download
├── requirements.txt
├── .streamlit/config.toml    # dashboard theme
├── src/                      # the 7 processing modules (one per workflow stage)
├── data/dataset/             # bundled texture dataset (8 classes × 40 images)
├── data/raw/                 # put the full Kaggle download here (git-ignored)
├── sample_images/            # demo images for the dashboard
├── models/                   # texture_classifier.joblib, labels.json, metrics.json
├── figures/                  # class distribution, confusion matrix, comparisons
├── outputs/                  # efficiency benchmark JSON, session exports
└── report/EVALUATION_REPORT.md  # final evaluation + limitations
```

## 4. How to run — step by step

### 4.0 Publish this repository to GitHub (first time)

```bash
cd texture-vision-dip

# 1. create an empty repository named texture-vision-dip on https://github.com/new
#    (do NOT initialise it with a README)

# 2. connect and push (paste your username; HTTPS will ask for your password
#    - use a Personal Access Token: github.com/settings/tokens)
git remote add origin https://github.com/<your-username>/texture-vision-dip.git
git push -u origin main
```

### 4.1 Setup (one time)

```bash
# 1. get the code
git clone https://github.com/<your-username>/texture-vision-dip.git
cd texture-vision-dip

# 2. create and activate a virtual environment (recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 3. install dependencies
pip install -r requirements.txt
```

### 4.2 (Optional) use the full Kaggle dataset

The bundled 320-image subset works immediately. To rebuild it from the raw
dataset:

```bash
# download from https://www.kaggle.com/datasets/saurabhshahane/barkvn50
# (or: kaggle datasets download -d saurabhshahane/barkvn50)
unzip barkvn50.zip -d data/raw/

python prepare_dataset.py --raw data/raw/BarkVN-50/BarkVN-50_mendeley \
    --out data/dataset --n-classes 8 --per-class 40
# change --n-classes / --per-class for a bigger experiment
```

### 4.3 Train the classifier

```bash
python train.py
```

Trains RandomForest, k-NN and SVM-RBF on the Stage-5 descriptors, evaluates on
a stratified 25% test split with 5-fold CV, saves the best model to
`models/` and figures to `figures/`. *(A trained model is already committed, so
this step is optional.)*

### 4.4 Run the dashboard

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Walk through the stages in the sidebar in
order — every stage shares the same uploaded/selected image, and every
operation is logged to **8. Export & About** for CSV download.

### 4.5 Final evaluation & report

```bash
python evaluate.py
```

Re-evaluates the saved model on the unseen test split, benchmarks every
pipeline stage (ms/image), and writes `report/EVALUATION_REPORT.md` plus
`outputs/efficiency_benchmark.json`.

## 5. Results

Held-out test set: 80 unseen images (25% stratified split, seed 42), 68 features
per image, 8 classes.

| Model | Test accuracy | F1 macro | F1 weighted | 5-fold CV F1 | Fit time |
|---|---|---|---|---|---|
| **Random Forest (selected)** | **0.950** | **0.950** | **0.950** | 0.929 ± 0.029 | 0.41 s |
| SVM-RBF | 0.938 | 0.937 | 0.937 | **0.971 ± 0.031** | 0.01 s |
| k-NN (k=5) | 0.925 | 0.927 | 0.927 | 0.929 ± 0.022 | <0.01 s |

- Unseen-data accuracy **95.0%**, macro precision 0.952, macro recall 0.950
- Inference: **0.42 ms/image**; feature extraction ≈ 41 ms/image; FFT ≈ 9 ms/image;
  Otsu/Canny/morphology < 1 ms/image (full benchmark in `outputs/efficiency_benchmark.json`)
- Enhancement quality example (CLAHE on a sample image): PSNR 17.9 dB, SSIM 0.826 —
  full table in the evaluation report

Confusion matrix and model-comparison figures are in `figures/`; the full
evaluation (per-class F1, efficiency benchmark, limitations) is in
`report/EVALUATION_REPORT.md`.

## 6. Deploy

### Streamlit Community Cloud (free, recommended for this coursework)

1. Push this repository to your GitHub account.
2. Log in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. **New app** → pick the repo → branch `main` → main file `app.py` → **Deploy**.
4. First deploy takes ~5 minutes (installs `requirements.txt`, retrains nothing —
   the bundled model is used).

### GitHub Pages — publish the demo/showcase site (zero setup)

The `docs/` folder contains a static project-demo site (workflow, results,
figures, screenshots of the running dashboard). After pushing to GitHub:

1. Repo → **Settings → Pages**.
2. Source: **Deploy from a branch** → branch `main`, folder **`/docs`** → Save.
3. Your demo page goes live at
   `https://<your-username>.github.io/texture-vision-dip/` in ~1 minute.

### Hugging Face Spaces (alternative free host)

1. Create a Space → SDK **Streamlit**.
2. Push the same repository (set app file `app.py`).
3. The Space builds automatically from `requirements.txt`.

### Run locally after cloning

See §4 — `pip install -r requirements.txt && streamlit run app.py`.

## 7. Limitations

- The classifier is feature-based (GLCM/LBP/colour/shape), so accuracy drops on
  extreme scale/rotation/lighting changes; a CNN would be more robust but far
  heavier to deploy.
- Bundled subset = 8 largest classes of BARKVN50; results are not comparable to
  the full 50-class benchmark.
- Shape features carry little signal on texture-only crops (see feature
  importance — the texture block dominates).
- Details and mitigation ideas: `report/EVALUATION_REPORT.md`.

## 8. Credits

- Dataset: BARKVN50 — *Bark Texture Images Classification* (Mendeley Data / Kaggle, CC-BY-SA 4.0)
- Assignment: DSC4019 Digital Image Processing mini-project brief (workflow & metrics sheet)
- Libraries: OpenCV, scikit-image, scikit-learn, PyWavelets, Streamlit, matplotlib, seaborn
