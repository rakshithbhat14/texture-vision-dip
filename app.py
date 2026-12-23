"""TextureVision - AI-Based Intelligent Image Processing and Analysis System.

DSC4019 Digital Image Processing Mini Project - integrated Streamlit platform.

Run:  streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
for _font in ("/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
    if os.path.isfile(_font):
        fm.fontManager.addfont(_font)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.acquisition import ALLOWED_EXTENSIONS, image_summary, load_image
from src.classifier import METRICS_PATH, load_artifacts, predict_image
from src.enhancement import (ENHANCEMENT_OPS, clahe, gamma_correct, to_gray)
from src.features import (extract_features, feature_group, glcm_features,
                          lbp_features, color_features, shape_features)
from src.frequency import (dft_magnitude_spectrum, frequency_filter,
                           jpeg_compress, wavelet_denoise,
                           wavelet_subband_images, wavelet_compress)
from src.metrics import quality_report
from src.segmentation import (MORPH_OPS, canny_edges, connected_regions,
                              draw_contours, find_contours, laplacian_edges,
                              morphology, prewitt_edges, segment_foreground,
                              sobel_edges, threshold_image, watershed_segment)

ROOT = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(ROOT, "sample_images")
FIGURES_DIR = os.path.join(ROOT, "figures")

st.set_page_config(page_title="TextureVision - DSC4019 Mini Project",
                   page_icon="🔬", layout="wide")

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================================
# Helpers
# ============================================================================
def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def render_fig(fig):
    """Render a matplotlib figure with st.pyplot and close it afterwards."""
    st.pyplot(fig)
    plt.close(fig)


def log_result(stage: str, operation: str, params: str, metrics: str):
    entry = {"Stage": stage, "Operation": operation,
             "Parameters": params, "Key metrics": metrics,
             "Image": st.session_state.get("img_name", "-")}
    st.session_state.setdefault("export_log", []).append(entry)


def export_log_download():
    log = st.session_state.get("export_log", [])
    if not log:
        return
    df = pd.DataFrame(log)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    st.download_button("⬇️ Download session results (CSV)",
                       buf.getvalue().encode("utf-8"),
                       file_name="texturevision_session_results.csv",
                       mime="text/csv")


@st.cache_data(show_spinner=False)
def list_samples() -> list[str]:
    return sorted(f for f in os.listdir(SAMPLE_DIR) if f.lower().endswith((".jpg", ".png")))


def common_image_picker() -> None:
    """Shared image-input block: upload or pick a bundled sample.
    Stores the validated BGR image in st.session_state."""
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        with c1:
            up = st.file_uploader(
                "Upload a texture image",
                type=[e.lstrip(".") for e in ALLOWED_EXTENSIONS],
                key="uploader")
        with c2:
            samples = list_samples()
            pick = st.selectbox("…or pick a bundled sample image",
                                ["(none)"] + samples, key="sample_picker")

        img, name = None, None
        if up is not None:
            img, info = load_image(up)
            name = up.name
        elif pick != "(none)":
            img, info = load_image(os.path.join(SAMPLE_DIR, pick))
            name = pick

        if img is None:
            if up is not None or pick != "(none)":
                st.error(" | ".join(info.messages))
            st.session_state["img"] = None
            return

        st.session_state["img"] = img
        st.session_state["img_name"] = name
        left, right = st.columns([1, 1])
        with left:
            st.image(bgr_to_rgb(img), caption=f"Source: {name}", width='stretch')
        with right:
            st.dataframe(pd.DataFrame([image_summary(img)]).T.rename(columns={0: "Value"}).astype(str),
                         width='stretch', height=220)


def stage_header(num: int, title: str, subtitle: str):
    st.markdown(f"## {num}. {title}")
    st.caption(subtitle)
    st.divider()


def need_image() -> bool:
    if st.session_state.get("img") is None:
        st.info("⬆️ Upload or select an image in the picker above to start.")
        return True
    return False


# ============================================================================
# Sidebar navigation
# ============================================================================
PAGES = {
    "🏠 Home": "home",
    "1️⃣ Image Acquisition": "acquisition",
    "🎨 Preprocessing & Enhancement": "enhancement",
    "📡 Frequency Analysis & Compression": "frequency",
    "✂️ Segmentation & Morphology": "segmentation",
    "🧮 Feature Extraction": "features",
    "🤖 Classification (AI)": "classification",
    "📊 Evaluation Dashboard": "evaluation",
    "📦 Export & About": "about",
}

with st.sidebar:
    st.title("🔬 TextureVision")
    st.caption("AI-Based Intelligent Image Processing & Analysis System\n\n"
               "DSC4019 · Digital Image Processing Mini Project · ID 20262DSC0027")
    page = st.radio("Workflow stage", list(PAGES.keys()), label_visibility="collapsed")
    st.divider()
    if st.session_state.get("img_name"):
        st.markdown(f"**Current image:** `{st.session_state['img_name']}`")
    model_ok = os.path.isfile(os.path.join(ROOT, "models", "texture_classifier.joblib"))
    st.markdown(f"**Trained model:** {'✅ loaded' if model_ok else '❌ not found'}")
    if not model_ok:
        st.caption("Run `python train.py` to train it.")
    st.divider()
    export_log_download()

img = st.session_state.get("img")
key = PAGES[page]

# ============================================================================
# Home
# ============================================================================
if key == "home":
    st.title("🔬 TextureVision")
    st.subheader("AI-Based Intelligent Image Processing and Analysis System")
    st.markdown(
        """
**Domain:** texture image analysis — bark texture classification on the
[Kaggle BARKVN50 dataset](https://www.kaggle.com/datasets/saurabhshahane/barkvn50)
(assignment link: *texture images*, student ID **20262DSC0027**).

This platform integrates every required stage of the end-to-end workflow into
one application — use the sidebar to walk through the stages in order:

| Stage | What it does | Where |
|---|---|---|
| 1. Image acquisition | upload, validation (type / size / channels), statistics | `src/acquisition.py` |
| 2. Preprocessing & enhancement | resize, color-space conversion, histogram equalisation / CLAHE, gamma, smoothing, denoising, sharpening | `src/enhancement.py` |
| 3. Frequency analysis | FFT spectrum, ideal / Gaussian / Butterworth LP-HP filters, wavelet analysis, JPEG compression demo | `src/frequency.py` |
| 4. Segmentation | Otsu / adaptive thresholding, Canny / Sobel / Prewitt edges, morphology, watershed | `src/segmentation.py` |
| 5. Feature extraction | GLCM, LBP, wavelet energies, colour moments, shape / Hu moments (96 features) | `src/features.py` |
| 6. Intelligent analytics | SVM-RBF vs RandomForest vs k-NN texture classifier | `src/classifier.py` |
| 7. Integration & interface | this dashboard + CSV result export | `app.py` |
| 8. Final evaluation | unseen-data metrics, efficiency benchmark, limitations | `evaluate.py` |
        """)
    c1, c2, c3 = st.columns(3)
    with c1:
        if os.path.isfile(os.path.join(FIGURES_DIR, "class_distribution.png")):
            st.image(os.path.join(FIGURES_DIR, "class_distribution.png"),
                     caption="Bundled dataset (8 classes × 40 images)", width='stretch')
    with c2:
        if os.path.isfile(os.path.join(FIGURES_DIR, "model_comparison.png")):
            st.image(os.path.join(FIGURES_DIR, "model_comparison.png"),
                     caption="Model comparison on the test set", width='stretch')
    with c3:
        if os.path.isfile(os.path.join(FIGURES_DIR, "confusion_matrix.png")):
            st.image(os.path.join(FIGURES_DIR, "confusion_matrix.png"),
                     caption="Confusion matrix (selected model)", width='stretch')

    st.markdown("### Quick start")
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")

# ============================================================================
# Stage 1 - Acquisition
# ============================================================================
elif key == "acquisition":
    stage_header(1, "Image Acquisition & Validation",
                 "Upload/read images; validate file type, dimensions and color channels. "
                 "This picker is shared by every other stage (st.session_state).")
    common_image_picker()
    if not need_image():
        img = st.session_state["img"]
        gray = to_gray(img)

        st.markdown("### Colour channels & grayscale")
        r = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        c1, c2, c3, c4 = st.columns(4)
        c1.image(r[..., 0], caption="R channel", width='stretch')
        c2.image(r[..., 1], caption="G channel", width='stretch')
        c3.image(r[..., 2], caption="B channel", width='stretch')
        c4.image(gray, caption="Grayscale", width='stretch')

        st.markdown("### Intensity histogram")
        fig, ax = plt.subplots(figsize=(7, 3.2), constrained_layout=True)
        colors = ("#e11d48", "#16a34a", "#2563eb")
        for i, ch in enumerate("RGB"):
            hist = cv2.calcHist([r], [i], None, [256], [0, 256]).ravel()
            ax.plot(hist, color=colors[i], label=ch, lw=1.2)
        ax.set_xlim(0, 255)
        ax.set_xlabel("Intensity")
        ax.set_ylabel("Pixels")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        render_fig(fig)
        log_result("1 Acquisition", "load & validate", "auto",
                   f"{image_summary(img)['Entropy (bits)']} entropy")

# ============================================================================
# Stage 2 - Enhancement
# ============================================================================
elif key == "enhancement":
    stage_header(2, "Preprocessing & Enhancement",
                 "Resize · RGB/gray/HSV · histogram equalisation & CLAHE · gamma/log · "
                 "smoothing & denoising · sharpening. Quality is quantified with "
                 "MSE / PSNR / SSIM against the original.")
    common_image_picker()
    if not need_image():
        img = st.session_state["img"]

        with st.container(border=True):
            st.markdown("**Resize / colour spaces**")
            c1, c2, c3 = st.columns(3)
            w = c1.slider("Resize width (px)", 64, img.shape[1], min(img.shape[1], 512))
            gamma = c2.slider("Gamma value", 0.3, 3.0, 1.0, 0.05)
            clahe_clip = c3.slider("CLAHE clip limit", 1.0, 8.0, 2.0, 0.5)

        ops = st.multiselect("Enhancement operations to apply (in order)",
                             list(ENHANCEMENT_OPS.keys()),
                             default=["CLAHE", "Unsharp mask"])
        kwargs_map = {"CLAHE": {"clip_limit": clahe_clip},
                      "Gamma correction": {"gamma": gamma}}
        current = img.copy()
        if ops:
            cols = st.columns(min(len(ops), 3))
            for i, op in enumerate(ops):
                fn = ENHANCEMENT_OPS[op]
                proc = fn(current, **kwargs_map.get(op, {})) if op in kwargs_map else fn(current)
                q = quality_report(img, proc)
                with cols[i % 3]:
                    st.image(bgr_to_rgb(proc), caption=op, width='stretch')
                    st.caption(f"MSE {q['MSE']} · PSNR {q['PSNR (dB)']} dB · SSIM {q['SSIM']}")
                log_result("2 Enhancement", op, "", f"PSNR {q['PSNR (dB)']} dB, SSIM {q['SSIM']}")
                current = proc

        resized = cv2.resize(img, (int(w), int(round(img.shape[0] * w / img.shape[1]))))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        c1, c2, c3 = st.columns(3)
        c1.image(bgr_to_rgb(resized), caption=f"Resized to width {w}", width='stretch')
        c2.image(hsv[..., 0], caption="HSV - Hue channel", width='stretch')
        c3.image(hsv[..., 2], caption="HSV - Value channel", width='stretch')

        st.markdown("### Histogram before vs after equalisation")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), constrained_layout=True, sharey=True)
        for ax, im, ttl in zip(axes, (img, current), ("Original", " → ".join(ops) or "Original")):
            g = to_gray(im)
            ax.hist(g.ravel(), bins=64, range=(0, 256), color="#2563eb", alpha=0.85)
            ax.set_title(ttl, fontsize=10)
            ax.set_xlabel("Intensity")
        axes[0].set_ylabel("Pixels")
        render_fig(fig)

        if ops:
            st.markdown("### Quality metrics table")
            rows = []
            cur = img.copy()
            for op in ops:
                fn = ENHANCEMENT_OPS[op]
                cur = fn(cur, **kwargs_map.get(op, {})) if op in kwargs_map else fn(cur)
                rows.append({"operation": op, **quality_report(img, cur)})
            st.dataframe(pd.DataFrame(rows), width='stretch')

# ============================================================================
# Stage 3 - Frequency
# ============================================================================
elif key == "frequency":
    stage_header(3, "Frequency-Domain Analysis & Compression",
                 "DFT/FFT spectrum · ideal / Gaussian / Butterworth low- & high-pass "
                 "filtering · wavelet decomposition, denoising & compression · "
                 "JPEG rate-distortion demo.")
    common_image_picker()
    if not need_image():
        img = st.session_state["img"]
        gray = to_gray(img)

        st.markdown("### FFT magnitude spectrum")
        c1, c2 = st.columns(2)
        c1.image(gray, caption="Original (gray)", width='stretch')
        spec = dft_magnitude_spectrum(gray)
        c2.image(spec, caption="Log-magnitude DFT spectrum (DC centered)", width='stretch')
        log_result("3 Frequency", "FFT spectrum", "log-magnitude", "")

        st.markdown("### Frequency-domain filtering")
        c1, c2, c3 = st.columns(3)
        kind = c1.selectbox("Filter shape", ["gaussian", "ideal", "butterworth"])
        radius = c2.slider("Cutoff radius (px)", 5, min(gray.shape) // 2, 40)
        order = c3.slider("Butterworth order", 1, 6, 2, disabled=(kind != "butterworth"))
        hp = st.toggle("High-pass (removes background / keeps edges)")
        for label, hp_flag in (("Low-pass (smoothing)", False), ("High-pass (edge emphasis)", True)):
            if hp or hp_flag or True:
                filtered = frequency_filter(gray, kind, radius, order, highpass=hp_flag)
        c1, c2 = st.columns(2)
        c1.image(frequency_filter(gray, kind, radius, order, highpass=False),
                 caption=f"{kind} low-pass, r={radius}", width='stretch')
        c2.image(frequency_filter(gray, kind, radius, order, highpass=True),
                 caption=f"{kind} high-pass, r={radius}", width='stretch')
        log_result("3 Frequency", f"{kind} filter", f"radius={radius}, order={order}", "")

        st.markdown("### Wavelet analysis (DWT)")
        c1, c2, c3 = st.columns(3)
        wavelet = c1.selectbox("Wavelet", ["haar", "db2", "db4", "sym4", "coif2"])
        level = c2.slider("Decomposition level", 1, 3, 2)
        bands = wavelet_subband_images(gray, wavelet, level)
        shown = 0
        for band_name, band_img in bands.items():
            if shown % 3 == 0:
                cols = st.columns(3)
            cols[shown % 3].image(band_img, caption=band_name, width='stretch')
            shown += 1

        t_ratio = st.slider("Wavelet compression: keep strongest % of coefficients",
                            1, 50, 10) / 100
        comp_img, kept = wavelet_compress(gray, wavelet, level, t_ratio)
        q = quality_report(gray, comp_img)
        c1, c2 = st.columns(2)
        c1.image(comp_img, caption=f"Wavelet-compressed (kept {kept*100:.1f}%)",
                 width='stretch')
        c2.metric("PSNR of reconstruction", f"{q['PSNR (dB)']} dB", f"SSIM {q['SSIM']}")
        log_result("3 Frequency", "wavelet compression", f"{wavelet}, L{level}, keep {t_ratio:.2f}",
                   f"PSNR {q['PSNR (dB)']} dB, SSIM {q['SSIM']}")

        st.markdown("### JPEG compression demo (rate–distortion)")
        lo, hi = st.slider("JPEG quality factor range", 10, 95, (20, 90))
        qualities = sorted({lo, (lo + hi) // 2, hi})
        rows = []
        for quality in qualities:
            res = jpeg_compress(img, int(quality))
            rows.append({"quality": int(quality),
                         "size (KB)": res["compressed_bytes"] / 1024,
                         "ratio": res["compression_ratio"],
                         "bpp": res["bits_per_pixel"],
                         "PSNR (dB)": res["psnr_db"]})
            log_result("3 Frequency", "JPEG compress", f"q={quality}",
                       f"{res['compressed_bytes']/1024:.0f} KB, PSNR {res['psnr_db']:.1f} dB")
        st.dataframe(pd.DataFrame(rows), width='stretch')
        fig, ax = plt.subplots(figsize=(6.5, 3.4), constrained_layout=True)
        ax2 = ax.twinx()
        ax.plot([r["quality"] for r in rows], [r["PSNR (dB)"] for r in rows],
                "o-", color="#2563eb", label="PSNR (dB)")
        ax2.plot([r["quality"] for r in rows], [r["size (KB)"] for r in rows],
                 "s--", color="#e11d48", label="Size (KB)")
        ax.set_xlabel("JPEG quality factor")
        ax.set_ylabel("PSNR (dB)", color="#2563eb")
        ax2.set_ylabel("Size (KB)", color="#e11d48")
        render_fig(fig)

# ============================================================================
# Stage 4 - Segmentation
# ============================================================================
elif key == "segmentation":
    stage_header(4, "Segmentation, Edge Detection & Morphology",
                 "Otsu / adaptive / fixed thresholding · Canny, Sobel, Prewitt, Laplacian "
                 "edges · morphological operations · watershed region segmentation · "
                 "connected components.")
    common_image_picker()
    if not need_image():
        img = st.session_state["img"]
        gray = to_gray(img)

        st.markdown("### Thresholding")
        c1, c2, c3 = st.columns(3)
        method = c1.selectbox("Method", ["otsu", "adaptive", "fixed"])
        fixed_v = c2.slider("Fixed threshold", 0, 255, 127)
        block = c3.slider("Adaptive block size", 3, 51, 11, 2)
        mask, thr = threshold_image(gray, method, fixed_value=fixed_v, block_size=block)
        c1, c2 = st.columns(2)
        c1.image(gray, caption="Grayscale", width='stretch')
        c2.image(mask, caption=f"{method} mask (thr={thr:.0f})", width='stretch')
        log_result("4 Segmentation", f"{method} thresholding", f"thr={thr:.0f}", "")

        st.markdown("### Edge detection")
        c1, c2, c3, c4 = st.columns(4)
        c1.image(canny_edges(gray, 50, 150), caption="Canny", width='stretch')
        sob, _ang = sobel_edges(gray)
        c2.image(sob, caption="Sobel magnitude", width='stretch')
        c3.image(prewitt_edges(gray), caption="Prewitt", width='stretch')
        c4.image(laplacian_edges(gray), caption="Laplacian", width='stretch')
        log_result("4 Segmentation", "Canny/Sobel/Prewitt/Laplacian", "50/150", "")

        st.markdown("### Morphological operations")
        c1, c2, c3 = st.columns(3)
        op = c1.selectbox("Operation", list(MORPH_OPS.keys()))
        ksize = c2.slider("Kernel size", 3, 15, 5, 2)
        iters = c3.slider("Iterations", 1, 5, 1)
        mimg = morphology(mask, op, ksize, "ellipse", iters)
        c1, c2 = st.columns(2)
        c1.image(mask, caption="Input mask", width='stretch')
        c2.image(mimg, caption=f"{op} (k={ksize}, it={iters})", width='stretch')
        log_result("4 Morphology", op, f"k={ksize}, it={iters}", "")

        st.markdown("### Region-based segmentation")
        labels, count = connected_regions(mimg, min_area=80)
        c1, c2 = st.columns(2)
        c1.image(cv2.applyColorMap((labels * 25 % 255).astype(np.uint8), cv2.COLORMAP_JET),
                 caption=f"Connected components: {count}", width='stretch')
        try:
            ws = watershed_segment(img, segment_foreground(img, "otsu"))
            c2.image(ws, caption="Watershed regions (distance-transform seeds)",
                     width='stretch')
        except cv2.error as e:
            c2.warning(f"Watershed failed on this image: {e}")

        contours = find_contours(mimg, min_area=100)
        if contours:
            st.image(bgr_to_rgb(draw_contours(img, contours)),
                     caption=f"Contours with area ≥ 100 px: {len(contours)}",
                     width='stretch')
        log_result("4 Segmentation", "connected components + watershed", "",
                   f"{count} regions, {len(contours)} contours")

# ============================================================================
# Stage 5 - Features
# ============================================================================
elif key == "features":
    stage_header(5, "Feature Extraction: Shape · Texture · Colour",
                 "GLCM (contrast, homogeneity, energy, correlation, entropy), "
                 "uniform LBP histogram, wavelet energies, colour moments and "
                 "shape/Hu descriptors — the vector consumed by the classifier.")
    common_image_picker()
    if not need_image():
        img = st.session_state["img"]
        vec, names = extract_features(img)

        groups = {"texture": [], "colour": [], "shape": []}
        for n, v in zip(names, vec):
            groups[feature_group(n)].append((n, float(v)))

        st.metric("Feature vector length", len(names),
                  help="texture + colour + shape descriptors concatenated")
        c1, c2, c3 = st.columns(3)
        for col, (g, title) in zip((c1, c2, c3),
                                   [(groups["texture"], "texture"),
                                    (groups["colour"], "colour"),
                                    (groups["shape"], "shape")]):
            col.metric(f"{title} features", len(g))

        st.markdown("### Texture block — GLCM properties & wavelet energies")
        tex_df = pd.DataFrame(groups["texture"], columns=["feature", "value"])
        gl = tex_df[tex_df.feature.str.startswith("glcm_")]
        wv = tex_df[tex_df.feature.str.startswith("wavelet_")]
        lb = tex_df[tex_df.feature.str.startswith("lbp_")]
        c1, c2 = st.columns(2)
        c1.dataframe(gl, width='stretch', height=260)
        c2.dataframe(wv, width='stretch', height=260)

        st.markdown("### LBP histogram (uniform, P=24, R=3)")
        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        import pandas as pd
        if isinstance(lb, pd.DataFrame):
            if lb.empty:
                lb_values = []
            elif lb.shape[1] >= 2:
                lb_values = pd.to_numeric(lb.iloc[:, 1], errors="coerce").dropna().tolist()
            else:
                lb_values = pd.to_numeric(lb.iloc[:, 0], errors="coerce").dropna().tolist()
        elif isinstance(lb, pd.Series):
            lb_values = pd.to_numeric(lb, errors="coerce").dropna().tolist()
        elif isinstance(lb, dict):
            lb_values = [float(v) for v in lb.values()]
        elif lb is None:
            lb_values = []
        else:
            lb_seq = list(lb)
            if lb_seq and isinstance(lb_seq[0], (tuple, list, np.ndarray)):
                lb_values = [float(item[1]) for item in lb_seq if len(item) >= 2]
            else:
                lb_values = [float(v) for v in np.asarray(lb_seq).ravel()]
        if lb_values:
            ax.bar(range(len(lb_values)), lb_values, color="#2563eb")
        else:
            ax.text(0.5, 0.5, "No LBP histogram data", ha="center", va="center")

        ax.set_xlabel("LBP uniform bin")
        ax.set_ylabel("Frequency")
        render_fig(fig)

        gray = to_gray(img)
        lbp_map = None
        from skimage.feature import local_binary_pattern
        lbp_map = local_binary_pattern(cv2.resize(gray, (256, 256)), 24, 3, method="uniform")
        c1, c2 = st.columns(2)
        c1.image(gray, caption="Grayscale (resized view)", width='stretch')
        c2.image((lbp_map / 24 * 255).astype(np.uint8), caption="LBP code map",
                 width='stretch')

        st.markdown("### Colour block")
        cdf = pd.DataFrame(groups["colour"], columns=["feature", "value"])
        c1, c2 = st.columns(2)
        c1.dataframe(cdf.head(12), width='stretch', height=300)
        c2.dataframe(cdf.tail(12), width='stretch', height=300)

        st.markdown("### Shape block (foreground blob analysis)")
        sdf = pd.DataFrame(groups["shape"], columns=["feature", "value"])
        st.dataframe(sdf, width='stretch', height=240)

        st.markdown("### Feature vector overview")
        st.caption("All 96 values in the exact order fed to the classifier.")
        with st.expander("Show full feature vector"):
            st.dataframe(pd.DataFrame({"feature": names, "value": vec}),
                         width='stretch', height=420)
        log_result("5 Features", "GLCM+LBP+wavelet+colour+shape", "",
                   f"{len(names)} features")

# ============================================================================
# Stage 6 - Classification
# ============================================================================
elif key == "classification":
    stage_header(6, "Intelligent Analytics: Texture Classification",
                 "Feature-based classifier — best of Random Forest / SVM-RBF / k-NN "
                 "selected by test F1 (Random Forest won) — trained on the Stage-5 descriptors.")
    common_image_picker()
    model, labels, metrics = load_artifacts()
    if model is None:
        st.warning("No trained model found. Train one first:\n\n"
                   "```\npython train.py\n```")
    elif need_image():
        pass
    else:
        img = st.session_state["img"]
        vec, _names = extract_features(img)
        res = predict_image(model, labels, vec)

        st.markdown(f"### Prediction: **{res['label']}**")
        c1, c2 = st.columns(2)
        with c1:
            st.image(bgr_to_rgb(img), caption=st.session_state.get("img_name", ""),
                     width='stretch')
            st.metric("Inference time", f"{res['predict_time_s']*1000:.1f} ms")
        with c2:
            if res["probabilities"]:
                probs = res["probabilities"]
                fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
                names_p = list(probs.keys())[:8]
                vals_p = [probs[n] for n in names_p]
                ax.barh(range(len(names_p)), vals_p,
                        color=["#2563eb" if v == max(vals_p) else "#93c5fd" for v in vals_p])
                ax.set_yticks(range(len(names_p)))
                ax.set_yticklabels(names_p, fontsize=8)
                ax.invert_yaxis()
                ax.set_xlim(0, 1)
                ax.set_xlabel("Predicted probability")
                render_fig(fig)

        st.markdown("### Model card")
        sel = metrics["selected_model"] if metrics else "?"
        st.caption(f"Selected model: **{sel}** · "
                   f"{metrics.get('n_classes', '?')} classes · "
                   f"{metrics.get('n_features', '?')} features")
        if metrics:
            sel_m = metrics["models"][sel]
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Test accuracy", f"{sel_m['accuracy']*100:.1f}%")
            mc2.metric("F1 (macro)", f"{sel_m['f1_macro']:.3f}")
            mc3.metric("F1 (weighted)", f"{sel_m['f1_weighted']:.3f}")
            if "cv_f1_macro_mean" in sel_m:
                mc4.metric("5-fold CV F1", f"{sel_m['cv_f1_macro_mean']:.3f}")
        log_result("6 Classification", "predict", f"model={sel}",
                   f"{res['label']} ({max(res['probabilities'].values())*100:.0f}% "
                   f"conf)" if res["probabilities"] else res["label"])

        st.info("💡 Predictions are limited to the 8 trained bark classes. For best "
                "results upload a bark texture photo similar to the bundled dataset.")

# ============================================================================
# Stage 7 - Evaluation dashboard
# ============================================================================
elif key == "evaluation":
    stage_header(7, "Evaluation Dashboard",
                 "Model performance (accuracy / precision / recall / F1 / confusion "
                 "matrix), baselines, image-quality metrics and computational "
                 "efficiency — Stages 2-8 quantified.")
    if not os.path.isfile(METRICS_PATH):
        st.warning("No metrics found — run `python train.py` and `python evaluate.py` first.")
    else:
        metrics = json.load(open(METRICS_PATH))
        sel = metrics["selected_model"]
        sel_m = metrics["models"][sel]

        st.markdown("### Selected model on the unseen test set")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Model", sel)
        k2.metric("Accuracy", f"{sel_m['accuracy']*100:.1f}%")
        k3.metric("F1 macro", f"{sel_m['f1_macro']:.3f}")
        k4.metric("F1 weighted", f"{sel_m['f1_weighted']:.3f}")
        k5.metric("Predict time", f"{sel_m['predict_time_s']*1000:.1f} ms / test set")

        if "cv_f1_macro_mean" in sel_m:
            st.caption(f"5-fold cross-validation macro-F1: "
                       f"{sel_m['cv_f1_macro_mean']:.3f} ± {sel_m['cv_f1_macro_std']:.3f}")

        c1, c2 = st.columns(2)
        if os.path.isfile(os.path.join(FIGURES_DIR, "confusion_matrix.png")):
            c1.image(os.path.join(FIGURES_DIR, "confusion_matrix.png"),
                     caption="Confusion matrix (test set)", width='stretch')
        if os.path.isfile(os.path.join(FIGURES_DIR, "model_comparison.png")):
            c2.image(os.path.join(FIGURES_DIR, "model_comparison.png"),
                     caption="Baseline comparison", width='stretch')
        if os.path.isfile(os.path.join(FIGURES_DIR, "feature_importance.png")):
            st.image(os.path.join(FIGURES_DIR, "feature_importance.png"),
                     caption="Feature importance (texture vs colour vs shape)",
                     width=520)

        st.markdown("### Per-class report (test set)")
        st.dataframe(pd.DataFrame(metrics["models"][sel]["per_class_report"]).T,
                     width='stretch')

        bench_path = os.path.join(ROOT, "outputs", "efficiency_benchmark.json")
        if os.path.isfile(bench_path):
            bench = json.load(open(bench_path))
            st.markdown("### Computational efficiency (ms / image)")
            st.dataframe(pd.DataFrame(bench["benchmark"]), width='stretch')
            fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
            names_b = [r["stage"] for r in bench["benchmark"]]
            vals_b = [r["ms_per_image"] for r in bench["benchmark"]]
            ax.barh(range(len(names_b)), vals_b, color="#2563eb")
            ax.set_yticks(range(len(names_b)))
            ax.set_yticklabels(names_b, fontsize=7.5)
            ax.invert_yaxis()
            ax.set_xlabel("ms / image (log scale)")
            ax.set_xscale("log")
            render_fig(fig)

            st.markdown("### Enhancement quality (representative image)")
            st.dataframe(pd.DataFrame(bench["enhancement_quality"]), width='stretch')

        st.markdown("### Limitations")
        st.markdown(open(os.path.join(ROOT, "report", "EVALUATION_REPORT.md")).read().split(
            "## 6. Known limitations")[-1])

# ============================================================================
# Stage 8 - Export & About
# ============================================================================
elif key == "about":
    stage_header(8, "Result Export & Project Info",
                 "Session result export, dataset card, project structure, "
                 "run & deployment instructions.")
    st.markdown("### Session results")
    log = st.session_state.get("export_log", [])
    if log:
        st.dataframe(pd.DataFrame(log), width='stretch')
        export_log_download()
        if st.button("🗑️ Clear session log"):
            st.session_state["export_log"] = []
            st.rerun()
    else:
        st.caption("Run the workflow stages — every operation is logged here automatically.")

    st.markdown("### Dataset card")
    st.markdown(
        """
- **Source:** [BARKVN50 — Bark Texture Images Classification](https://www.kaggle.com/datasets/saurabhshahane/barkvn50) (Kaggle, CC-BY-SA 4.0)
- **Bundled subset:** `data/dataset/` — 8 classes × 40 images (320 total, max side 512 px)
  selected as the largest classes of the raw 50-class / 5,578-image dataset.
- **Classes:** Anacardium occidentale (cashew), Carica papaya (papaya), Dipterocarpus alatus,
  Veitchia merrilli, Ficus microcarpa, Adenium species, Artocarpus heterophyllus (jackfruit), Musa (banana).
- **Full dataset:** download from Kaggle and run
  `python prepare_dataset.py --raw <path> --n-classes 8 --per-class 40`.
        """)

    st.markdown("### Project structure")
    st.code("""texture-vision-dip/
├── app.py                  # Streamlit integrated dashboard (this app)
├── train.py                # Stage 6: train & compare classifiers
├── evaluate.py             # Stage 8: unseen-data evaluation + efficiency benchmark
├── prepare_dataset.py      # curate subset from the raw Kaggle download
├── requirements.txt
├── src/
│   ├── acquisition.py      # Stage 1
│   ├── enhancement.py      # Stage 2
│   ├── frequency.py        # Stage 3
│   ├── segmentation.py     # Stage 4
│   ├── features.py         # Stage 5
│   ├── classifier.py       # Stage 6
│   └── metrics.py          # Stage 8
├── data/dataset/           # bundled texture dataset (8 classes)
├── sample_images/          # demo images for the dashboard
├── models/                 # trained model + labels + metrics.json
├── figures/                # training figures (confusion matrix, ...)
├── outputs/                # exported results (efficiency benchmark JSON)
└── report/                 # final evaluation report (limitations)
""")

    st.markdown("### Run locally")
    st.code("pip install -r requirements.txt\npython train.py      # (optional - model is bundled)\nstreamlit run app.py")
    st.markdown("### Deploy on Streamlit Community Cloud (free)")
    st.markdown(
        """
1. Push this repository to GitHub.
2. Log in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. *New app* → select the repo → main file `app.py` → Deploy.
        """)
