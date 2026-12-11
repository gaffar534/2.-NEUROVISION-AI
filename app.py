
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import hashlib

from PIL import Image
from datetime import datetime

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="NEUROVISION AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM LIGHT THEME
# =====================================================

st.markdown("""
<style>
    .stApp {
        background-color: #F5F8FC;
    }

    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E5EAF2;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1250px;
    }

    .hero {
        background: linear-gradient(120deg, #FFFFFF, #EAF2FF);
        padding: 28px;
        border-radius: 18px;
        border: 1px solid #DFE8F5;
        margin-bottom: 24px;
    }

    .hero-title {
        font-size: 32px;
        font-weight: 800;
        color: #17345C;
        margin-bottom: 5px;
    }

    .hero-subtitle {
        color: #62748B;
        font-size: 15px;
    }

    .metric-card {
        background: #FFFFFF;
        padding: 20px;
        border-radius: 14px;
        border: 1px solid #E4EAF2;
        min-height: 115px;
    }

    .metric-label {
        color: #718096;
        font-size: 13px;
    }

    .metric-value {
        color: #17345C;
        font-size: 25px;
        font-weight: 750;
        margin-top: 8px;
    }

    .result-card {
        background: #FFFFFF;
        border: 1px solid #DCE7F5;
        border-radius: 15px;
        padding: 22px;
    }

    .result-label {
        color: #718096;
        font-size: 13px;
    }

    .result-value {
        color: #1762A6;
        font-size: 27px;
        font-weight: 800;
        margin-top: 8px;
    }

    .section-title {
        color: #17345C;
        font-size: 21px;
        font-weight: 750;
        margin-bottom: 12px;
    }

    .small-note {
        color: #718096;
        font-size: 12px;
    }

    div.stButton > button {
        background-color: #2468B4;
        color: white;
        border: none;
        border-radius: 9px;
        padding: 10px 22px;
        font-weight: 650;
    }

    div.stButton > button:hover {
        background-color: #174F91;
        color: white;
    }

    .footer {
        text-align: center;
        color: #8492A6;
        font-size: 12px;
        padding: 25px 0 5px 0;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# CONSTANTS
# =====================================================

MODEL_PATH = "models/brain_mri_model_v3.keras"

CLASS_NAMES = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

IMG_SIZE = (224, 224)

# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Model loading failed: {e}")

# =====================================================
# SESSION STATE
# =====================================================

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "last_image_hash" not in st.session_state:
    st.session_state.last_image_hash = None

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# 🧠 NEUROVISION")
    st.caption("AI-powered MRI classification")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠  Dashboard")
    st.markdown("🔬  MRI Analysis")
    st.markdown("📊  Model Performance")
    st.markdown("📁  Analysis History")

    st.divider()

    st.markdown("### Model Information")

    st.write("**Architecture:** MobileNetV2")
    st.write("**Input size:** 224 × 224")
    st.write("**Output classes:** 4")
    st.write("**Test accuracy:** 82.31%")

    st.divider()

    if model_loaded:
        st.success("Model loaded successfully")
    else:
        st.error("Model unavailable")

    st.caption("Version 2.0 | Research Prototype")

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">🧠 NEUROVISION AI</div>
    <div class="hero-subtitle">
        Intelligent Brain MRI Image Classification
        | Deep Learning Research Platform
    </div>
</div>
""", unsafe_allow_html=True)

# =====================================================
# TOP METRICS
# =====================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">AI Architecture</div>
        <div class="metric-value">MobileNetV2</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Test Accuracy</div>
        <div class="metric-value">82.31%</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Classification Classes</div>
        <div class="metric-value">04</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Session Analyses</div>
        <div class="metric-value">
            {len(st.session_state.analysis_history)}
        </div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# =====================================================
# MRI ANALYSIS SECTION
# =====================================================

st.markdown(
    '<div class="section-title">MRI Image Analysis</div>',
    unsafe_allow_html=True
)

upload_col, preview_col = st.columns([1, 1.2])

with upload_col:

    st.markdown("#### Upload MRI Scan")

    uploaded_file = st.file_uploader(
        "Choose a brain MRI image",
        type=["jpg", "jpeg", "png"],
        help="Upload a JPG or PNG image."
    )

    st.caption(
        "Supported formats: JPG, JPEG and PNG"
    )

    st.info(
        "Upload an MRI image to generate an experimental "
        "four-class model prediction."
    )

with preview_col:

    st.markdown("#### Image Preview")

    image = None
    image_hash = None

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()
        image_hash = hashlib.sha256(image_bytes).hexdigest()

        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded MRI image",
                use_container_width=True
            )

            st.caption(
                f"Image dimensions: {image.width} × {image.height}"
            )

        except Exception:
            st.error("Unable to read this image.")

    else:
        st.markdown("""
        <div style="
            background:#FFFFFF;
            border:2px dashed #CBD8E8;
            border-radius:15px;
            padding:65px 15px;
            text-align:center;
            color:#718096;">
            <div style="font-size:40px;">🧠</div>
            <b>Waiting for MRI image</b>
            <p>Upload an image to preview it here.</p>
        </div>
        """, unsafe_allow_html=True)

# Clear old result when a different image is uploaded
if image_hash != st.session_state.last_image_hash:
    st.session_state.prediction_result = None

st.write("")

# =====================================================
# PREDICTION
# =====================================================

if uploaded_file is not None and image is not None:

    if st.button(
        "🔍 Analyze MRI Image",
        type="primary",
        use_container_width=True,
        disabled=not model_loaded
    ):

        with st.spinner("Analyzing image using MobileNetV2..."):

            try:

                resized_image = image.resize(IMG_SIZE)

                image_array = np.array(
                    resized_image,
                    dtype=np.float32
                )

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                # Model already includes MobileNetV2 preprocessing.
                # Do not call preprocess_input again.

                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_index = int(np.argmax(predictions))

                predicted_class = CLASS_NAMES[predicted_index]

                confidence = float(predictions[predicted_index])

                result = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "scores": predictions.tolist(),
                    "filename": uploaded_file.name,
                    "timestamp": datetime.now().strftime(
                        "%d-%m-%Y %H:%M:%S"
                    )
                }

                st.session_state.prediction_result = result
                st.session_state.last_image_hash = image_hash

                st.session_state.analysis_history.insert(
                    0,
                    {
                        "Time": result["timestamp"],
                        "Image": result["filename"],
                        "Prediction": predicted_class,
                        "Top Score": f"{confidence * 100:.2f}%"
                    }
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")

# =====================================================
# RESULTS
# =====================================================

result = st.session_state.prediction_result

if result is not None:

    st.divider()

    st.markdown(
        '<div class="section-title">Analysis Results</div>',
        unsafe_allow_html=True
    )

    result_col, score_col = st.columns([1, 1.3])

    with result_col:

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Predicted Category</div>
            <div class="result-value">{result["class"]}</div>
            <br>
            <div class="result-label">Highest Softmax Score</div>
            <div class="result-value">
                {result["confidence"] * 100:.2f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.caption(
            "The highest softmax score is not a calibrated "
            "measure of diagnostic probability."
        )

    with score_col:

        st.markdown("#### Classification Score Distribution")

        scores = result["scores"]

        for name, score in zip(CLASS_NAMES, scores):

            st.write(
                f"**{name} — {score * 100:.2f}%**"
            )

            st.progress(float(score))

    st.caption(
        f"Image: {result['filename']} | "
        f"Analyzed: {result['timestamp']}"
    )


# =====================================================
# MODEL PERFORMANCE DASHBOARD
# =====================================================

st.divider()

st.markdown(
    '<div class="section-title">Model Performance Analytics</div>',
    unsafe_allow_html=True
)

import os

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("#### Confusion Matrix")

    confusion_path = "results/confusion_matrix.png"

    if os.path.exists(confusion_path):
        st.image(
            confusion_path,
            use_container_width=True
        )
    else:
        st.info("Confusion matrix not available.")

with chart_col2:
    st.markdown("#### Class Performance")

    performance_path = "results/class_performance.png"

    if os.path.exists(performance_path):
        st.image(
            performance_path,
            use_container_width=True
        )
    else:
        st.info("Performance chart not available.")

st.markdown("#### Detailed Classification Report")

report_path = "results/classification_report.csv"

if os.path.exists(report_path):

    with open(report_path, "rb") as report_file:
        st.download_button(
            label="⬇ Download Classification Report",
            data=report_file,
            file_name="neurovision_classification_report.csv",
            mime="text/csv"
        )

    import pandas as pd

    report_df = pd.read_csv(
        report_path,
        index_col=0
    )

    st.dataframe(
        report_df.round(4),
        use_container_width=True
    )

else:
    st.info("Classification report not available.")

st.caption(
    "Performance metrics are based on the project's "
    "1,600-image test dataset."
)


st.divider()

st.markdown(
    '<div class="section-title">Recent Analysis History</div>',
    unsafe_allow_html=True
)

if st.session_state.analysis_history:

    history_df = pd.DataFrame(
        st.session_state.analysis_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("Clear Session History"):

        st.session_state.analysis_history = []
        st.session_state.prediction_result = None
        st.session_state.last_image_hash = None

        st.rerun()

else:

    st.info(
        "No analysis history yet. Upload an MRI image "
        "and run your first analysis."
    )

# =====================================================
# DISCLAIMER
# =====================================================

st.divider()

st.warning(
    "**Medical Disclaimer:** NEUROVISION AI is an educational "
    "and research prototype. It has not been clinically validated "
    "and must not be used for diagnosis, treatment decisions, "
    "or medical advice. Predictions may be incorrect."
)

# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    NEUROVISION AI | Brain MRI Classification Research Project
    <br>
    Built using Python, TensorFlow, MobileNetV2 and Streamlit
</div>
""", unsafe_allow_html=True)
