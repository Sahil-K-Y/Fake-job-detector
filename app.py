import streamlit as st
import torch
import easyocr
import numpy as np

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from PIL import Image

st.set_page_config(
    page_title="JobPick - Fake Job Detection",
    page_icon="🔍",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color: #f8fbff;
    color: #0f172a;
}

header[data-testid="stHeader"] {
    background-color: #f8fbff;
}

.block-container {
    max-width: 1040px;
    padding-top: 2rem;
    padding-bottom: 2.5rem;
}

h1, h2, h3 {
    color: #0f172a !important;
    font-family: Arial, sans-serif;
}

p, [data-testid="stMarkdownContainer"] p {
    color: #334155;
}

[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
label {
    color: #1e293b !important;
    font-weight: 600;
}

.header-card {
    background-color: #ffffff;
    border: 1px solid #dbeafe;
    border-left: 5px solid #2563eb;
    border-radius: 12px;
    padding: 1.35rem 1.6rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.06);
}

.header-card h1 {
    margin: 0 0 0.25rem 0;
    font-size: 1.9rem;
}

.header-card p {
    margin: 0;
    color: #475569;
    font-size: 0.96rem;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #ffffff;
    border: 1px solid #dbeafe !important;
    border-radius: 12px !important;
    padding: 0.5rem 0.75rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}

[data-testid="stBaseButton-primary"],
.stButton > button[kind="primary"] {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px;
    padding: 0.55rem 1.25rem;
    font-weight: 600;
}

[data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover {
    background-color: #1d4ed8 !important;
    color: #ffffff !important;
}

.stTextArea textarea {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border: 1px solid #bfdbfe !important;
    border-radius: 8px;
}

.stTextArea textarea::placeholder {
    color: #94a3b8 !important;
}

[data-testid="stFileUploader"] section {
    background-color: #f0f7ff !important;
    border: 1.5px dashed #93c5fd !important;
    border-radius: 10px;
}

[data-testid="stFileUploader"] section * {
    color: #1e293b !important;
}

[data-testid="stFileUploader"] button {
    background-color: #ffffff !important;
    color: #1d4ed8 !important;
    border: 1px solid #bfdbfe !important;
    border-radius: 8px;
}

[data-testid="stMetric"] {
    background-color: #f0f7ff;
    border: 1px solid #dbeafe;
    border-radius: 10px;
    padding: 0.85rem 1rem;
}

[data-testid="stMetricLabel"] * {
    color: #475569 !important;
}

[data-testid="stMetricValue"] * {
    color: #0f172a !important;
}

[data-testid="stCaptionContainer"] * {
    color: #64748b !important;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    """
    <div class="header-card">
        <h1>🔍 JobPick</h1>
        <p>AI-Powered Fake Job Detection — Analyze job descriptions, messages, and job posters to identify potentially fraudulent job offers.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = str(Path(__file__).resolve().parent)


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model


tokenizer, model = load_model()


@st.cache_resource
def load_ocr():
    reader = easyocr.Reader(["en"], gpu=False)
    return reader


def predict_job(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )
    with torch.no_grad():
        output = model(**inputs)
    probability = torch.softmax(output.logits, dim=1)[0]
    prediction = torch.argmax(probability).item()

    return {
        "Prediction": "Fake job" if prediction == 1 else "Real job",
        "Fake score": probability[1].item() * 100,
        "Real score": probability[0].item() * 100
    }


def show_result(result, heading):
    st.subheader(heading)
    if result["Prediction"] == "Fake job":
        st.error("⚠️ Potential Fake Job Detected")
    else:
        st.success("✅ Predicted as Real Job")

    col1, col2 = st.columns(2)
    col1.metric("Fake Score", f'{result["Fake score"]:.2f}%')
    col2.metric("Real Score", f'{result["Real score"]:.2f}%')
    st.caption("Model scores are predictions, not guarantees of authenticity.")


with st.container(border=True):
    st.header("📝 Job Description Analysis")

    job_text = st.text_area(
        "Paste Job Description or Job Message",
        height=190,
        placeholder="Paste the job description, recruitment message or job article here..."
    )

    if st.button("Analyze Job", type="primary"):
        if job_text.strip():
            with st.spinner("Analyzing job description..."):
                result = predict_job(job_text)
            show_result(result, "Detection Result")
        else:
            st.warning("Please paste a job description first.")


st.write("")

with st.container(border=True):
    st.header("🖼️ Job Poster / Screenshot Analysis (OCR)")

    upload_file = st.file_uploader(
        "Upload Job Poster",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if upload_file is not None:
        if st.session_state.get("last_uploaded_file") != upload_file.name:
            st.session_state["last_uploaded_file"] = upload_file.name
            st.session_state["extracted_text"] = ""

        image = Image.open(upload_file).convert("RGB")
        col_img, col_ocr = st.columns([1, 1.2], gap="large")

        with col_img:
            st.image(
                image,
                caption="Uploaded Job Poster",
                width="stretch"
            )

        with col_ocr:
            if st.button("Extract Text", type="primary"):
                with st.spinner("Extracting text from image..."):
                    reader = load_ocr()
                    extracted_lines = reader.readtext(
                        np.array(image),
                        detail=0,
                        paragraph=True
                    )
                    extracted_text = "\n".join(extracted_lines).strip()
                st.session_state["extracted_text"] = extracted_text
                if not extracted_text:
                    st.warning("No readable text found in this image.")

            if st.session_state.get("extracted_text"):
                edited_text = st.text_area(
                    "OCR Extracted Text",
                    value=st.session_state["extracted_text"],
                    height=190
                )
                if st.button("Predict Job Authenticity", type="primary"):
                    if edited_text.strip():
                        with st.spinner("Analyzing extracted text..."):
                            result = predict_job(edited_text)
                        show_result(result, "Image Detection Result")
                    else:
                        st.warning("Extracted text is empty.")