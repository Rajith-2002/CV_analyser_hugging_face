import streamlit as st
from dotenv import load_dotenv, find_dotenv
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
import PyPDF2
import docx

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------
load_dotenv(find_dotenv())

# --------------------------------------------------
# Load pretrained model once
# --------------------------------------------------
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    model = AutoModel.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    return tokenizer, model

tokenizer, model = load_model()

# --------------------------------------------------
# Helper functions
# --------------------------------------------------
def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

def extract_text_from_docx(file):
    doc = docx.Document(file)
    text = ""
    for para in doc.paragraphs:
        text += para.text + " "
    return text

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size())
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
        input_mask_expanded.sum(1), min=1e-9
    )

def get_embedding(text):
    encoded = tokenizer(
        text,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )
    with torch.no_grad():
        model_output = model(**encoded)

    embedding = mean_pooling(
        model_output, encoded["attention_mask"]
    )
    return embedding[0].numpy()

def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )

# --------------------------------------------------
# Streamlit UI
# --------------------------------------------------
st.title("📄 Resume Classification & Matching System")
st.write("Upload resumes (PDF / DOCX) and match them with job description")

job_description = st.text_area(
    "🧾 Enter Job Description / Required Skills",
    height=150
)

uploaded_resumes = st.file_uploader(
    "📂 Upload Resumes (PDF / DOCX)",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

# --------------------------------------------------
# Matching Logic
# --------------------------------------------------
if st.button("🔍 Match Resumes"):

    if not job_description or not uploaded_resumes:
        st.warning("Please enter job description and upload resumes")
    else:
        with st.spinner("Processing resumes..."):

            jd_embedding = get_embedding(job_description)
            results = []

            for resume in uploaded_resumes:

                if resume.name.endswith(".pdf"):
                    resume_text = extract_text_from_pdf(resume)

                elif resume.name.endswith(".docx"):
                    resume_text = extract_text_from_docx(resume)

                else:
                    continue

                resume_embedding = get_embedding(resume_text)
                score = cosine_similarity(jd_embedding, resume_embedding)

                results.append({
                    "resume": resume.name,
                    "score": round(float(score), 3)
                })

            results.sort(key=lambda x: x["score"], reverse=True)

        st.success("Resume matching completed ✅")

        st.write("### 📊 Matching Results")
        for r in results:
            st.write(f"**{r['resume']}** → Similarity Score: `{r['score']}`")
