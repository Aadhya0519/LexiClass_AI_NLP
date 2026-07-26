import re
import pickle
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="LexiClass AI",
    page_icon="⚖️",
    layout="wide"
)

# ---------- Custom CSS ----------
st.markdown("""
<style>

/* Main page padding */
.block-container{
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

/* Main title */
h1{
    font-size:42px !important;
    font-weight:bold;
}

/* Sub headings */
h2,h3{
    font-size:28px !important;
}

/* Normal text */
p, li{
    font-size:19px !important;
}

/* Text area */
textarea{
    font-size:18px !important;
}

/* Buttons */
.stButton>button{
    font-size:20px;
    font-weight:bold;
    border-radius:12px;
    height:55px;
}

/* Metrics */
[data-testid="stMetricValue"]{
    font-size:32px;
}

/* Sidebar width */
section[data-testid="stSidebar"]{
    width:320px !important;
}

/* Sidebar Font Size */
section[data-testid="stSidebar"] *{
    font-size:18px !important;
}


</style>
""", unsafe_allow_html=True)

MAX_LEN = 300

# ---------------- Load Model ----------------
@st.cache_resource
def load_artifacts():
    model = load_model("gru_case_category_model.h5")
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

model, tokenizer = load_artifacts()

# ---------------- Text Cleaning ----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------------- Prediction ----------------
def predict_case_category(judgement_text):
    cleaned = clean_text(judgement_text)

    seq = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(
        seq,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    prob = model.predict(padded, verbose=0)[0][0]

    label = "Criminal" if prob > 0.5 else "Civil"

    return label, float(prob)

# ======================================================
# Sidebar
# ======================================================

with st.sidebar:

    st.markdown("""
    <style>
    /* Forces all sidebar headings, bullet points, and text to solid black */
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3, 
    [data-testid="stSidebar"] h4, 
    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] span {
        color: #000000 !important;
    }
    
    /* Reduces default gaps between elements in the sidebar */
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div {
        gap: 0.5rem !important;
    }

    /* Reduces line dividers spacing */
    [data-testid="stSidebar"] hr {
        margin-top: 0.8rem !important;
        margin-bottom: 0.8rem !important;
    }

    /* Tightens top sidebar padding */
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1rem;
    }
    </style>

    <h2 style='margin-bottom: 2px; font-size: 24px; font-weight: 700;'>
        ⚖️ LexiClass AI
    </h2>

    <h4 style='margin-top: 8px; margin-bottom: 4px; font-size: 15px; font-weight: 700;'>
        About
    </h4>

    <p style='font-size: 13px; line-height: 1.3; margin-bottom: 4px;'>
        LexiClass AI is an NLP-based legal case classification system. 
        It predicts whether a legal case belongs to:
    </p>

    <ul style='font-size: 13px; line-height: 1.3; margin-top: 0px; margin-bottom: 6px; padding-left: 18px;'>
        <li>⚖️ <b>Civil</b></li>
        <li>🚔 <b>Criminal</b></li>
    </ul>

    <p style='font-size: 13px; line-height: 1.3; margin-top: 0px; margin-bottom: 4px;'>
        using a Deep Learning <b>GRU model</b>.
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    # Model Section with reduced margin
    st.markdown("<p style='font-size: 14px; font-weight: 700; margin-bottom: 2px;'>Model</p>", unsafe_allow_html=True)
    st.success("GRU Neural Network")

    # Dataset Section with reduced margin
    st.markdown("<p style='font-size: 14px; font-weight: 700; margin-bottom: 2px;'>Dataset</p>", unsafe_allow_html=True)
    st.info("Indian Legal Documents Classification Dataset")

    st.divider()

    # Developed By Section
    st.markdown("<p style='font-size: 14px; font-weight: 700; margin-bottom: 0px;'>Developed By</p>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 13.5px; margin-top: 0px; font-weight: 600;'>Manisha K</p>", unsafe_allow_html=True)

# ======================================================
# Main Page Header & Badge
# ======================================================

st.markdown("""
<style>
    /* Make side headings, labels, subheaders, and body text solid black */
    h2, h3, h4, h5, h6, label, p, .stMarkdown {
        color: #000000 !important;
    }
</style>

<div style="text-align:center; padding: 10px 0px 10px 0px;">
    <!-- Main heading kept in dark blue (#1E3A8A) -->
    <h1 style="font-size: 38px; color: #1E3A8A !important; margin-bottom: 2px; font-weight: 700;">
        ⚖️ LexiClass AI
    </h1>
    <h3 style="font-size: 19px; color: #111827 !important; margin-top: 0px; font-weight: 600;">
        Intelligent Legal Case Classification using Deep Learning
    </h3>
</div>
""", unsafe_allow_html=True)

# Best Model Badge
st.success("✅ **Best Model:** GRU")

# ======================================================
# Sample Cases
# ======================================================

samples = {
    "None": "",
    "Civil - Property Dispute":
    "The plaintiff filed a suit seeking partition of the ancestral property among all legal heirs.",
    "Civil - Contract Dispute":
    "The company filed a recovery suit against the supplier for breach of contract.",
    "Criminal - Murder":
    "The accused was arrested for committing murder with a deadly weapon.",
    "Criminal - Theft":
    "The police registered an FIR against the accused for theft and house trespassing."
}

selected = st.selectbox(
    "Choose a sample case (Optional)",
    list(samples.keys())
)

default_text = samples[selected]

judgement = st.text_area(
    "📝 Enter Legal Case Description",
    value=default_text,
    height=150,
    placeholder="Type or paste the legal case description here..."
)

# ======================================================
# Prediction Button
# ======================================================

if st.button("🔍 Predict Case Category", use_container_width=True):

    if judgement.strip() == "":
        st.warning("Please enter a legal case description.")
    else:
        with st.spinner("Analyzing legal document..."):
            label, prob = predict_case_category(judgement)

        confidence = prob if label == "Criminal" else 1 - prob

        st.divider()

        st.subheader("Prediction Result")

        if label == "Civil":
            st.success(f"⚖️ **Civil Case**")
        else:
            st.error(f"🚔 **Criminal Case**")

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence:.2%}",
            border=True
        )

        st.write("### Confidence Score")
        st.progress(confidence)

        st.write("### Probability Distribution")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Civil",
                f"{(1-prob):.2%}"
            )

        with col2:
            st.metric(
                "Criminal",
                f"{prob:.2%}"
            )

        with st.expander("Technical Details"):
            st.write(f"Raw Criminal Probability : **{prob:.4f}**")
            st.write("Decision Threshold : **0.50**")
            st.write(f"Maximum Sequence Length : **{MAX_LEN} tokens**")
    
# ======================================================
# Footer
# ======================================================

st.divider()

st.caption(
    "⚖️ LexiClass AI | Built using TensorFlow • Keras • Streamlit • NLP"
)