from pathlib import Path
import re
import time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="Animated Naive Bayes Spam Detector", page_icon="📨", layout="wide")

st.markdown("""
<style>
.main-title {text-align:center; font-size:2.25rem; font-weight:800; margin-bottom:.15rem;}
.subtitle {text-align:center; opacity:.72; margin-bottom:1.5rem;}
.result-spam {padding:1.4rem; border:2px solid #e53935; border-radius:18px; text-align:center; background:rgba(229,57,53,.08);}
.result-safe {padding:1.4rem; border:2px solid #2e7d32; border-radius:18px; text-align:center; background:rgba(46,125,50,.08);}
.result-big {font-size:2rem; font-weight:800;}
.scanbox {padding:1rem; border:1px solid rgba(128,128,128,.35); border-radius:14px; text-align:center;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data(uploaded=None):
    if uploaded is not None:
        df = pd.read_csv(uploaded, encoding="latin-1")
    elif Path("data/spam.csv").exists():
        df = pd.read_csv("data/spam.csv", encoding="latin-1")
    else:
        df = pd.read_csv("data/sample_sms.csv")
    if {"v1", "v2"}.issubset(df.columns):
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
    elif {"label", "message"}.issubset(df.columns):
        df = df[["label", "message"]]
    else:
        st.error("CSV must contain v1/v2 (Kaggle format) or label/message columns.")
        st.stop()
    df = df.dropna().drop_duplicates()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    return df[df["label"].isin(["ham", "spam"])]

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\d+", " numbertoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

st.markdown('<div class="main-title">📨 Naive Bayes Spam Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Enter a message and watch the classifier analyse it in real time.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Model settings")
    uploaded = st.file_uploader("Optional Kaggle spam.csv", type="csv")
    alpha = st.slider("Laplace smoothing α", 0.1, 3.0, 1.0, 0.1)
    test_size = st.slider("Test-set fraction", 0.15, 0.40, 0.25, 0.05)
    st.caption("For final submission, place Kaggle SMS Spam Collection at data/spam.csv.")

df = load_data(uploaded)
df["clean"] = df["message"].map(clean_text)
stratify = df["label"] if df["label"].value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(df["clean"], df["label"], test_size=test_size, random_state=42, stratify=stratify)
vectorizer = CountVectorizer(stop_words="english", min_df=1)
Xtr = vectorizer.fit_transform(X_train)
Xte = vectorizer.transform(X_test)
model = MultinomialNB(alpha=alpha).fit(Xtr, y_train)
pred = model.predict(Xte)
terms = vectorizer.get_feature_names_out()

message = st.text_area("SMS message", "Congratulations! You won a free cash prize. Claim now!", height=130, placeholder="Type or paste an SMS here...")
left, right = st.columns([1, 3])
with left:
    analyze = st.button("🔍 Analyze SMS", type="primary", use_container_width=True)
with right:
    st.caption("Try changing the message to compare normal conversation with promotional/scam-like text.")

if analyze:
    if not message.strip():
        st.warning("Enter a message before analysing it.")
    else:
        clean = clean_text(message)
        vec = vectorizer.transform([clean])
        probs = model.predict_proba(vec)[0]
        prob_map = dict(zip(model.classes_, probs))
        spam_prob = float(prob_map.get("spam", 0.0))
        ham_prob = float(prob_map.get("ham", 0.0))
        prediction = "spam" if spam_prob >= ham_prob else "ham"

        status = st.empty()
        bar = st.progress(0, text="Preparing message...")
        phases = [(12, "Reading incoming SMS..."), (32, "Cleaning and tokenising text..."), (55, "Checking learned word evidence..."), (78, "Combining Naive Bayes probabilities..."), (100, "Classification complete.")]
        for target, label in phases:
            status.markdown(f'<div class="scanbox">🔎 <b>{label}</b></div>', unsafe_allow_html=True)
            start = bar._value if hasattr(bar, "_value") else max(0, target-20)
            for p in range(max(0, target-18), target + 1, 6):
                bar.progress(min(p, 100), text=label)
                time.sleep(0.035)
        time.sleep(0.15)
        status.empty(); bar.empty()

        result = st.empty()
        if prediction == "spam":
            result.markdown(f'<div class="result-spam"><div class="result-big">🚨 SPAM DETECTED</div><div>Naive Bayes spam confidence: <b>{spam_prob:.1%}</b></div></div>', unsafe_allow_html=True)
        else:
            result.markdown(f'<div class="result-safe"><div class="result-big">✅ MESSAGE LOOKS SAFE</div><div>Naive Bayes ham confidence: <b>{ham_prob:.1%}</b></div></div>', unsafe_allow_html=True)

        st.write("")
        c1, c2 = st.columns(2)
        c1.metric("Spam probability", f"{spam_prob:.2%}")
        c2.metric("Ham probability", f"{ham_prob:.2%}")
        st.progress(spam_prob, text=f"Spam probability: {spam_prob:.1%}")

        with st.expander("🧠 Why did Naive Bayes classify it this way?", expanded=True):
            present_idx = vec.indices
            if len(present_idx):
                rows = []
                for idx in present_idx:
                    token = terms[idx]
                    count = int(vec[0, idx])
                    class_log = {cls: model.feature_log_prob_[ci, idx] for ci, cls in enumerate(model.classes_)}
                    ham_log = class_log.get("ham", -np.inf)
                    spam_log = class_log.get("spam", -np.inf)
                    score = float(spam_log - ham_log)
                    rows.append({"Recognised word": token, "Count": count, "Evidence": "Spam" if score > 0 else "Ham", "Spam-vs-Ham log evidence": score})
                evidence = pd.DataFrame(rows).sort_values("Spam-vs-Ham log evidence", ascending=False)
                st.dataframe(evidence, hide_index=True, use_container_width=True)
                st.caption("Positive evidence values favour spam; negative values favour ham. The final decision combines all recognised words with the learned class prior.")
            else:
                st.info("The entered words were not present in the training vocabulary, so the model relies mainly on its learned class prior.")

with st.expander("📊 Model performance and dataset details"):
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, pos_label="spam", zero_division=0)
    rec = recall_score(y_test, pred, pos_label="spam", zero_division=0)
    f1 = f1_score(y_test, pred, pos_label="spam", zero_division=0)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc:.3f}"); m2.metric("Spam precision", f"{prec:.3f}"); m3.metric("Spam recall", f"{rec:.3f}"); m4.metric("Spam F1", f"{f1:.3f}")
    st.write(f"Dataset: **{len(df)} messages** · Training: **{len(X_train)}** · Test: **{len(X_test)}** · Vocabulary: **{Xtr.shape[1]} words**")
    cm = confusion_matrix(y_test, pred, labels=["ham", "spam"])
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    im = ax.imshow(cm)
    for (i, j), v in np.ndenumerate(cm): ax.text(j, i, str(v), ha="center", va="center")
    ax.set_xticks([0, 1], ["ham", "spam"]); ax.set_yticks([0, 1], ["ham", "spam"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax); st.pyplot(fig)

with st.expander("ℹ️ How the classifier works"):
    st.markdown("""
The app uses **CountVectorizer + Multinomial Naive Bayes**. It learns how frequently words occur in ham and spam messages. For a new SMS, it combines the class prior with the learned word likelihoods and selects the class with the larger posterior probability. **Laplace smoothing** prevents unseen/rare vocabulary from producing zero likelihoods.

The scanning sequence is a **visual animation of the classification pipeline**; the final probabilities are produced by the trained machine-learning model using `predict_proba()`.
""")
    st.latex(r"P(C\mid x_1,\ldots,x_n) \propto P(C)\prod_{i=1}^{n}P(x_i\mid C)")
