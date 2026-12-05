from pathlib import Path
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="Naive Bayes SMS Classifier", page_icon="📨", layout="wide")

@st.cache_data
def load_data(uploaded=None):
    if uploaded is not None:
        df = pd.read_csv(uploaded, encoding="latin-1")
    elif Path("data/spam.csv").exists():
        df = pd.read_csv("data/spam.csv", encoding="latin-1")
    else:
        df = pd.read_csv("data/sample_sms.csv")

    # Kaggle SMS Spam Collection uses v1/v2; local sample uses label/message.
    if {"v1", "v2"}.issubset(df.columns):
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
    elif {"label", "message"}.issubset(df.columns):
        df = df[["label", "message"]]
    else:
        st.error("CSV must contain either v1/v2 (Kaggle format) or label/message columns.")
        st.stop()
    df = df.dropna().drop_duplicates()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(["ham", "spam"])]
    return df

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\d+", " numbertoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

st.title("📨 Interactive Multinomial Naive Bayes SMS Spam Classifier")
st.caption("Applied Machine Learning assignment demo: prior → likelihood → posterior → prediction")

with st.sidebar:
    st.header("Controls")
    uploaded = st.file_uploader("Optional: upload Kaggle spam.csv", type="csv")
    alpha = st.slider("Laplace smoothing α", 0.1, 3.0, 1.0, 0.1)
    test_size = st.slider("Test-set fraction", 0.15, 0.40, 0.25, 0.05)
    st.info("If data/spam.csv is absent, the app uses a small included demonstration dataset. For final submission, add the Kaggle SMS Spam Collection as data/spam.csv.")

df = load_data(uploaded)
df["clean"] = df["message"].map(clean_text)

st.header("Step 1 — Inspect the labelled data")
c1, c2, c3 = st.columns(3)
c1.metric("Messages", len(df))
c2.metric("Ham", int((df.label == "ham").sum()))
c3.metric("Spam", int((df.label == "spam").sum()))
st.dataframe(df[["label", "message"]].head(12), use_container_width=True)

# Stratification requires enough examples in each class.
stratify = df["label"] if df["label"].value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=test_size, random_state=42, stratify=stratify
)
vectorizer = CountVectorizer(stop_words="english", min_df=1)
Xtr = vectorizer.fit_transform(X_train)
Xte = vectorizer.transform(X_test)
model = MultinomialNB(alpha=alpha)
model.fit(Xtr, y_train)
pred = model.predict(Xte)

st.header("Step 2 — Convert text into word-count features")
st.write("Multinomial Naive Bayes models token counts. CountVectorizer creates one feature per vocabulary term.")
st.write(f"Training documents: **{Xtr.shape[0]}** · Vocabulary size: **{Xtr.shape[1]}**")
terms = vectorizer.get_feature_names_out()
counts = np.asarray(Xtr.sum(axis=0)).ravel()
top = pd.DataFrame({"token": terms, "training_count": counts}).sort_values("training_count", ascending=False).head(15)
st.bar_chart(top.set_index("token"))

st.header("Step 3 — Learn priors and likelihoods")
priors = pd.DataFrame({"class": model.classes_, "P(class)": np.exp(model.class_log_prior_)})
st.dataframe(priors, hide_index=True, use_container_width=True)
st.latex(r"P(C\mid x_1,\ldots,x_n) \propto P(C)\prod_{i=1}^{n}P(x_i\mid C)")
st.write("Laplace smoothing prevents unseen tokens from receiving zero probability.")

st.header("Step 4 — Test-set evaluation")
acc = accuracy_score(y_test, pred)
prec = precision_score(y_test, pred, pos_label="spam", zero_division=0)
rec = recall_score(y_test, pred, pos_label="spam", zero_division=0)
f1 = f1_score(y_test, pred, pos_label="spam", zero_division=0)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{acc:.3f}")
m2.metric("Spam precision", f"{prec:.3f}")
m3.metric("Spam recall", f"{rec:.3f}")
m4.metric("Spam F1", f"{f1:.3f}")
cm = confusion_matrix(y_test, pred, labels=["ham", "spam"])
fig, ax = plt.subplots(figsize=(4.5, 3.5))
im = ax.imshow(cm)
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, str(v), ha="center", va="center")
ax.set_xticks([0, 1], ["ham", "spam"])
ax.set_yticks([0, 1], ["ham", "spam"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")
fig.colorbar(im, ax=ax)
st.pyplot(fig)

st.header("Step 5 — Interactive prediction and Bayesian evidence")
default_msg = "Congratulations! You won a free cash prize. Claim now!"
message = st.text_area("Enter an SMS message", default_msg, height=100)
clean = clean_text(message)
vec = vectorizer.transform([clean])
probs = model.predict_proba(vec)[0]
prediction = model.classes_[int(np.argmax(probs))]

pcols = st.columns(len(model.classes_))
for col, cls, p in zip(pcols, model.classes_, probs):
    col.metric(f"Posterior P({cls} | message)", f"{p:.4f}")
st.success(f"Prediction: **{prediction.upper()}**")

present_idx = vec.indices
if len(present_idx):
    rows = []
    for idx in present_idx:
        token = terms[idx]
        count = int(vec[0, idx])
        row = {"token": token, "count": count}
        for ci, cls in enumerate(model.classes_):
            row[f"P({token}|{cls})"] = float(np.exp(model.feature_log_prob_[ci, idx]))
            row[f"log evidence for {cls}"] = float(count * model.feature_log_prob_[ci, idx])
        rows.append(row)
    evidence = pd.DataFrame(rows)
    st.subheader("Token-by-token evidence")
    st.dataframe(evidence, use_container_width=True, hide_index=True)
else:
    st.warning("None of the entered words are in the learned vocabulary. Try another message.")

with st.expander("Show log-posterior calculation"):
    st.write("Naive Bayes adds log probabilities to avoid numerical underflow:")
    st.latex(r"\log P(C\mid x) = \mathrm{constant}+\log P(C)+\sum_i x_i\log P(w_i\mid C)")
    joint = model._joint_log_likelihood(vec)[0]
    calc = pd.DataFrame({"class": model.classes_, "log prior + log likelihood": joint, "normalized posterior": probs})
    st.dataframe(calc, hide_index=True, use_container_width=True)

st.header("What this demonstrates")
st.markdown("""
1. **Prior:** how common each class is in training data.  
2. **Likelihood:** how strongly each token is associated with each class.  
3. **Naive assumption:** token evidence is conditionally independent given the class.  
4. **Posterior:** prior and token likelihoods are combined for each class.  
5. **Decision:** choose the class with the largest posterior probability.
""")
