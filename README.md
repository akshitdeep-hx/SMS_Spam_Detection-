# Interactive Naive Bayes SMS Spam Classifier

Applied Machine Learning end-semester assignment project demonstrating Multinomial Naive Bayes through an interactive animated spam-detection experience with Streamlit.

## Dataset
For the final submission, download **SMS Spam Collection Dataset** from Kaggle:
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

Place the downloaded `spam.csv` at:

```text
data/spam.csv
```

The app also includes a small original sample dataset so it can run before the Kaggle file is added.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy with GitHub + Streamlit Community Cloud
1. Create a GitHub repository, e.g. `naive-bayes-streamlit-assignment`.
2. Upload this project, including `streamlit_app.py`, `requirements.txt`, `data/`, and the report source.
3. Go to https://share.streamlit.io and sign in/connect with GitHub.
4. Click **Create app** → **Yup, I have an app**.
5. Select your repository, branch `main`, and entrypoint `streamlit_app.py`.
6. Click **Deploy**.
7. Copy the resulting `https://...streamlit.app` URL into the LaTeX report.

## Suggested Git commands

```bash
git init
git add .
git commit -m "Initial Naive Bayes assignment"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/naive-bayes-streamlit-assignment.git
git push -u origin main
```

## Submission checklist
- Compiled report PDF
- Overleaf source ZIP
- 3+ self-made figures with captions and in-text references
- Streamlit app link
- GitHub repository link
- 3–4 screenshots/key frames of the app in the report
- Instructions explaining how to run the app


## Animated demo
The main Streamlit screen accepts an SMS, animates the analysis pipeline, then displays the real Multinomial Naive Bayes spam/ham posterior probabilities. Technical evidence and model metrics are available in expandable sections.
