"""Job advert risk checker. Run: streamlit run app.py"""
import html
import re
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Job advert checker", page_icon="🔎")

HERE = Path(__file__).parent
SIGNS = {
    "Mentions a fee or deposit (check who is meant to pay)": r"(registration|security|processing|training|joining)\s+(fee|deposit|charges)",
    "Mentions WhatsApp or Telegram": r"whats\s?app|telegram",
    "Mentions CNIC, OTP or bank details": r"\b(cnic|otp|bank (account|details)|card pin)\b",
    "Promises easy or guaranteed income": r"guaranteed (income|earning)|earn .{0,20}(daily|per day)",
}

def clean(text):  # same cleaning as in training
    text = html.unescape(text)
    text = re.sub(r"#(?:URL|EMAIL|PHONE)_\w*#?|\[[A-Z]+\]|<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()

@st.cache_resource
def load_model():
    return joblib.load(HERE / "final_model.joblib")

@st.cache_data
def load_data():
    return pd.read_csv(HERE / "app_data.csv")

st.title("Check a job advert before you apply")
check, findings, about = st.tabs(["Check an advert", "Our findings", "Data and limitations"])

with check:
    title = st.text_input("Job title", max_chars=200)
    body = st.text_area("Job description (English)", height=220, max_chars=20000)
    if st.button("Check advert", type="primary"):
        text = clean(f"{title} {body}")
        try:
            bundle = load_model()
            model = bundle["model"]
            if len(clean(body).split()) < 20:
                st.warning("Paste a longer description, at least 20 words.")
            elif model["tfidf"].transform([text]).nnz < 5:
                st.warning("Too few words are recognised. Paste an advert written in English.")
            else:
                method = getattr(model, bundle["score_method"])
                result = method([text])
                score = float(result[0, 1] if bundle["score_method"] == "predict_proba" else result[0])
                if score >= bundle["threshold"]:
                    st.error("Flagged for checking: the wording resembles fake adverts in the training data.")
                else:
                    st.info("Not flagged. This does not prove the job is genuine.")
                st.write(f"Model score: **{score:.2f}** (flag at {bundle['threshold']:.2f} or higher). "
                         "It is not the probability that the job is fake.")
                found = [name for name, pattern in SIGNS.items() if re.search(pattern, text, re.I)]
                if found:
                    st.write("Words worth a closer look (simple keyword rules, separate from the model):")
                    for name in found:
                        st.write("- " + name)
        except Exception:
            st.error("The advert could not be checked. Reload the page and try again.")

with findings:
    df = load_data()
    a, b, c = st.columns(3)
    a.metric("Adverts collected", f"{len(df):,}")
    b.metric("Flagged for checking", int(df.flagged.sum()))
    c.metric("From Himalayas", f"{(df.source == 'himalayas').mean():.0%}")
    for column, heading in [("category", "Most common job categories"), ("job_type", "Job types"),
                            ("career_level", "Career levels")]:
        top = df[column].dropna().loc[lambda s: s != "Not specified"].value_counts().head(8).sort_values()
        st.subheader(heading)
        st.plotly_chart(px.bar(x=top.values, y=top.index, orientation="h", labels={"x": "adverts", "y": ""}))
    st.subheader("Model scores for our collected adverts")
    st.plotly_chart(px.histogram(df, x="risk_score", nbins=40, labels={"risk_score": "model score"}))
    st.caption("A flag is not proof of fraud. Our adverts have no real or fake labels.")

with about:
    st.markdown("""
**Where the data came from**
- We collected adverts from BrightSpyre (public job pages) and the [Himalayas](https://himalayas.app) API (mostly remote jobs).
- The model was trained and tested on EMSCAD, a public labelled dataset from Kaggle, not on our adverts.

**Model:** Logistic Regression on TF-IDF words. On held-out EMSCAD adverts: precision 0.72, recall 0.57, PR-AUC 0.67.

**Limitations**
- It missed 43% of fake adverts in the test.
- EMSCAD is older and mostly not Pakistani. Urdu and Roman Urdu are not supported.
- It reads wording only and does not verify the company, link or contact person.
- Short clerical or data-entry adverts can be flagged even when they are ordinary.
- Never call an employer a scammer based on this result.
""")
