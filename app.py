import streamlit as st
import joblib
import re

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

st.title("🎬 IMDb Sentiment Analysis")

review = st.text_area("Enter movie review:")

if st.button("Predict Sentiment"):
    cleaned = clean_text(review)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

    if prediction == 1:
        st.success("Positive Review 😊")
    else:
        st.error("Negative Review 😞")
