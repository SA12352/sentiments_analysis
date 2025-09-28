import streamlit as st
from transformers import pipeline

# Page config must be the very first Streamlit command
st.set_page_config(page_title="Sentiment Analysis with Transformers", layout="centered")

# Load model
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

# Title
st.title("Sentiment Analyser")

# Single review analysis
st.header("Analyze a Single Review")
user_input = st.text_area("Enter a customer review:")

if st.button("Analyze Sentiment"):
    if user_input.strip():
        result = sentiment_pipeline(user_input)[0]
        sentiment = result["label"]

        st.write(f"**Review:** {user_input}")
        st.write(f"**Sentiment:** {sentiment}")

        if sentiment == "POSITIVE":
            st.success("This is a Positive review!")
        else:
            st.error("This is a Negative review!")
    else:
        st.warning("Please enter a review to analyze.")



