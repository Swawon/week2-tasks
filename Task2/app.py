import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from nlp_pipeline import preprocess_text, get_pos_tags, get_sentiment_scores, get_top_frequencies, get_ngrams

st.set_page_config(page_title="NLTK Text Analytics App", layout="wide")

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Data Explorer", "Analysis Dashboard"])

# File Upload
uploaded_file = st.sidebar.file_uploader("Upload a .txt file", type="txt")

if uploaded_file:
    text = uploaded_file.read().decode('utf-8')
else:
    st.info("No file uploaded. Using sample text.")
    with open("sample_text.txt", "r", encoding="utf-8") as f:
        text = f.read()

# Preprocessing
sentences = nltk.sent_tokenize(text)
tokens = preprocess_text(text)
tagged = get_pos_tags(tokens)
sentiments = get_sentiment_scores(sentences)

# Pages
if page == "Data Explorer":
    st.title("📄 Data Explorer")
    st.subheader("Raw Text")
    st.write(text[:1000] + "...")
    st.subheader("Tokenized Words")
    st.write(tokens[:50])
    st.subheader("POS Tagging")
    st.dataframe(pd.DataFrame(tagged, columns=['Word', 'POS']))

elif page == "Analysis Dashboard":
    st.title("📊 Analysis Dashboard")
    st.subheader("Top Words Frequency")
    top_words = get_top_frequencies(tokens)
    words, freqs = zip(*top_words)
    fig, ax = plt.subplots()
    ax.bar(words, freqs)
    plt.xticks(rotation=45)
    st.pyplot(fig)

    st.subheader("Bigrams")
    bigrams = get_ngrams(tokens, n=2)
    labels = [' '.join(bg) for bg, _ in bigrams]
    counts = [c for _, c in bigrams]
    fig, ax = plt.subplots()
    ax.bar(labels, counts)
    plt.xticks(rotation=45)
    st.pyplot(fig)

    st.subheader("Trigrams")
    trigrams = get_ngrams(tokens, n=3)
    labels = [' '.join(tg) for tg, _ in trigrams]
    counts = [c for _, c in trigrams]
    fig, ax = plt.subplots()
    ax.bar(labels, counts)
    plt.xticks(rotation=45)
    st.pyplot(fig)

    st.subheader("Sentiment Trend")
    df_sentiment = pd.DataFrame({'Sentence': sentences, 'Sentiment Score': sentiments})
    st.line_chart(df_sentiment['Sentiment Score'])
