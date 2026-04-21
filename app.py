import streamlit as st
import pandas as pd
import numpy as np
import nltk
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
import re
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import os
import wget
import zipfile

# ---------------------------
# NLTK Setup
# ---------------------------
@st.cache_resource
def download_nltk():
    nltk.download('punkt')
    nltk.download('stopwords')

download_nltk()

# ---------------------------
# Download GloVe
# ---------------------------
def download_glove():
    url = "http://nlp.stanford.edu/data/glove.6B.zip"
    if not os.path.exists("glove.6B.100d.txt"):
        st.info("Downloading GloVe (first time only)...")
        wget.download(url, "glove.zip")
        with zipfile.ZipFile("glove.zip", 'r') as z:
            z.extract("glove.6B.100d.txt")
        os.remove("glove.zip")

# ---------------------------
# Load Embeddings
# ---------------------------
@st.cache_resource
def load_embeddings():
    download_glove()
    embeddings = {}
    with open("glove.6B.100d.txt", encoding="utf-8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype="float32")
            embeddings[word] = vector
    return embeddings

# ---------------------------
# Clean Text
# ---------------------------
def clean_text(text):
    sentences = sent_tokenize(text)

    stop_words = set(stopwords.words("english"))
    clean_sentences = []

    for sent in sentences:
        sent = re.sub("[^a-zA-Z]", " ", sent)
        words = sent.lower().split()
        words = [w for w in words if w not in stop_words and len(w) > 2]
        clean_sentences.append(" ".join(words))

    return sentences, clean_sentences

# ---------------------------
# Sentence Vectors
# ---------------------------
def sentence_vectors(clean_sentences, embeddings):
    vectors = []

    for sent in clean_sentences:
        if sent:
            words = sent.split()
            vec = np.zeros((100,))

            for w in words:
                vec += embeddings.get(w, np.zeros((100,)))

            vec = vec / (len(words) + 1e-3)

            # normalize
            norm = np.linalg.norm(vec)
            if norm != 0:
                vec = vec / norm
        else:
            vec = np.zeros((100,))

        vectors.append(vec)

    return vectors

# ---------------------------
# Similarity Matrix
# ---------------------------
def build_similarity_matrix(vectors):
    n = len(vectors)
    sim_mat = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i != j:
                sim_mat[i][j] = cosine_similarity(
                    vectors[i].reshape(1, -1),
                    vectors[j].reshape(1, -1)
                )[0][0]

    return sim_mat

# ---------------------------
# Select Top Sentences (FIXED)
# ---------------------------
def select_sentences(ranked, top_n):
    return [ranked[i][1] for i in range(min(top_n, len(ranked)))]

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="Text Summarizer", layout="wide")

st.title("📝 AI Text Summarizer (Improved TextRank)")

summary_len = st.sidebar.slider("Summary Length", 1, 10, 3)

text_input = st.text_area("Enter text:", height=300)

if st.button("Summarize"):

    if not text_input.strip():
        st.error("Enter text first.")
    else:
        with st.spinner("Processing..."):

            embeddings = load_embeddings()

            sentences, clean_sentences = clean_text(text_input)

            if len(sentences) < 2:
                st.warning("Not enough content to summarize.")
            else:
                vectors = sentence_vectors(clean_sentences, embeddings)

                sim_mat = build_similarity_matrix(vectors)

                graph = nx.from_numpy_array(sim_mat)
                scores = nx.pagerank(graph)

                ranked = sorted(
                    ((scores[i], s) for i, s in enumerate(sentences)),
                    reverse=True
                )

                summary_sentences = select_sentences(ranked, summary_len)

                summary = " ".join(summary_sentences)

                st.subheader("Summary")
                st.success(summary)
