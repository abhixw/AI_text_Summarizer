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

# Download NLTK data
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt')
        nltk.download('punkt_tab')
    
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')

download_nltk_data()

# Helper to download GloVe
def download_glove():
    url = "http://nlp.stanford.edu/data/glove.6B.zip"
    zip_path = "glove.6B.zip"
    if not os.path.exists("glove.6B.100d.txt"):
        st.info("Downloading GloVe embeddings (this may take a few minutes)...")
        wget.download(url, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extract("glove.6B.100d.txt")
        os.remove(zip_path)
        st.success("GloVe embeddings downloaded!")

# Load GloVe embeddings
@st.cache_resource
def load_embeddings():
    download_glove()
    word_embeddings = {}
    with open('glove.6B.100d.txt', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            coefs = np.asarray(values[1:], dtype='float32')
            word_embeddings[word] = coefs
    return word_embeddings

# Preprocessing
def clean_text(text):
    sentences = sent_tokenize(text)
    clean_sentences = pd.Series(sentences).str.replace("[^a-zA-Z]", " ", regex=True)
    clean_sentences = [s.lower() for s in clean_sentences]
    stop_words = stopwords.words('english')
    def remove_stopwords(sen):
        sen_new = " ".join([i for i in sen if i not in stop_words])
        return sen_new
    clean_sentences = [remove_stopwords(r.split()) for r in clean_sentences]
    return sentences, clean_sentences

# Vectorization
def get_sentence_vectors(clean_sentences, word_embeddings):
    sentence_vectors = []
    for i in clean_sentences:
        if len(i) != 0:
            v = sum([word_embeddings.get(w, np.zeros((100,))) for w in i.split()]) / (len(i.split()) + 0.001)
        else:
            v = np.zeros((100,))
        sentence_vectors.append(v)
    return sentence_vectors

# Main Streamlit App
st.set_page_config(page_title="Text Summarizer", page_icon="📝", layout="wide")

st.sidebar.title("Configuration")
summary_length = st.sidebar.slider("Number of sentences in summary", min_value=1, max_value=10, value=3)

st.title("📝 AI Text Summarizer")
st.markdown("""
Summarize any text using the **TextRank algorithm** and **GloVe word embeddings**.
This app converts sentences into vectors, calculates their similarity, and ranks them based on importance.
""")

# Sample data loading
if os.path.exists("tennis_articles.csv"):
    if st.sidebar.button("Load Sample Data"):
        df = pd.read_csv("tennis_articles.csv", encoding="ISO-8859-1")
        sample_text = df['article_text'][0]
        st.session_state.text_input = sample_text

if 'text_input' not in st.session_state:
    st.session_state.text_input = ""

text_input = st.text_area("Paste your text here:", value=st.session_state.text_input, height=300, key="main_text_input")

if st.button("Summarize", type="primary"):
    if text_input:
        with st.spinner("Processing embeddings and calculating scores..."):
            try:
                # Load embeddings
                word_embeddings = load_embeddings()
                
                # Preprocess
                sentences, clean_sentences = clean_text(text_input)
                
                if len(sentences) < summary_length:
                    st.warning(f"The input text is too short. It only has {len(sentences)} sentences, but you requested a {summary_length} sentence summary.")
                else:
                    # Vectorize
                    sentence_vectors = get_sentence_vectors(clean_sentences, word_embeddings)
                    
                    # Similarity Matrix
                    sim_mat = np.zeros([len(sentences), len(sentences)])
                    for i in range(len(sentences)):
                        for j in range(len(sentences)):
                            if i != j:
                                sim_mat[i][j] = cosine_similarity(sentence_vectors[i].reshape(1, 100), sentence_vectors[j].reshape(1, 100))[0, 0]
                    
                    # PageRank
                    nx_graph = nx.from_numpy_array(sim_mat)
                    scores = nx.pagerank(nx_graph)
                    
                    # Ranking
                    ranked_sentences = sorted(((scores[i], s) for i, s in enumerate(sentences)), reverse=True)
                    
                    # Output
                    st.subheader("Summary")
                    summary = " ".join([ranked_sentences[i][1] for i in range(min(summary_length, len(ranked_sentences)))])
                    st.success(summary)
                    
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.error("Please enter some text to summarize.")

st.markdown("---")
st.caption("Powered by Streamlit, NLTK, and NetworkX")
