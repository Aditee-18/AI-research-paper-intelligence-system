# AI Research Paper Intelligence System

An NLP pipeline built to make sense of large collections of research papers. Given a natural language query, the system retrieves the most relevant papers, summarizes them, extracts keywords, and tags technical entities — all from a dataset of 15,000 ML/AI abstracts sourced from ArXiv.

Built during my internship as a hands-on exploration of how components like semantic search, vector databases, and information extraction fit together in a real pipeline.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Pipeline Overview](#pipeline-overview)
- [Components](#components)
  - [Data Cleaning](#1-data-cleaning)
  - [Sentence Embeddings](#2-sentence-embeddings)
  - [FAISS Vector Index](#3-faiss-vector-index)
  - [Hybrid Search](#4-hybrid-search)
  - [Summarization](#5-summarization-bart)
  - [Keyword Extraction](#6-keyword-extraction-keybert)
  - [Named Entity Recognition](#7-named-entity-recognition)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Project Structure](#project-structure)
- [What I Learned](#what-i-learned)

---

## Problem Statement

The volume of research papers published every year in machine learning and AI has grown to the point where finding relevant work is genuinely difficult. Keyword search misses papers that use different terminology. Reading abstracts one by one does not scale. This project addresses that by building a semantic search layer on top of a large paper collection, combined with automatic summarization and entity tagging so that a user can query in plain English and get structured, digestible results.

---

## Dataset

- **Source:** `CShorten/ML-ArXiv-Papers` via Hugging Face Datasets
- **Size used:** 15,000 papers (title + abstract)
- **Fields:** `title`, `abstract`
- **Combined field:** `paper_text` = title + " " + abstract, used as the primary input to the embedding model

---

## Pipeline Overview

```
User Query
    |
    v
Hybrid Search (FAISS + BM25)
    |
    v
Top-k Retrieved Papers
    |
    +---> BART Summarizer       --> Concise summary per paper
    |
    +---> KeyBERT               --> Top keyphrases per paper
    |
    +---> Rule-based NER        --> Tagged technical entities
```

---

## Components

### 1. Data Cleaning

Raw abstracts from ArXiv contain newlines, leading/trailing whitespace, and occasional LaTeX fragments. The cleaning step handles all of this before any model sees the text.

```python
df = df[['title', 'abstract']]
df = df.head(15000)

df["paper_text"] = df["title"] + " " + df["abstract"]
df["paper_text"] = df["paper_text"].str.replace("\n", " ", regex=False)
df["paper_text"] = df["paper_text"].str.strip()
```

Why this matters: the embedding model is sensitive to formatting noise. Newlines inside a sentence can split tokens in unexpected ways and hurt embedding quality slightly. Cleaning first is cheap and keeps the pipeline consistent.

---

### 2. Sentence Embeddings

Each paper is converted into a 384-dimensional dense vector using `all-MiniLM-L6-v2` from Sentence Transformers. This model is lightweight enough to run without a GPU while still producing high-quality semantic representations.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(
    df["paper_text"].tolist(),
    batch_size=32,
    show_progress_bar=True
)
# embeddings.shape → (15000, 384)
```

The model maps semantically similar texts close together in vector space. A paper about "image classification using convolutional networks" and a query "CNN for visual recognition" will have vectors pointing in nearly the same direction, even though they share few exact words.

Embeddings are saved to disk so they do not need to be recomputed on every run:

```python
import numpy as np, os

if os.path.exists("paper_embeddings.npy"):
    embeddings = np.load("paper_embeddings.npy")
else:
    embeddings = model.encode(df["paper_text"].tolist(), batch_size=32, show_progress_bar=True)
    np.save("paper_embeddings.npy", embeddings)
```

---

### 3. FAISS Vector Index

FAISS (Facebook AI Similarity Search) stores all 15,000 embeddings and enables fast nearest-neighbor lookup. Without a dedicated index, finding the closest vectors would require comparing the query against every paper one by one — that is O(n) and too slow for interactive use.

```python
import faiss

if os.path.exists("paper_faiss.index"):
    index = faiss.read_index("paper_faiss.index")
else:
    faiss.normalize_L2(embeddings)          # normalize for cosine similarity
    index = faiss.IndexFlatIP(384)          # inner product = cosine after normalization
    index.add(embeddings)
    faiss.write_index(index, "paper_faiss.index")
```

`IndexFlatIP` does exact search using inner product (equivalent to cosine similarity after L2 normalization). For 15,000 papers this is fast enough. At larger scales, approximate indexes like `IndexIVFFlat` would be used instead.

---

### 4. Hybrid Search

Pure semantic search worked well for conceptual queries but had a consistent problem with exact technical terms. Queries like `"BERT fine-tuning on SQuAD"` would return papers that were thematically related but did not contain those specific names — because the embedding model compresses "BERT" and "SQuAD" into broader concepts like "transformer" and "QA benchmark".

BM25 (Best Match 25) solves this by scoring papers based on exact token overlap with the query. It does not understand meaning, but it reliably finds papers that literally contain the query terms.

The hybrid approach runs both, normalizes the score arrays to [0, 1], and blends them:

```python
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
import numpy as np

# Build BM25 index at startup
bm25_corpus = [word_tokenize(t.lower()) for t in df["paper_text"]]
bm25 = BM25Okapi(bm25_corpus)

def hybrid_search(query, k=5, alpha=0.7):
    # BM25: exact keyword scores
    q_tokens = word_tokenize(query.lower())
    bm25_scores = np.array(bm25.get_scores(q_tokens))

    # FAISS: semantic scores
    q_emb = model.encode([query])
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k * 4)

    semantic_scores = np.zeros(len(df))
    for score, idx in zip(D[0], I[0]):
        semantic_scores[idx] = score

    # Normalize both to [0, 1]
    bm25_norm = bm25_scores / (bm25_scores.max() + 1e-9)
    sem_norm  = semantic_scores / (semantic_scores.max() + 1e-9)

    # Weighted blend
    combined = alpha * sem_norm + (1 - alpha) * bm25_norm

    top_k = np.argsort(combined)[::-1][:k]
    return top_k, combined[top_k]
```

`alpha=0.7` means 70% semantic weight and 30% keyword weight. This ratio was chosen because most queries in this domain are conceptual, but technical names matter enough to pull up the right papers when present.

**Impact:** The nearest-match similarity score for specific technical queries improved from approximately 0.64 (FAISS-only) to 0.90 (hybrid) on the same queries.

---

### 5. Summarization (BART)

Retrieved papers are summarized using `facebook/bart-large-cnn`, a pretrained encoder-decoder transformer fine-tuned on CNN/DailyMail for abstractive summarization. This means the model generates new sentences rather than extracting existing ones verbatim.

```python
from transformers import pipeline

summarizer = pipeline(
    task="summarization",
    model="facebook/bart-large-cnn"
)

# Batch summarize all results at once
abstracts = [df.iloc[idx]["abstract"] for idx in top_k]
summaries = summarizer(
    abstracts,
    max_length=120,
    min_length=40,
    do_sample=False,
    batch_size=5
)
```

Batching the summaries avoids calling the model five times in a loop, which is meaningfully faster. `do_sample=False` uses greedy decoding for deterministic, clean output.

---

### 6. Keyword Extraction (KeyBERT)

KeyBERT extracts the most representative keyphrases from each abstract. Unlike TF-IDF which just counts word frequency, KeyBERT uses the same embedding model to find phrases whose vectors are closest to the overall document vector — so it picks terms that actually capture what the paper is about.

```python
from keybert import KeyBERT

kw_model = KeyBERT(model=model)  # reuse the same SentenceTransformer

keywords = kw_model.extract_keywords(
    text,
    keyphrase_ngram_range=(1, 3),   # single words up to 3-word phrases
    stop_words="english",
    use_mmr=True,                   # Maximal Marginal Relevance for diversity
    diversity=0.5
)
# → [("convolutional neural network", 0.82), ("image classification", 0.74), ...]
```

MMR (Maximal Marginal Relevance) is enabled to avoid redundant keywords. Without it, you tend to get near-duplicates like "neural network", "deep neural network", "neural net" all in the same list.

Passing `model=model` to KeyBERT reuses the already-loaded SentenceTransformer instead of loading a second one into memory.

---

### 7. Named Entity Recognition

A rule-based NER system tags technical entities in abstracts across 15 domain-specific categories. Standard spaCy NER models are trained on general text and do not recognize things like optimizer names, ML frameworks, or evaluation metrics as named entities.

**Entity categories:**

| Label | Examples |
|---|---|
| MODEL | BERT, GPT, LSTM, CNN |
| DATASET | MNIST, SQuAD, ImageNet |
| FRAMEWORK | PyTorch, TensorFlow |
| OPTIMIZER | Adam, SGD, AdamW |
| METRIC | F1, BLEU, accuracy |
| LOSS_FUNCTION | cross entropy, MSE |
| TASK | classification, detection |
| METHOD | gradient descent, k-means |
| DOMAIN | computer vision, NLP |
| HARDWARE | GPU, TPU |

```python
import re

def extract_entities(text):
    entities = []
    lower = text.lower()

    for label, keywords in patterns.items():
        for kw in keywords:
            pattern = r"\b" + re.escape(kw.lower()) + r"\b"
            for m in re.finditer(pattern, lower):
                entities.append((m.start(), m.end(), label, text[m.start():m.end()]))

    # Sort and remove overlapping matches
    entities = sorted(entities, key=lambda x: (x[0], -(x[1] - x[0])))
    final, last_end = [], -1
    for start, end, label, span in entities:
        if start >= last_end:
            final.append((span, label))
            last_end = end

    return final
```

The `\b` word boundary in the regex prevents short patterns like "pca" from matching inside longer words. Overlapping matches are resolved by keeping the longest match at each position.

The annotated output from this system was also saved in spaCy training format, which can be used to fine-tune a proper statistical NER model if labelled data is extended further.

---

## Installation

```bash
pip install datasets
pip install sentence-transformers
pip install faiss-cpu
pip install rank-bm25
pip install nltk
pip install transformers==4.46.3
pip install keybert==0.8.5
pip install spacy
python -m spacy download en_core_web_sm
```

Run in Google Colab or any environment with at least 8GB RAM. GPU is not required but will speed up embedding generation and summarization significantly.

---

## Usage

```python
# After running all setup cells:

results = search_and_summarize("convolutional neural networks for object detection", k=3)

# Output per paper:
# - Similarity score
# - Title
# - Abstract preview
# - Generated summary
# - Top keyphrases
# - Tagged entities
```

Tuning the alpha parameter in `hybrid_search`:

```python
hybrid_search(query, k=5, alpha=0.9)  # more semantic, good for conceptual queries
hybrid_search(query, k=5, alpha=0.5)  # more balanced, good when exact terms matter
hybrid_search(query, k=5, alpha=0.3)  # more keyword-based, good for exact name lookup
```

---

## Results

| Mode | Top match score (example query) | Notes |
|---|---|---|
| FAISS only | ~0.64 | Good conceptual retrieval, misses exact names |
| Hybrid (alpha=0.7) | ~0.90 | Correct paper ranked first, specific terms found |

The improvement is most visible on queries that contain exact model names (BERT, GPT-2, ResNet), dataset names (SQuAD, CIFAR-10, GLUE), or metric names (BLEU, F1) — cases where the embedding model tends to generalize the term away.

---

## Project Structure

```
research-paper-intelligence/
|
+-- Reserch_paper_system.ipynb   # main notebook
+-- paper_embeddings.npy          # saved embeddings (generated on first run)
+-- paper_faiss.index             # saved FAISS index (generated on first run)
+-- abstracts.jsonl               # exported abstracts for NER annotation
+-- README.md
```

---

## What I Learned

Going into this I had read about RAG and semantic search at a high level, but building the pipeline end to end made the concepts much more concrete. A few things that were not obvious until actually implementing them:

**Embeddings compress information.** Exact technical names like "SQuAD" and "BERT" get folded into broader semantic directions. This is useful for generalization but a real problem when the user is looking for something specific. Hybrid search was a direct solution to that observation, not something I added speculatively.

**Batching matters.** Running the BART summarizer on five papers one at a time versus in a single batch call made a noticeable difference in speed. The model has fixed overhead per call that you pay regardless of input size.

**Rule-based NER is underrated for specialized domains.** The general spaCy model has no concept of what an optimizer or a loss function is. A small, well-crafted pattern dictionary outperforms a general model on this specific domain without any training data.

**The score number alone is not the full story.** A score of 0.64 versus 0.90 sounds like a big gap, but what it actually represents is whether the right paper is ranked first or fourth. The ranking is what the user experiences, not the raw number.

---

*Built on the CShorten/ML-ArXiv-Papers dataset via Hugging Face. Models used: all-MiniLM-L6-v2 (Sentence Transformers), facebook/bart-large-cnn (Hugging Face Transformers), KeyBERT 0.8.5.*
