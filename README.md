<div align="center">

# 🎓 Verified Grounded RAG Assistant
### Citation-Enforced Academic Q&A & Session-Isolated Document Intelligence

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Gemini 2.5 Flash](https://img.shields.io/badge/Gemini_2.5_Flash-Grounded_LLM-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-059669?style=for-the-badge)](https://www.trychroma.com/)
[![Sentence Transformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-F59E0B?style=for-the-badge)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

**Digital Egypt Pioneers Initiative (DEPI) — Graduation Project**  
*Built to eliminate LLM hallucinations in academic study through strict retrieval grounding, regex-verified `[file.pdf, Page N]` citations, safe abstention, and session-isolated dynamic PDF uploads.*

[Key Results](#-evaluation--benchmark-results) • [Architecture](#-system-architecture) • [Features](#-core-features) • [Quick Start](#-quick-start) • [Team](#-project-team--ownership)

</div>

---

## 📌 Overview

Standard Large Language Models frequently fabricate answers when queried on specialized course material or fail to provide verifiable page-level sources. This project implements an end-to-end **Retrieval-Augmented Generation (RAG)** system engineered for academic reliability and transparent evaluation.

### What Makes This System Production-Grade?
* **Strict Grounding & 0% Hallucination:** Every generated claim is restricted exclusively to retrieved passages at `temperature=0.0`, achieving **0.0% hallucinated answers** across all benchmark evaluations.
* **Programmatic Citation Verification:** Every inline `[filename.pdf, Page N]` badge is parsed via regex and cross-checked against retrieved chunk metadata—flagging any unverified source automatically.
* **Safe Abstention on Out-of-Domain Queries:** When evidence is missing, the model declines to guess (*"I cannot answer this based on the provided documents."*), achieving **100.0% abstention accuracy**.
* **Session-Scoped Dynamic PDF Uploads:** Users can attach ad-hoc PDFs inside any chat session for instant in-memory Q&A without polluting the permanent ChromaDB vector store or leaking files across `+ New Chat` sessions.

---

## 📊 Evaluation & Benchmark Results

Evaluated across a curated **32-question benchmark** (**25 answerable** NLP lecture questions + **7 hard unanswerable** out-of-domain & NLP-adjacent traps such as *RLHF, BLEU, Naive Bayes, Beam Search, LoRA,* and *FIFA World Cup 2022*) using `gemini-2.5-flash` (`temperature=0.0`) as both generator and LLM-as-a-Judge.

### Headline Performance (`top_k = 5` Full Benchmark & `top_k = 8` Tuned Winner)

| Metric | Full Eval (`k=5`, n=32) | Held-Out Test (`k=8`, n=14) | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Hit Rate@K** | **96.0%** | **100.0%** | Relevant lecture page retrieved in top-k |
| **Retrieval Recall@K** | **91.3%** | **100.0%** | Complete multi-slide context coverage |
| **Answer Correctness** | **96.0%** | **100.0%** | Verified accurate against gold answers |
| **Abstention Accuracy** | **100.0%** | **100.0%** | 7/7 unanswerable queries safely refused |
| **Hallucination Rate** | **0.0%** | **0.0%** | Zero unsupported claims across all runs |
| **Citation Validity** | **97.5%** | **94.1%** | Inline `[file, Page N]` verified in context |

<details>
<summary><b>📈 View Detailed Retrieval Cutoff Comparison (k = 1, 3, 5)</b></summary>
<br>

| Cutoff (`top_k`) | Hit Rate@k | Recall@k | Precision@k | MRR | Questions (`n`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `k = 1` | 0.480 | 0.433 | 0.480 | 0.480 | 25 |
| `k = 3` | 0.840 | 0.793 | 0.307 | 0.633 | 25 |
| `k = 5` | **0.960** | **0.913** | 0.208 | **0.659** | 25 |

</details>

<details>
<summary><b>🎛️ View Hyperparameter Tuning Study (Validation: 18 Qs | Held-Out Test: 14 Qs)</b></summary>
<br>

| Configuration | `top_k` | Neighbours | Hit Rate | Recall | Precision | MRR | Avg Context Chunks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `k3` | 3 | 0 | 0.714 | 0.667 | 0.286 | 0.548 | 3.0 |
| `k5 (baseline)` | 5 | 0 | 0.929 | 0.881 | 0.214 | 0.594 | 5.0 |
| **`k8 (winner)`** | **8** | **0** | **0.929** | **0.905** | **0.143** | **0.594** | **8.0** |
| `k3 + neighbours ±1` | 3 | 1 | 0.929 | 0.881 | 0.146 | 0.586 | 7.5 |

* **Qualitative Error Analysis:** Across the entire 32-question suite, the sole answerable miss was `q19` (*"What is hallucination in large language models?"*), where the concept appeared as a brief bullet without a full definition paragraph—causing the model to conservatively abstain (`False Abstention = 4.0%`) rather than fabricate an answer.

</details>

---

## 🏗️ System Architecture

```text
┌─────────────────────────── OFFLINE INDEXING PIPELINE ───────────────────────────┐
│  5 NLP Lecture PDFs (267 pages) ──► PyMuPDF Parser & Cleaner                    │
│       ──► normalized_chunks.json (269 chunks) ──► all-MiniLM-L6-v2 (384-d)      │
│       ──► Persistent ChromaDB ("nlp_lectures", Cosine Distance)                 │
└────────────────────────────────────────┬────────────────────────────────────────┘
                                         │
┌─────────────────────────── ONLINE QUERY & SESSION FLOW ─────────────────────────┐
│  User Query ──► MiniLM Query Embedding ──► Top-K Cosine Search (ChromaDB)       │
│                                              + Session-Scoped In-Memory PDFs    │
│                                                       │                         │
│  Streamlit UI ◄── Regex Citation Verifier ◄── Gemini 2.5 Flash (temp=0.0)       │
│  (Chat, Benchmarks, Knowledge Base)           [Strict Grounding + Abstention]   │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### Permanent Knowledge Base Corpus (5 Core NLP Lectures)
* `lec01-introduction.pdf` — NLP history, linguistic ambiguity, morphological & syntactic levels *(34 chunks)*
* `lec02-1-BasicTextProcessing.pdf` — Regex, tokenization, BPE, stemming vs. lemmatization, edit distance *(53 chunks)*
* `lec03-LanguageModels.pdf` — N-gram models, Markov assumption, MLE, perplexity, smoothing *(58 chunks)*
* `lec07-VectorSemantics_Word2vec.pdf` — Distributional hypothesis, TF-IDF, cosine similarity, Word2Vec *(81 chunks)*
* `lec10-Transformers_LLMs.pdf` — Self-attention, Q-K-V matrices, multi-head attention, LLMs *(43 chunks)*

---

## ✨ Core Features

### 1. Multi-Session ChatGPT-Style Interface (`app.py`)
* **Session History & `+ New Chat`:** Create, switch between, or delete multiple independent conversations with auto-generated titles.
* **Welcome Starter Grid:** Clickable starter cards covering both in-domain NLP questions and out-of-domain abstention tests.
* **Transparent Source Evidence:** Every response includes expandable source cards displaying the exact retrieved text, filename, page number, section header, and cosine similarity score.

### 2. Session-Scoped Dynamic PDF Upload
* **Zero-Pollution Architecture:** Attach one or more temporary PDFs in the sidebar; they are chunked and embedded in-memory using the cached MiniLM model without modifying ChromaDB.
* **Flexible Search Scope:** Toggle seamlessly between **All documents** (lectures + uploaded files) and **Uploaded PDFs only**.
* **Strict Isolation:** Uploaded documents belong strictly to the active chat session—clicking **`+ New Chat`** starts fresh with only the 5 core NLP lectures.

### 3. Live Evaluation & Knowledge Base Dashboards
* **📊 Evaluation & Benchmarks Tab:** Reads directly from `results/` to display KPI cards, interactive `k=1/3/5` and tuning comparison charts, and per-question audit logs.
* **📄 Knowledge Base Tab:** Inspects permanent ChromaDB document counts alongside active session attachments.

---

## 🚀 Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Yousef-Moo/DEPI-Project-.git
cd DEPI-Project-

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the project root (never commit this file):
```env
GEMINI_API_KEY=your_google_ai_studio_api_key_here
GEMINI_MIN_INTERVAL_SECONDS=6
```

### 3. Build the Vector Store & Launch the App
```bash
# Build the persistent ChromaDB index once (269 chunks)
python embeddings/generate_embeddings.py

# Launch the Streamlit application
streamlit run app.py
```

### CLI & Evaluation Commands
```bash
# Run single-query grounded CLI inference
python rag_pipeline.py "What is the Markov assumption in language models?" --top-k 8

# Run full 32-question retrieval + LLM-judge evaluation
python evaluate_rag.py

# Run stratified validation/test Top-K tuning comparison
python tuning_comparison.py
```

---

## 📁 Repository Structure

```text
DEPI-Project-/
├── app.py                              # Multi-session Streamlit app (Chat, Benchmarks, Knowledge Base)
├── rag_pipeline.py                     # Retrieval, grounded Gemini generation, citation regex & abstention
├── evaluate_rag.py                     # End-to-end retrieval & LLM-as-a-Judge evaluation suite
├── tuning_comparison.py                # Stratified validation/test split & Top-K tuning study
├── document_processing.ipynb           # Stage 1 PDF extraction & normalization notebook
├── embeddings/
│   ├── generate_embeddings.py          # ChromaDB vector store builder (all-MiniLM-L6-v2)
│   └── retrieval.py                    # Cosine similarity search interface
├── data/PDFs/                          # 5 source NLP lecture PDFs
├── results/                            # Generated evaluation tables (.csv/.md) & tuning summary
├── evaluation_dataset.json             # 32 benchmark queries (25 answerable + 7 unanswerable)
├── evaluation_split.json               # Fixed stratified split (18 validation / 14 test, seed=42)
├── normalized_chunks.json              # 269 cleaned, page-tagged lecture chunks
├── requirements.txt                    # Python dependencies
└── .gitignore                          # Excludes .env, chroma_db/, and cache artifacts
```

---

## ⚠️ Known Limitations & Future Roadmap

* **Slide-Level Granularity:** Lecture slides average ~470 characters per page, meaning multi-slide proofs or diagrams can occasionally split across chunks. *Next step: Hybrid search (BM25 + Dense) with Cross-Encoder re-ranking.*
* **Text-Only PDF Extraction:** Uploaded PDFs require selectable text; scanned image-only PDFs are detected and flagged cleanly without OCR. *Next step: Integrate PaddleOCR / Tesseract fallback.*
* **Conversational Memory:** Each turn queries the knowledge base independently to guarantee deterministic citation verification.

---

## 👥 Project Team & Ownership

Developed collaboratively under the **Digital Egypt Pioneers Initiative (DEPI)** with equal modular ownership across the four pipeline stages:

| Team Member | Role & Ownership | Key Contributions |
| :--- | :--- | :--- |
| **Ahmed Sliem** | **Document Processing & Dataset (25%)** | PyMuPDF text extraction, header/footer cleaning, overlapping chunk generation (269 chunks), and building the 32-question gold benchmark. |
| **Basmala** | **Embeddings & Semantic Retrieval (25%)** | `all-MiniLM-L6-v2` dense encoding, persistent ChromaDB indexing, cosine similarity retrieval, and `Hit Rate@K` / `MRR` evaluation. |
| **Aya Mahmoud** | **LLM & Grounded Generation (25%)** | `Gemini 2.5 Flash` integration, strict grounding system prompts, `[file, Page N]` regex citation verification, and abstention enforcement. |
| **Yousef Eissa** | **Application UI & E2E Evaluation (25%)** | Multi-session Streamlit frontend, session-isolated dynamic PDF uploads, end-to-end evaluation & `Top-K` tuning (`k=8`), and project documentation. |