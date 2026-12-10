# 📄 Conversational PDF Question Answering Chatbot (RAG)

An interactive Retrieval-Augmented Generation (RAG) web application that lets you upload PDF documents and ask natural-language questions—including multi-turn follow-ups—grounded strictly in the uploaded document's content.

🚀 **Live App:** [Open on Streamlit Community Cloud](https://your-streamlit-app-url.streamlit.app)

---

## ✨ Features

- **PDF Ingestion & Smart Chunking:** Extracts text page-by-page using `PyPDFLoader` and splits it into overlapping segments (`chunk_size=1000`, `chunk_overlap=200`) with `RecursiveCharacterTextSplitter` so context is preserved across chunk boundaries.
- **Fast Local Semantic Embeddings:** Converts text chunks and queries into 384-dimensional vectors using HuggingFace's `sentence-transformers/all-MiniLM-L6-v2`, cached in memory via `@st.cache_resource` for low RAM usage and fast repeat uploads.
- **In-Memory Vector Search (FAISS):** Indexes document vectors in `FAISS` (`faiss-cpu`) for sub-second semantic similarity retrieval (`top-k = 4`).
- **Two-Step Conversational Memory:** Rewrites ambiguous follow-up questions (e.g., *"Tell me more about the second one"*) into standalone search queries using a sliding window of recent chat history before querying the vector store.
- **Grounded Answers with Low Hallucination:** Uses Groq's low-latency inference (`ChatGroq` with `temperature=0`) instructed to answer strictly from retrieved PDF context.
- **RAG Transparency Inspector:** Expandable panel under each response displaying the exact rewritten search query sent to FAISS alongside the retrieved text chunks and page numbers.

---

## 🧠 How It Works

The pipeline runs in two distinct stages:

### 1. Indexing Stage (On PDF Upload)
```text
Uploaded PDF ──▶ PyPDFLoader ──▶ RecursiveCharacterTextSplitter ──▶ HuggingFace Embeddings ──▶ FAISS Vector Store
```

### 2. Conversational Query Stage (On Every Question)
```text
User Question + Chat History
        │
        ▼
[1. Query Rewriter (ChatGroq)] ──▶ Standalone Search Query
        │
        ▼
[2. FAISS Retriever (k=4)]     ──▶ Top Matching PDF Chunks + Page Metadata
        │
        ▼
[3. Grounded QA (ChatGroq)]    ──▶ Final Answer + Source Chunks
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Frontend / UI** | Streamlit |
| **Orchestration** | LangChain (`langchain-core`, LCEL) |
| **LLM Inference** | Groq API (`ChatGroq` — `openai/gpt-oss-20b`) |
| **Embeddings** | HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`) |
| **Vector Database** | FAISS (`faiss-cpu`) |
| **PDF Parsing** | PyPDF (`PyPDFLoader`) |
| **Deployment** | Streamlit Community Cloud |

---

## 📁 Project Structure

```text
├── app.py               # Streamlit web interface & session state management
├── rag_engine.py        # PDF loading, chunking, FAISS indexing & LCEL chains
├── requirements.txt     # Cloud-ready dependencies (CPU PyTorch + LangChain)
├── .env                 # Local environment variables (ignored by Git)
└── .gitignore           # Excludes venv, .env, and cache files
```

---

## 💻 Run Locally

### 1. Clone the repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure your API key
Create a `.env` file in the root directory and add your free API key from [Groq Console](https://console.groq.com/keys):
```env
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
```

### 5. Launch the app
```bash
streamlit run app.py
```

---

## ☁️ Deploying on Streamlit Community Cloud

1. Push this repository to GitHub (ensure `.env` and `venv/` are excluded via `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and select your repository, branch (`main`), and main file (`app.py`).
3. Under **Advanced settings**, select **Python 3.11** (or **3.12**) and add your secret in TOML format:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_groq_api_key_here"
   ```
4. Click **Deploy**.

---

## 🔮 Future Improvements

- **Multi-PDF Cross-Document Search:** Index multiple uploaded files simultaneously with filename + page citations.
- **Token-by-Token Streaming:** Stream responses in real time using LangChain `.stream()` and `st.write_stream()`.
- **OCR Support:** Add fallback text extraction for scanned, image-only PDFs.
- **Persistent Cloud Vector Storage:** Connect Pinecone or Qdrant Cloud to retain indexed documents across server restarts.
