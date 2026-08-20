# Complete Production RAG Guide: Concepts, Diagrams, Code, Deployment & Testing

---

## 1. What is RAG?

**Retrieval-Augmented Generation (RAG)** is an AI system architecture that optimizes the response of a Large Language Model (LLM) by fetching relevant, verified information from an external knowledge base before answering a question.

Standard LLMs rely entirely on their **parametric memory** (facts memorized during training). RAG connects the LLM to **non-parametric storage** (vector databases containing your files) so it can reference private, updated information without retraining.

---

## 2. Why Did RAG Emerge?

```
+-------------------------------------------------------------------------------+
|                       THE LIMITATIONS OF BASE LLMs                            |
+-------------------------------------------------------------------------------+
| 1. KNOWLEDGE CUTOFF  ---> Model only knows data up to its training date.      |
| 2. HALLUCINATIONS    ---> Model invents false facts when it lacks context.    |
| 3. DATA PRIVACY      ---> Cannot feed private company records into models.    |
| 4. COST & RETRAINING ---> Fine-tuning multi-billion parameter models is slow. |
+-------------------------------------------------------------------------------+
                                      │
                                      ▼
+-------------------------------------------------------------------------------+
|                                 THE SOLUTION: RAG                             |
|    Keep the model frozen. Inject accurate, retrieved facts into the prompt!   |
+-------------------------------------------------------------------------------+

```

---

## 3. Real-World Analogy: How RAG Solves the Problem

* **Standard LLM (Closed-Book Exam):** A student takes a test relying only on memory. If they forget a rule or were never taught a 2026 company update, they guess, resulting in **hallucinations**.


* **Fine-Tuning (Memorizing New Books):** The student studies for weeks to memorize new textbooks. This process is expensive, takes high GPU compute, and becomes outdated as soon as a new policy changes.


* **RAG (Open-Book Exam):** The student is given a search tool and the exact reference manual. When a question is asked, they look up the exact paragraph, read it, and synthesize a factual answer with citations.



---

## 4. The 5 Major Problems RAG Solves

| # | Problem | Without RAG (Base LLM) | With RAG Solution |
| --- | --- | --- | --- |
| **1** | **Hallucinations** | Confidently makes up facts.

 | Constrained strictly to retrieved context.

 |
| **2** | **Knowledge Cutoff** | Information is frozen at training date.

 | Live updates: drop a file into the database.

 |
| **3** | **Fine-Tuning Costs** | High GPU training compute ($1,000s).

 | Lightweight CPU embeddings & vector lookup.

 |
| **4** | **Data Security** | Proprietary data risks public leaks.

 | Vector stores remain local or in private VPC.

 |
| **5** | **Explainability** | Black-box output with zero citations.

 | Exact sources, page numbers, and scores.

 |

---

## 5. Architectural Building Blocks

A production RAG system is divided into two distinct pipelines:

```
========================================================================================
                      PIPELINE 1: OFFLINE DATA INGESTION & INDEXING
========================================================================================

 [Raw Documents]          [Document Loader]         [Recursive Text Splitter]
 (PDF, TXT, Manuals)   ──> (Extracts text +   ──>   (Breaks text into chunks of
                            file metadata)           1000 chars with 200 overlap)
                                                                 │
                                                                 ▼
[Persisted Disk Storage]        [Vector Database]        [Embedding Model]
 (index.faiss, meta.pkl) <──  (Stores vectors +    <──   (all-MiniLM-L6-v2 converts
                               chunks for search)         text into 384-dim vectors)


========================================================================================
                    PIPELINE 2: ONLINE QUERY RETRIEVAL & GENERATION
========================================================================================

 [User Question] ──────> [Embedding Model] ──────> [384-dim Query Vector]
                                                            │
                                                            ▼
 [Grounded Answer]      [LLM (Groq / LLaMA)]     [FAISS Similarity Search]
 (Includes citations) <── (Generates response <── (Extracts Top-4 most relevant
                           based on context)       text chunks + source pages)

```

---

## 6. Practicing Lab Requirements

* **Operating System:** Windows 10/11, macOS, or Linux (Ubuntu 20.04+).


* **Python Version:** Python 3.10, 3.11, or 3.12.


* **Hardware:** Minimum 4 GB RAM, dual-core CPU (dedicated GPU is **not** required).


* **API Credentials:** Free API Key from [Groq Cloud Console](https://console.groq.com).



---

## 7. Complete Modular Codebase

### Directory Structure

```text
rag_system/
├── data/
│   └── documents/              # Place PDF / TXT files here
├── storage/
│   └── faiss_index/            # Local vector database storage
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Document parsing & metadata assignment
│   ├── embedding.py            # Text chunking & vector embedding
│   ├── vector_store.py         # FAISS vector database management
│   └── search.py               # Prompt augmentation & Groq LLM execution
├── .env                        # Stores GROQ_API_KEY
├── app.py                      # Interactive CLI application
└── requirements.txt            # Python dependencies

```

---

### `requirements.txt`

```text
langchain==0.3.14
langchain-core==0.3.29
langchain-community==0.3.14
langchain-groq==0.2.3
sentence-transformers==3.3.1
faiss-cpu==1.9.0.post1
pymupdf==1.25.1
pypdf==5.1.0
python-dotenv==1.0.1
numpy==1.26.4

```

---

### `src/data_loader.py`

```python
"""
Module: data_loader.py
Description: Loads PDF and TXT files and converts them into standardized Document objects.
"""

from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader

def load_documents_from_directory(dir_path: str) -> List[Document]:
    docs: List[Document] = []
    path = Path(dir_path)

    if not path.exists():
        raise FileNotFoundError(f"Directory does not exist: {dir_path}")

    # Process PDF files
    for pdf_path in path.glob("**/*.pdf"):
        try:
            loader = PyMuPDFLoader(str(pdf_path))
            loaded = loader.load()
            for doc in loaded:
                doc.metadata["source_file"] = pdf_path.name
                doc.metadata["file_type"] = "pdf"
            docs.extend(loaded)
            print(f"[Loader] Loaded PDF: {pdf_path.name} ({len(loaded)} pages)")
        except Exception as e:
            print(f"[Loader Error] Failed to read {pdf_path.name}: {e}")

    # Process TXT files
    for txt_path in path.glob("**/*.txt"):
        try:
            loader = TextLoader(str(txt_path), encoding="utf-8")
            loaded = loader.load()
            for doc in loaded:
                doc.metadata["source_file"] = txt_path.name
                doc.metadata["file_type"] = "txt"
                doc.metadata["page"] = 0
            docs.extend(loaded)
            print(f"[Loader] Loaded TXT: {txt_path.name}")
        except Exception as e:
            print(f"[Loader Error] Failed to read {txt_path.name}: {e}")

    print(f"[Loader Total] Loaded {len(docs)} pages.")
    return docs

```

---

### `src/embedding.py`

```python
"""
Module: embedding.py
Description: Handles document chunking and vector embeddings.
"""

from typing import List
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

class EmbeddingPipeline:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        print(f"[Embedding] Loading model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        chunks = self.splitter.split_documents(documents)
        print(f"[Chunker] Segmented {len(documents)} pages into {len(chunks)} chunks.")
        return chunks

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

```

---

### `src/vector_store.py`

```python
"""
Module: vector_store.py
Description: FAISS vector storage, disk serialization, and similarity lookup.
"""

import os
import pickle
from typing import List, Dict, Any, Tuple
import faiss
import numpy as np
from langchain_core.documents import Document
from src.embedding import EmbeddingPipeline

class LocalFAISSVectorStore:
    def __init__(self, storage_dir: str = "storage/faiss_index"):
        self.storage_dir = storage_dir
        self.index_path = os.path.join(storage_dir, "index.faiss")
        self.meta_path = os.path.join(storage_dir, "metadata.pkl")
        self.pipeline = EmbeddingPipeline()
        self.index = None
        self.metadata: List[Dict[str, Any]] = []

    def build_from_documents(self, documents: List[Document]):
        chunks = self.pipeline.split_documents(documents)
        texts = [doc.page_content for doc in chunks]
        self.metadata = [doc.metadata for doc in chunks]

        for i, text in enumerate(texts):
            self.metadata[i]["page_content"] = text

        print(f"[VectorStore] Embedding {len(texts)} chunks...")
        embeddings = self.pipeline.embed_texts(texts).astype("float32")
        dim = embeddings.shape[1]

        # Inner Product with normalized vectors computes Cosine Similarity
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self._persist()
        print(f"[VectorStore] Indexed {self.index.ntotal} vectors.")

    def _persist(self):
        os.makedirs(self.storage_dir, exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"[VectorStore] Saved index to: {self.storage_dir}")

    def load(self):
        if not os.path.exists(self.index_path) or not os.path.exists(self.meta_path):
            raise FileNotFoundError("Saved index not found. Please build the index first.")
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        print(f"[VectorStore] Loaded {self.index.ntotal} vectors.")

    def similarity_search(self, query: str, top_k: int = 4) -> List[Tuple[Dict[str, Any], float]]:
        if self.index is None:
            self.load()

        query_vec = self.pipeline.embed_texts([query]).astype("float32")
        distances, indices = self.index.search(query_vec, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.metadata):
                results.append((self.metadata[idx], float(dist)))
        return results

```

---

### `src/search.py`

```python
"""
Module: search.py
Description: Injects retrieved context into prompt and generates response via Groq.
"""

import os
from typing import Dict, Any
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from src.vector_store import LocalFAISSVectorStore

load_dotenv()

SYSTEM_PROMPT = """You are a helpful assistant.
Answer the question using ONLY the provided context blocks below.
Rules:
1. Base your answer strictly on the context. Do NOT extrapolate or assume facts.
2. If the context does not contain the answer, say:
   "I cannot find sufficient information in the provided documents to answer this question."
3. Present the answer clearly with bullet points where appropriate.

---
CONTEXT:
{context}
---

QUESTION:
{question}

ANSWER:
"""

class RAGPipeline:
    def __init__(self, vector_store: LocalFAISSVectorStore):
        self.vector_store = vector_store
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set in your .env file.")

        self.llm = ChatGroq(
            api_key=api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0.1,
            max_tokens=1024,
        )
        self.prompt = PromptTemplate(
            template=SYSTEM_PROMPT,
            input_variables=["context", "question"],
        )

    def query(self, question: str, top_k: int = 4) -> Dict[str, Any]:
        retrieved_items = self.vector_store.similarity_search(question, top_k=top_k)

        if not retrieved_items:
            return {"answer": "No relevant context found.", "sources": []}

        context_blocks = []
        sources = []

        for meta, score in retrieved_items:
            context_blocks.append(meta.get("page_content", ""))
            page_num = meta.get("page")
            formatted_page = int(page_num) + 1 if page_num is not None else "N/A"
            sources.append({
                "source_file": meta.get("source_file", "Unknown"),
                "page": formatted_page,
                "similarity_score": round(score, 4),
            })

        full_context = "\n\n---\n\n".join(context_blocks)
        formatted_prompt = self.prompt.format(context=full_context, question=question)

        response = self.llm.invoke(formatted_prompt)

        return {
            "answer": response.content,
            "sources": sources,
            "raw_context": full_context,
        }

```

---

### `app.py`

```python
"""
Module: app.py
Description: CLI runner for building index and querying the RAG system.
"""

import os
import sys
from src.data_loader import load_documents_from_directory
from src.vector_store import LocalFAISSVectorStore
from src.search import RAGPipeline

def main():
    data_dir = "data/documents"
    storage_dir = "storage/faiss_index"

    print("=" * 60)
    print("           ENTERPRISE RAG SYSTEM - RUNNER")
    print("=" * 60)

    store = LocalFAISSVectorStore(storage_dir=storage_dir)
    index_file = os.path.join(storage_dir, "index.faiss")

    # Build index if not present on disk
    if not os.path.exists(index_file):
        print(f"\n[Init] No index found at '{storage_dir}'. Ingesting files...")
        docs = load_documents_from_directory(data_dir)
        if not docs:
            print(f"[Error] No files found in '{data_dir}'. Add files and restart.")
            sys.exit(1)
        store.build_from_documents(docs)
    else:
        print(f"\n[Init] Found existing index. Loading from '{storage_dir}'...")
        store.load()

    rag_engine = RAGPipeline(vector_store=store)

    print("\n" + "=" * 60)
    print(" RAG System Ready! Type your question (or 'exit' to quit).")
    print("=" * 60 + "\n")

    while True:
        try:
            query = input("Ask a question > ").strip()
            if not query:
                continue
            if query.lower() in ["exit", "quit", "q"]:
                print("Exiting RAG session.")
                break

            result = rag_engine.query(query, top_k=4)

            print("\n" + "-" * 25 + " [ ANSWER ] " + "-" * 25)
            print(result["answer"].strip())

            print("\n" + "-" * 23 + " [ CITATIONS ] " + "-" * 23)
            for idx, s in enumerate(result["sources"], 1):
                print(f"  [{idx}] File: {s['source_file']} | Page: {s['page']} | Sim Score: {s['similarity_score']}")
            print("-" * 62 + "\n")

        except KeyboardInterrupt:
            print("\nSession interrupted.")
            break
        except Exception as err:
            print(f"\n[Error] {err}\n")

if __name__ == "__main__":
    main()

```

---

## 8. Step-by-Step Deployment Guide

```
+-------------------------------------------------------------------------------+
|                           DEPLOYMENT FLOWCHART                                |
+-------------------------------------------------------------------------------+
|  1. Setup Virtual Env ──> 2. Install Packages ──> 3. Add GROQ API Key         |
|                                                               │               |
|  5. Run app.py        <── 4. Place PDFs into data/documents/ ◄┘               |
+-------------------------------------------------------------------------------+

```

### Step 1: Create Virtual Environment

```bash
mkdir -p rag_system/data/documents rag_system/storage/faiss_index rag_system/src
cd rag_system

python3 -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows:
venv\Scripts\activate

```

### Step 2: Install Required Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt

```

### Step 3: Set Your API Key

Create a `.env` file in your root folder:

```ini
GROQ_API_KEY=gsk_your_actual_groq_api_key_here

```

### Step 4: Add Sample Documents

Add your PDF or TXT files into `data/documents/`:

```bash
cp /path/to/company_handbook.pdf data/documents/

```

### Step 5: Start the System

```bash
python app.py

```

---

## 9. Comprehensive Testing & Verification Plan

```
+-------------------------------------------------------------------------------+
|                          4-STEP VERIFICATION MATRIX                           |
+-------------------------------------------------------------------------------+
| TEST 1: Cold Ingestion ──> Checks index creation & binary file generation.    |
| TEST 2: In-Domain Fact ──> Verifies accurate answer + correct page number.    |
| TEST 3: Out-of-Domain  ──> Verifies guardrail stops hallucinations.           |
| TEST 4: Index Cache    ──> Confirms sub-second loading on subsequent runs.    |
+-------------------------------------------------------------------------------+

```

### Test 1: Ingestion & Index Creation

* **How to test:** Delete `storage/faiss_index/` and execute `python app.py`.
* **Expected Output:** Document pages are read, chunks are created, embedding progress bar displays, and `index.faiss` + `metadata.pkl` are generated in the storage folder.



### Test 2: In-Domain Factual Retrieval

* **How to test:** Ask a specific question written inside your document (e.g., *"What is the annual leave allowance?"*).
* **Expected Output:** The LLM returns the exact rule from the file, providing the file name, page number, and a high similarity score ($> 0.50$).



### Test 3: Out-of-Domain Guardrail (Hallucination Prevention)

* **How to test:** Ask an irrelevant question not covered in your files (e.g., *"What is the speed of light in water?"*).
* **Expected Output:** The system activates its prompt guardrail and responds: *"I cannot find sufficient information in the provided documents to answer this question."*


### Test 4: Fast Cache Startup

* **How to test:** Stop the app and restart `python app.py`.
* **Expected Output:** The application skips the ingestion phase and loads the saved index in less than one second.
