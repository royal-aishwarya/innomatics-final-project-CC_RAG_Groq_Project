# 🛒 E-commerce Customer Support Assistant
## RAG + LangGraph + HITL  |  Powered by **Groq (FREE)**

---

## ✨ Features

| Feature | Details |
|---|---|
| 📄 PDF Ingestion | Loads & chunks any PDF knowledge base |
| 🔍 Semantic Search | sentence-transformers + ChromaDB |
| ⚡ Groq LLM | Free, ultra-fast LLaMA3 inference |
| 🔀 LangGraph | Graph-based workflow with conditional routing |
| 🚨 HITL | Auto-escalate sensitive queries to human agents |
| 🌐 Streamlit UI | Full chat interface with ticket management |
| 💻 CLI | Rich terminal chat |

---

## 🚀 How to Run (Step by Step)

### Step 1 — Get FREE Groq API Key
1. Go to **https://console.groq.com**
2. Sign up (free, no credit card needed)
3. Click **API Keys** → **Create API Key**
4. Copy the key (starts with `gsk_...`)

### Step 2 — Open Project in VS Code
```
File → Open Folder → select CC_RAG folder
```

### Step 3 — Create Virtual Environment
Open Terminal in VS Code (Ctrl + `) and run:
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### Step 4 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 5 — Setup Environment
```bash
# Windows:
copy .env.example .env

# Mac/Linux:
cp .env.example .env
```

Now open `.env` file and add your Groq key:
```
GROQ_API_KEY=gsk_your_key_here
```

### Step 6 — Add PDF Files
Place your PDF files in the `documents/` folder:
```
documents/
├── return_policy.pdf
├── shipping_policy.pdf
├── faq.pdf
└── payment_and_account.pdf
```

### Step 7 — Ingest PDFs into ChromaDB
```bash
python ingest.py
```

You will see:
```
Loaded 6 pages from 'return_policy.pdf'
...
✅ Ingestion complete! Collection now contains 110 documents.
```

### Step 8 — Run the App

**Web UI (Recommended):**
```bash
streamlit run streamlit_app.py
```
Opens at → http://localhost:8501

**CLI:**
```bash
python main.py
```

---

## 🧪 Test Queries

| Query | Expected |
|---|---|
| "What is your return policy?" | ✅ RAG answer |
| "How long does shipping take?" | ✅ RAG answer |
| "What payment methods do you accept?" | ✅ RAG answer |
| "I want to escalate to a supervisor" | 🔴 HITL ticket |
| "I think there is fraud on my account" | 🔴 HITL ticket |
| "Tell me a joke" | 🟡 Out of scope |

---

## 📁 Project Structure

```
CC_RAG/
├── documents/                    ← Put PDF files here
├── .env                          ← Your Groq API key
├── .env.example                  ← Template
├── requirements.txt              ← Dependencies
├── ingest.py                     ← Load PDFs into ChromaDB
├── main.py                       ← CLI interface
├── streamlit_app.py              ← Web interface
└── rag_support_assistant/
    ├── config.py                 ← Settings
    ├── ingestion.py              ← PDF loading + chunking
    ├── vector_store.py           ← ChromaDB wrapper
    ├── retriever.py              ← Similarity search
    ├── llm_service.py            ← Groq LLM calls
    ├── workflow.py               ← LangGraph graph
    ├── hitl_store.py             ← Ticket management
    ├── service.py                ← Main facade
    └── logging_utils.py          ← Logging

```

---

## ⚙️ Groq Models Available (in .env)

| Model | Speed | Quality |
|---|---|---|
| `llama3-8b-8192` | ⚡ Fastest | Good |
| `llama3-70b-8192` | Fast | Best |
| `mixtral-8x7b-32768` | Fast | Great |
| `gemma2-9b-it` | Fast | Good |

Change model in `.env` file: `LLM_MODEL=llama3-70b-8192`

---

## 🎯 Workflow

```
User Query
    │
    ▼
[Intent Node] ← Groq classifies intent
    │
    ├── ESCALATE ──► [HITL Node] ──► Ticket Created ──► END
    │
    ├── OUT_OF_SCOPE ──► [Generate Node] ──► Canned Reply ──► END
    │
    └── IN_SCOPE ──► [Retrieve Node] ──► [Generate Node] ──► Answer ──► END
```
