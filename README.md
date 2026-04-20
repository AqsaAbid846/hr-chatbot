# 🏢 HR Policy Chatbot — Groq Llama Edition

> A production-ready RAG chatbot for HR policy Q&A, powered by **Groq Llama 3.3 70B**, **ChromaDB**, and **HuggingFace Embeddings**.

---

## ✨ Features

- ⚡ **Blazing fast** responses via Groq's LPU inference
- 🧠 **Llama 3.3 70B Versatile** — state-of-the-art open model
- 🔍 **RAG pipeline** — semantic search over HR policy document
- 📄 **Source attribution** — every answer cites the relevant section
- 🎯 **Confidence scoring** — transparency on answer quality
- 💬 **Conversation memory** — multi-turn chat support
- 🎨 **Beautiful dark UI** — professional, eye-catching design
- 📱 **Fully responsive** — works on mobile, tablet, desktop
- 🔒 **Guardrails** — no hallucination, policy-grounded answers only

---

## 📁 Project Structure

```
hr-chatbot/
├── main.py                  ← FastAPI backend (RAG pipeline)
├── index.html               ← Web frontend (dark UI)
├── HR_POLICY_DOCUMENT.md    ← Knowledge base (HR policies)
├── requirements.txt         ← Python dependencies
├── .env                     ← Your environment variables (secret!)
├── README.md                ← This file
└── QUICK_START.md           ← 5-minute setup guide
```

---

## 🚀 Step-by-Step Setup

### Step 1 — Get a FREE Groq API Key (2 min)

1. Go to **https://console.groq.com/**
2. Sign up for a free account
3. Click **"API Keys"** in the left sidebar
4. Click **"Create API Key"**
5. Copy the key (starts with `gsk_...`)

> 💡 Groq is completely **FREE** with generous rate limits!

---

### Step 2 — Set Up the Project Folder

```bash
# Create project folder
mkdir hr-chatbot
cd hr-chatbot

# Place ALL these files inside this folder:
# ✅ main.py
# ✅ index.html
# ✅ HR_POLICY_DOCUMENT.md
# ✅ requirements.txt
# ✅ .env
# ✅ README.md
```

Your folder should look like this:
```
hr-chatbot/
├── main.py
├── index.html
├── HR_POLICY_DOCUMENT.md
├── requirements.txt
├── .env
└── README.md
```

---

### Step 3 — Add Your API Key to .env

Open `.env` file with any text editor and replace:
```
GROQ_API_KEY=your_groq_api_key_here
```
with your actual key:
```
GROQ_API_KEY=gsk_abc123...your_real_key...
```

Save the file.

---

### Step 4 — Create Python Virtual Environment

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

**Mac / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` appear at the start of your terminal prompt.

---

### Step 5 — Install Dependencies

```bash
pip install -r requirements.txt
```

This will take 5–10 minutes (downloads ~2.5GB including PyTorch).

> ☕ Good time for a coffee break!

---

### Step 6 — Start the Server

```bash
python main.py
```

**Expected output:**
```
INFO - 🚀 Initializing RAG system...
INFO - ✅ Groq client initialized
INFO - 📦 Loading embedding model: sentence-transformers/all-MiniLM-L6-v2
INFO - ✅ Embeddings loaded
INFO - 📄 Loading document: HR_POLICY_DOCUMENT.md
INFO - ✂️  Splitting document into chunks...
INFO - ✅ Created 87 chunks
INFO - 🗃️  Building ChromaDB vector store...
INFO - 🎉 RAG system ready!
INFO - 🚀 Application started successfully
INFO - Uvicorn running on http://0.0.0.0:8000
```

---

### Step 7 — Open in Browser

Go to: **http://localhost:8000**

You'll see the beautiful dark HR chatbot UI.

---

### Step 8 — Test It!

Try asking:
- *"How many annual leave days do I get?"*
- *"What is the maternity leave policy?"*
- *"How does performance review work?"*
- *"What is the notice period for resignation?"*

---

## 🔒 Security Notes

- **Never** commit `.env` to Git — add it to `.gitignore`
- The `.env` file contains your API key — keep it private
- For production deployment, use environment variables directly

---

## 🛠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Check `(venv)` in terminal prompt. Run activation command. |
| `GROQ_API_KEY not set` | Check `.env` file exists with correct key |
| Port 8000 in use | Change `API_PORT=8001` in `.env` |
| Slow initial startup | Normal — embedding model loading takes 10–15 seconds |
| `Connection refused` in browser | Make sure `python main.py` is still running |
| ChromaDB error | Delete `chroma_db/` folder and restart |

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web frontend |
| `GET` | `/health` | Health check |
| `GET` | `/api` | API info |
| `POST` | `/chat` | Send a question |
| `POST` | `/initialize` | Re-initialize RAG |
| `GET` | `/documents/info` | Vector store stats |
| `POST` | `/reset` | Reset vector store |

---

## 🏗️ Architecture

```
Employee Question
      ↓
  Embed query (HuggingFace MiniLM)
      ↓
  Similarity search (ChromaDB)
      ↓
  Top-5 policy chunks retrieved
      ↓
  Build prompt (system + context + history + question)
      ↓
  Groq Llama 3.3 70B Versatile
      ↓
  Answer + Source citation + Confidence score
```

---

## ⚙️ Configuration (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(required)* | Your Groq API key |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model to use |
| `LLM_MAX_TOKENS` | `1024` | Max response length |
| `CHUNK_SIZE` | `500` | Document chunk size |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `RETRIEVER_K` | `5` | Number of chunks retrieved |
| `API_PORT` | `8000` | Server port |

---

## 📝 License

For internal use. HR policy document is confidential and proprietary.
