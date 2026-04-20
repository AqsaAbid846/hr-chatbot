"""
HR Policy Chatbot - FastAPI Backend with RAG Pipeline
Uses Groq (Llama) for ultra-fast LLM inference + HuggingFace embeddings + ChromaDB
"""

import os
import logging
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import shutil
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="HR Policy Chatbot API",
    description="RAG-based HR Policy Chatbot powered by Groq Llama",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic Models ────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    question: str
    conversation_history: Optional[list] = None

class ChatResponse(BaseModel):
    answer: str
    sources: list
    confidence: float

class InitializeRequest(BaseModel):
    document_path: str = "HR_POLICY_DOCUMENT.md"

# ── RAG System ─────────────────────────────────────────────────────────────────

class RAGSystem:
    def __init__(self):
        self.embeddings = None
        self.vector_store = None
        self.groq_client = None
        self.retriever = None
        self.is_initialized = False
        self.db_persist_directory = os.getenv("CHROMA_DB_PATH", "./chroma_db")
        self.groq_model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.chunk_size = int(os.getenv("CHUNK_SIZE", 500))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 100))
        self.retriever_k = int(os.getenv("RETRIEVER_K", 5))

    def initialize(self, document_path: str = "HR_POLICY_DOCUMENT.md"):
        """Initialize the full RAG pipeline."""
        try:
            logger.info("🚀 Initializing RAG system...")

            # Step 1 — Groq client
            groq_api_key = os.getenv("GROQ_API_KEY")
            if not groq_api_key:
                raise ValueError("GROQ_API_KEY is not set in environment variables!")
            self.groq_client = Groq(api_key=groq_api_key)
            logger.info("✅ Groq client initialized")

            # Step 2 — HuggingFace Embeddings
            logger.info(f"📦 Loading embedding model: {self.embedding_model}")
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model,
                model_kwargs={"device": "cpu"}
            )
            logger.info("✅ Embeddings loaded")

            # Step 3 — Load document
            logger.info(f"📄 Loading document: {document_path}")
            if not os.path.exists(document_path):
                raise FileNotFoundError(f"Document not found: {document_path}")
            with open(document_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Step 4 — Chunk document
            logger.info("✂️  Splitting document into chunks...")
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
            chunks = splitter.split_text(content)
            logger.info(f"✅ Created {len(chunks)} chunks")

            documents = [
                Document(
                    page_content=chunk,
                    metadata={"source": "HR_POLICY_DOCUMENT", "chunk_index": i}
                )
                for i, chunk in enumerate(chunks)
            ]

            # Step 5 — Build vector store
            logger.info("🗃️  Building ChromaDB vector store...")
            if os.path.exists(self.db_persist_directory):
                shutil.rmtree(self.db_persist_directory)
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.db_persist_directory,
                collection_name="hr_policies"
            )
            self.retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": self.retriever_k}
            )

            self.is_initialized = True
            logger.info("🎉 RAG system ready!")
            return True

        except Exception as e:
            logger.error(f"❌ RAG initialization failed: {e}")
            raise

    def retrieve_context(self, query: str) -> tuple[list, list]:
        """Retrieve top-k relevant chunks from ChromaDB."""
        if not self.is_initialized:
            raise RuntimeError("RAG system not initialized")
        relevant_docs = self.retriever.invoke(query)
        contexts = [doc.page_content for doc in relevant_docs]
        sources = [
            {"source": doc.metadata.get("source", "Unknown"),
             "chunk_index": doc.metadata.get("chunk_index", -1)}
            for doc in relevant_docs
        ]
        logger.info(f"🔍 Retrieved {len(contexts)} context chunks for query")
        return contexts, sources

    def generate_response(
        self,
        query: str,
        contexts: list,
        conversation_history: Optional[list] = None
    ) -> tuple[str, float]:
        """Generate a response using Groq Llama with retrieved context."""
        if not self.is_initialized:
            raise RuntimeError("RAG system not initialized")

        context_str = "\n\n---\n\n".join(contexts)

        system_prompt = f"""You are an expert HR Policy Assistant for a professional organization.
Your job is to provide accurate, helpful, and empathetic answers to employee questions strictly
based on the company HR Policy document provided below.

STRICT INSTRUCTIONS:
1. Answer ONLY using the provided HR Policy context. Do NOT invent or assume information.
2. If the answer is not in the policy, say: "I don't have information about this in the current HR policy. Please contact HR directly."
3. Always cite the relevant section (e.g., "Section 2.3 - Leave Entitlements") when answering.
4. Be professional, courteous, and empathetic in tone.
5. For legal questions, recommend consulting the HR or Legal department.
6. Keep answers clear, concise and well-structured.
7. If a policy is ambiguous, acknowledge it and suggest HR for clarification.

RETRIEVED HR POLICY CONTEXT:
{context_str}

Remember: Accuracy is critical. When in doubt, always defer to HR.
"""

        messages = []
        if conversation_history:
            for msg in conversation_history[-6:]:  # Keep last 6 turns for context window efficiency
                role = msg.get("role", "user")
                if role in ("user", "assistant"):
                    messages.append({"role": role, "content": msg.get("content", "")})

        messages.append({"role": "user", "content": f"HR Policy Question: {query}"})

        response = self.groq_client.chat.completions.create(
            model=self.groq_model,
            messages=[{"role": "system", "content": system_prompt}] + messages,
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", 1024)),
            temperature=0.2,
        )

        answer = response.choices[0].message.content
        confidence = min(1.0, len(contexts) / self.retriever_k * 0.8 + 0.2)
        logger.info("✅ Response generated via Groq Llama")
        return answer, confidence


# ── Global RAG instance ────────────────────────────────────────────────────────

rag_system = RAGSystem()

# ── Startup ────────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    try:
        document_path = os.getenv("DOCUMENT_PATH", "HR_POLICY_DOCUMENT.md")
        rag_system.initialize(document_path)
        logger.info("🚀 Application started successfully")
    except Exception as e:
        logger.error(f"❌ Startup failed: {e}")
        raise

# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the React frontend"""
    index_path = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Frontend not found. Place index.html in project root.</h1>", status_code=404)

@app.get("/api")
async def root():
    return {
        "name": "HR Policy Chatbot API",
        "version": "2.0.0",
        "model": "Groq Llama 3.3 70B Versatile",
        "rag_initialized": rag_system.is_initialized,
        "endpoints": {
            "health": "GET /health",
            "initialize": "POST /initialize",
            "chat": "POST /chat",
            "document_info": "GET /documents/info",
            "reset": "POST /reset"
        }
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "rag_initialized": rag_system.is_initialized,
        "model": rag_system.groq_model,
        "version": "2.0.0"
    }

@app.post("/initialize")
async def initialize_rag(request: InitializeRequest):
    try:
        rag_system.initialize(request.document_path)
        return {"success": True, "message": "RAG system initialized", "document": request.document_path}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatMessage):
    if not rag_system.is_initialized:
        raise HTTPException(status_code=503, detail="RAG system not initialized. Call /initialize first.")
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    try:
        contexts, sources = rag_system.retrieve_context(request.question)
        answer, confidence = rag_system.generate_response(
            request.question, contexts, request.conversation_history
        )
        return ChatResponse(answer=answer, sources=sources, confidence=confidence)
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents/info")
async def get_document_info():
    if not rag_system.is_initialized:
        return {"status": "not_initialized"}
    try:
        collection = rag_system.vector_store._collection
        doc_count = collection.count()
        return {
            "status": "initialized",
            "total_chunks": doc_count,
            "embedding_model": rag_system.embedding_model,
            "llm_model": rag_system.groq_model,
            "vector_store": "ChromaDB",
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/reset")
async def reset_system():
    try:
        if os.path.exists(rag_system.db_persist_directory):
            shutil.rmtree(rag_system.db_persist_directory)
        rag_system.is_initialized = False
        rag_system.vector_store = None
        rag_system.retriever = None
        return {"success": True, "message": "RAG system reset"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        log_level=os.getenv("LOG_LEVEL", "info")
    )
