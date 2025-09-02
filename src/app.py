import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from langserve import add_routes

from src.llm.llm_model import get_hf_llm
from src.pydantic_models.pdf_qa import InputQA, OutputQA
from src.rag.rag_chain_builder import build_rag_chain
from src.chat.chat_chain_builder import build_chat_chain


# Disable HF tokenizer parallelism warnings
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# --------------- Config -----------------
MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
TEMPERATURE = 0.9
DOCS_DIR = Path(__file__).resolve().parents[2] / "data/sample_papers"
HISTORY_DIR = Path(__file__).resolve().parents[2] / "chat_history"
MAX_CHAT_HISTORY = 6


llm = get_hf_llm(MODEL_NAME, temperature=TEMPERATURE)

# --------------- Chains -----------------
print("Loading documents and building RAG chain...")
rag_chain = build_rag_chain(llm, data_dir=DOCS_DIR, data_type="pdf")

print("Building chat chain with memory...")
chat_chain = build_chat_chain(llm, history_dir=HISTORY_DIR, max_history=MAX_CHAT_HISTORY)

# --------------- FastAPI -----------------
app = FastAPI(
    title="LangChain API Server",
    description="API server for RAG and chat using LangChain",
    version="1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

@app.get("/check")
async def check():
    """
    Health check endpoint to see if the server is running
    """
    return {"status": "ok"}

@app.post("/rag_qa", response_model=OutputQA, tags=["RAG"])
async def rag_question_answer(inputs: InputQA):
    """
    Answer questions over PDF documents using RAG
    """
    try:
        answer = rag_chain.invoke(inputs.question)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --------------- Langserve Routes -----------------
add_routes(app, rag_chain, path="/rag_qa")
add_routes(app, chat_chain, path="/chat")

print('API server ready. Endpoints available at /rag_qa and /chat')

