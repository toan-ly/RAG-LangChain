from src.rag.file_loader import DocumentLoader
from src.rag.vector_db import VectorDB
from src.rag.offline_rag import OfflineRAG


def build_rag_chain(llm, data_dir, data_type):
    """
    Build a RAG chain from documents in data_dir
    """
    doc_loaded = DocumentLoader(file_types=data_type).load_dir(data_dir, workers=2)
    retriever = VectorDB(documents=doc_loaded).get_retriever()
    rag_chain = OfflineRAG(llm).get_chain(retriever)

    return rag_chain


if __name__ == "__main__":
    from pathlib import Path
    from langchain_community.llms.fake import FakeListLLM

    DATA_DIR = Path(__file__).resolve().parents[2] / "data/sample_papers"
    data_types = ["pdf"]

    print(f'Loading documents from {DATA_DIR}')

    llm = FakeListLLM(responses=["This is a fake response."])

    print("Building RAG chain...")
    rag_chain = build_rag_chain(llm, data_dir=DATA_DIR, data_type=data_types[0])

    question = "What is the main topic of the document?"
    answer = rag_chain.invoke(question)
    print(f'Question: {question}')
    print(f'Answer: {answer}')
