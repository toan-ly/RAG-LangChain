from typing import Union
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

class VectorDB:
    """
    Create and manage vector database for document retrieval
    """
    def __init__(
        self, 
        documents = None,
        vector_db: Union[Chroma, FAISS] = Chroma,
        embedding = HuggingFaceEmbeddings()
    ) -> None:
        """
        Initialize the vector database.

        Args:
            documents: List of documents to index
            vector_db: Vector database implementation (Chroma or FAISS)
            embedding: Embedding model to use for document vectors, default is HuggingFaceEmbeddings
        """
        self.vector_db = vector_db
        self.embedding = embedding
        self.db = self._build_db(documents)

    def _build_db(self, documents):
        """
        Build the vector database from the provided documents.
        """
        db = self.vector_db.from_documents(
            documents=documents,
            embedding=self.embedding
        )
        return db

    def get_retriever(
        self,
        search_type: str = "similarity",
        search_kwargs: dict = {"k": 10}
    ):
        """
        Get the retriever instance from the vector database.
        """
        retriever = self.db.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs
        )
        return retriever


    