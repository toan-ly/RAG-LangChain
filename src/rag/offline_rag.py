import re
import logging
from langchain import hub
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CustomOutputParser(StrOutputParser):
    def __init__(self, answer_pattern: str = r"Answer:\s*(.*)") -> None:
        super().__init__()
        self.pattern = answer_pattern

    def parse(self, text: str) -> str:
        """
        Parse the LLM response and extract the answer
        """
        return self.extract_answer(text)

    def extract_answer(
        self, 
        text_response: str,
    ) -> str:
        match = re.search(self.pattern, text_response, re.DOTALL)
        if match:
            return match.group(1).strip()
        logger.warning('Could not find "Answer:" pattern. Returning raw text')
        return text_response

class OfflineRAG:
    """
    Offline RAG pipeline
    """
    def __init__(self, llm) -> None:
        self.llm = llm
        self.prompt = hub.pull('rlm/rag-prompt')
        self.str_parser = CustomOutputParser()

    def get_chain(self, retriever):
        input_data = {
            "context": retriever | self.format_docs,
            "question": RunnablePassthrough()
        }

        rag_chain = input_data | self.prompt | self.llm | self.str_parser
        return rag_chain

    def format_docs(self, docs):
        if not docs:
            logger.warning("No documents found. Returning empty string.")
            return ""
        return "\n\n".join([doc.page_content for doc in docs])