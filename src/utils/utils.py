import re
import multiprocessing
from langchain_community.document_loaders import PyPDFLoader, BSHTMLLoader
import os

def extract_answer(
    text_response: str,
    pattern: str = r"Answer:\s*(.*)"
) -> str:
    """
    Extract the answer from a text response using regex.
    """

    match = re.search(pattern, text_response)
    if match:
        answer_text = match.group(1).strip()
        return answer_text
    else:
        return "Answer not found."

def clean_ascii(text):
    """
    Remove non-ASCII characters from the string.
    """
    return ''.join(char for char in text if ord(char) < 128)

def load_file(file_path: str):
    """
    Load a single PDF or HTML file into Langchain Document objects.
    """
    ext = os.path.splitext(file_path)[-1].lower()

    try:
        if ext == ".pdf":
            docs = PyPDFLoader(file_path, extract_images=True).load()
        elif ext in [".html", ".htm"]:
            docs = BSHTMLLoader(file_path).load()
        else:
            print(f"Unsupported file type: {file_path}")
            return []

        for doc in docs:
            doc.page_content = clean_ascii(doc.page_content)
        return docs

    except Exception as e:
        print(f"Error loading file {file_path}: {e}")
        return []

def get_num_cpu() -> int:
    """
    Get the number of available CPU cores.
    """
    return multiprocessing.cpu_count()

