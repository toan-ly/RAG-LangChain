from typing import Union, List, Literal
import glob
from tqdm import tqdm
import multiprocessing
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils.utils import load_file, get_num_cpu
import os
from pathlib import Path

class TextSplitter:
    """
    Split documents into smaller chunks.
    """
    def __init__(
        self, 
        separators: List[str] = ['\n\n', '\n', ' ', ''],
        chunk_size: int = 300,
        chunk_overlap: int = 0
    ) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            separators=separators,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def __call__(self, documents):
        return self.splitter.split_documents(documents)

class DocumentLoader:
    """
    Load documents from PDFs and HTMLs
    """
    def __init__(
        self, 
        # file_types: List[str] = ["pdf", "html"],
        file_types: str = "pdf",
        split_kwargs: dict = {
            "chunk_size": 300,
            "chunk_overlap": 0}
    ) -> None:
        assert file_types in ["pdf"], "Unsupported file type"
        self.file_types = file_types
        self.doc_splitter = TextSplitter(**split_kwargs)
        self.num_processes = get_num_cpu()

    def _load_files(self, files: List[str], workers: int = 1):
        """
        Internal multiprocessing file loader
        """
        num_processes = min(self.num_processes, workers)
        all_docs = []
        with multiprocessing.Pool(processes=num_processes) as pool:
            with tqdm(total=len(files), desc="Loading files", unit="file") as pbar:
                for result in pool.imap_unordered(load_file, files):
                    all_docs.extend(result)
                    pbar.update(1)
        return all_docs

    def load(self, files: Union[str, List[str]], workers: int = 1):
        """
        Load and split documents from files.
        """
        if isinstance(files, str):
            files = [files]

        docs = self._load_files(files, workers=workers)
        return self.doc_splitter(docs)

    def load_dir(self, dir_path: Union[str, Path], workers: int = 1):
        """
        Load all supported documents from a directory.
        """
        files = []
        file_path = f"{dir_path}/*.{self.file_types}"
        files.extend(glob.glob(file_path, recursive=True))
        # print(files)

        assert len(files) > 0, f"No supported files found in {dir_path}"
        return self.load(files, workers=workers)


if __name__ == "__main__":
    # Test 
    import time

    DATA_DIR = Path(__file__).resolve().parents[2] / "data/sample_papers"

    start_time = time.time()
    loader = DocumentLoader()
    docs = loader.load_dir(DATA_DIR, workers=2)
    print(f"Loaded {len(docs)} chunks from directory")
    print(f"Time taken: {time.time() - start_time:.2f} seconds")
