# RAG with LangChain for PDF Question Answering
This repo implements a **RAG** pipeline using **LangChain** for answering questions based on PDF documents (research papers).

## Environment Setup (with `uv`)
We use [`uv`](https://github.com/astral-sh/uv) for Python environment and dependency management.

### 1. Install `uv`
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Create and activate the environment
```bash
uv venv --python 3.11.9
source .venv/bin/activate
```

### 3. Install dependencies
```bash
uv pip install .
```

## Usage

### 1. Download example PDFs
```bash
run.sh download
```

### 2. Start API server
```bash
run.sh server
```

## API Playground
Once the server is running, you can use the LangServe playground at:
```bash
http://localhost:8000/rag_qa/playground
```



