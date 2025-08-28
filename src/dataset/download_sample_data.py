import os
import wget
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
JSON_FILE = DATA_DIR / "sample_papers.json"
OUTPUT_DIR = DATA_DIR / "sample_papers"

def convert_filename(name: str) -> str:
    """
    Convert paper title into filename with underscores and lowercase.
    """
    return "".join(
        c if c.isalnum() or c in (" ", "-", "_") else "_" for c in name
    ).strip().replace(" ", "_").lower()

def download_papers(papers, dir=OUTPUT_DIR):
    dir.mkdir(parents=True, exist_ok=True)
    for paper in papers:
        filename = convert_filename(paper["title"]) + ".pdf"
        filepath = dir / filename
        if filepath.exists():
            print(f"⏩ File {filename} already exists, skipping download.")
            continue

        try:
            wget.download(paper["url"], out=str(filepath))
            print(f"\n✅ Downloaded: {paper['title']}")
        except Exception as e:
            print(f"❌ Error downloading {paper['title']}: {e}")


if __name__ == "__main__":
    with open(JSON_FILE, "r") as f:
        paper_urls = json.load(f)

    download_papers(paper_urls)