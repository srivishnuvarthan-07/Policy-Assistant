"""Ingest PDF policy documents into ChromaDB with page-level metadata."""

import argparse
import re
from pathlib import Path

from pypdf import PdfReader

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    get_chroma_collection,
    get_embedding_model,
)


def clean_text(text: str) -> str:
    """Collapse excessive whitespace while keeping readable spacing."""
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step
    return chunks


def extract_pdf_chunks(pdf_path: Path) -> list[dict]:
    """Extract text chunks from each page of a PDF file."""
    reader = PdfReader(str(pdf_path))
    records: list[dict] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)
        if not cleaned:
            continue

        for chunk_idx, chunk in enumerate(chunk_text(cleaned), start=1):
            records.append(
                {
                    "id": f"{pdf_path.name}_p{page_num}_c{chunk_idx}",
                    "text": chunk,
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_num,
                        "chunk_index": chunk_idx,
                    },
                }
            )
    return records


def ingest_pdfs(target_path: Path, reset: bool = False) -> int:
    """Read PDF(s), embed chunks with all-MiniLM-L6-v2, and store in ChromaDB."""
    if target_path.is_file():
        pdf_files = [target_path] if target_path.suffix.lower() == ".pdf" else []
    elif target_path.is_dir():
        pdf_files = sorted(target_path.glob("*.pdf"))
    else:
        raise FileNotFoundError(f"Path not found: {target_path}")

    if not pdf_files:
        print(f"No PDF files found in {target_path}")
        return 0

    all_records: list[dict] = []
    for pdf_file in pdf_files:
        records = extract_pdf_chunks(pdf_file)
        print(f"Extracted {len(records)} chunks from {pdf_file.name}")
        all_records.extend(records)

    if not all_records:
        print("No extractable text found in the provided PDF(s).")
        return 0

    model = get_embedding_model()
    texts = [r["text"] for r in all_records]
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    collection = get_chroma_collection(reset=reset)
    collection.upsert(
        ids=[r["id"] for r in all_records],
        documents=texts,
        embeddings=embeddings,
        metadatas=[r["metadata"] for r in all_records],
    )
    print(f"Stored {len(all_records)} total chunks in ChromaDB.")
    return len(all_records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF policy documents into ChromaDB.")
    parser.add_argument(
        "--path",
        type=Path,
        default=DATA_DIR,
        help="Path to a PDF file or directory of PDFs (default: ./data)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing ChromaDB collection before ingesting",
    )
    args = parser.parse_args()
    ingest_pdfs(args.path, reset=args.reset)


if __name__ == "__main__":
    main()
