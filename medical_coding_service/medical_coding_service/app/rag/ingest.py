import os
from typing import List
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json
from pathlib import Path
from ..rag.chroma_store import ChromaVectorStore
from ..config.config import Settings

ALLOWED_PDFS = [
    # ICD-10-PCS
    "pcs_guidelines_2026.pdf",
    "pcs_guidelines_2026-508.pdf",
    "pcs_2026.pdf",
    "icd10pcsCodesFile.pdf",
    "tables_addenda_2026.pdf",
    "index_addenda_2026.pdf",
    "definitions_addenda_2026.pdf",
    # ICD-10-CM (use basename checks) - more comprehensive scanning below
]


def extract_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    out = []
    for p in reader.pages:
        text = p.extract_text() or ""
        out.append(text)
    return "\n".join(out)


def extract_text_from_file(path: str) -> str:
    """Extract text from PDF or TXT files"""
    if path.lower().endswith('.pdf'):
        return extract_text_from_pdf(path)
    elif path.lower().endswith('.txt'):
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    return ""


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    tokens = text.split()
    chunks = []
    i = 0
    while i < len(tokens):
        chunk = tokens[i : i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks


def build_faiss_index(pdf_root: str, index_dir: str, embedding_model_name: str = "all-MiniLM-L6-v2"):
    pdf_root = Path(pdf_root)
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    embedder = SentenceTransformer(embedding_model_name)
    texts = []
    metadata = []

    # Ingest both PDF and TXT files from the data directories
    for dirpath, _, filenames in os.walk(pdf_root):
        for fn in filenames:
            if not (fn.lower().endswith(".pdf") or fn.lower().endswith(".txt")):
                continue
            # Ingest files present under expected directories
            full = Path(dirpath) / fn
            t = extract_text_from_file(str(full))
            if not t.strip():
                continue
            chs = chunk_text(t)
            for i, c in enumerate(chs):
                texts.append(c)
                metadata.append({"source": str(full), "chunk": i})

    if not texts:
        raise RuntimeError("No PDF texts found for ingestion")

    embeddings = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)
    faiss.write_index(index, str(index_dir / "faiss.index"))
    with open(index_dir / "metadata.jsonl", "w") as f:
        for m in metadata:
            f.write(json.dumps(m) + "\n")

    return True


def ingest_into_chroma(pdf_root: str, chroma_dir: str, embedding_model_name: str = "all-MiniLM-L6-v2"):
    pdf_root = Path(pdf_root)
    docs = []
    metas = []
    ids = []
    i = 0
    for dirpath, _, filenames in os.walk(pdf_root):
        for fn in filenames:
            if not (fn.lower().endswith('.pdf') or fn.lower().endswith('.txt')):
                continue
            full = Path(dirpath) / fn
            t = extract_text_from_file(str(full))
            if not t.strip():
                continue
            chs = chunk_text(t)
            for idx, c in enumerate(chs):
                docs.append(c)
                metas.append({"source": str(full), "chunk": idx})
                ids.append(f"doc_{i}")
                i += 1

    if not docs:
        return False

    store = ChromaVectorStore(persist_dir=chroma_dir, embedding_model=embedding_model_name)
    store.add_documents(docs, metas, ids=ids)
    return True

    return True


if __name__ == "__main__":
    # Run an ingest for both ICD-10 folders
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--build-index", action="store_true")
    args = parser.parse_args()
    if args.build_index:
        # ingest both roots
        from ..config.config import Settings

        s = Settings()
        build_faiss_index(s.PDF_ROOT_CM, s.INDEX_DIR + "/cm", embedding_model_name=s.EMBEDDING_MODEL)
        build_faiss_index(s.PDF_ROOT_PCS, s.INDEX_DIR + "/pcs", embedding_model_name=s.EMBEDDING_MODEL)
        if s.USE_CHROMA:
            ingest_into_chroma(s.PDF_ROOT_CM, s.CHROMA_PERSIST_DIR + "/cm", embedding_model_name=s.EMBEDDING_MODEL)
            ingest_into_chroma(s.PDF_ROOT_PCS, s.CHROMA_PERSIST_DIR + "/pcs", embedding_model_name=s.EMBEDDING_MODEL)
