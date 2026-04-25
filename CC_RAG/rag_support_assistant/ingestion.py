"""
ingestion.py — PDF loading and text chunking pipeline.

Flow:  PDF file(s)  →  raw text pages  →  overlapping chunks  →  list[Document]
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_support_assistant.config import config
from rag_support_assistant.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class Document:
    """Represents a single text chunk extracted from a PDF."""
    page_content: str
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"Document(chars={len(self.page_content)}, meta={self.metadata})"


# ── PDF Loader ────────────────────────────────────────────────────────────────

def load_pdf(pdf_path: str) -> List[Document]:
    """
    Load a single PDF and return one Document per page.

    Args:
        pdf_path: Absolute or relative path to the PDF file.

    Returns:
        List of Document objects, one per page with source metadata.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    docs: List[Document] = []
    filename = os.path.basename(pdf_path)

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": page_num,
                            "total_pages": len(pdf.pages),
                        },
                    )
                )

    logger.info("Loaded %d pages from '%s'", len(docs), filename)
    return docs


def load_all_pdfs(pdf_dir: str | None = None) -> List[Document]:
    """
    Load every PDF found in *pdf_dir* (defaults to config.PDF_DIR).

    Returns:
        Flat list of all Document chunks across all PDFs.
    """
    directory = pdf_dir or config.PDF_DIR
    if not os.path.isdir(directory):
        raise NotADirectoryError(f"PDF directory not found: {directory}")

    all_docs: List[Document] = []
    pdf_files = [f for f in os.listdir(directory) if f.lower().endswith(".pdf")]

    if not pdf_files:
        logger.warning("No PDF files found in '%s'", directory)
        return all_docs

    for fname in sorted(pdf_files):
        path = os.path.join(directory, fname)
        try:
            all_docs.extend(load_pdf(path))
        except Exception as exc:
            logger.error("Failed to load '%s': %s", fname, exc)

    logger.info("Total pages loaded from %d PDF(s): %d", len(pdf_files), len(all_docs))
    return all_docs


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_documents(
    documents: List[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Document]:
    """
    Split documents into overlapping chunks suitable for embedding.

    Strategy: RecursiveCharacterTextSplitter with sensible separators so that
    paragraph and sentence boundaries are preferred over arbitrary mid-word cuts.

    Args:
        documents:     List of page-level Documents.
        chunk_size:    Max characters per chunk (default: config.CHUNK_SIZE).
        chunk_overlap: Overlap between consecutive chunks (default: config.CHUNK_OVERLAP).

    Returns:
        List of smaller Document chunks with inherited + enriched metadata.
    """
    size    = chunk_size    or config.CHUNK_SIZE
    overlap = chunk_overlap or config.CHUNK_OVERLAP

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        length_function=len,
    )

    chunks: List[Document] = []
    for doc in documents:
        raw_chunks = splitter.split_text(doc.page_content)
        for idx, text in enumerate(raw_chunks):
            chunks.append(
                Document(
                    page_content=text.strip(),
                    metadata={
                        **doc.metadata,
                        "chunk_index": idx,
                        "chunk_size": len(text),
                    },
                )
            )

    logger.info(
        "Chunked %d page(s) → %d chunk(s)  [size=%d, overlap=%d]",
        len(documents), len(chunks), size, overlap,
    )
    return chunks
