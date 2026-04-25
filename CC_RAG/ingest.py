"""
ingest.py — CLI script to load PDFs, chunk them, and store embeddings in ChromaDB.

Usage:
    python ingest.py                     # loads all PDFs from ./documents/
    python ingest.py --pdf path/to.pdf   # load a single PDF
    python ingest.py --reset             # clear existing collection first
"""
import argparse
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from rag_support_assistant.ingestion import load_pdf, load_all_pdfs, chunk_documents
from rag_support_assistant.vector_store import VectorStore
from rag_support_assistant.logging_utils import get_logger

logger = get_logger("ingest")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF documents into ChromaDB.")
    parser.add_argument("--pdf",   type=str, help="Path to a single PDF file to ingest.")
    parser.add_argument("--dir",   type=str, help="Directory containing PDFs (default: ./documents).")
    parser.add_argument("--reset", action="store_true", help="Clear existing vector store before ingesting.")
    args = parser.parse_args()

    # ── Load documents ─────────────────────────────────────────────────────
    if args.pdf:
        logger.info("Loading single PDF: %s", args.pdf)
        pages = load_pdf(args.pdf)
    else:
        pdf_dir = args.dir or "./documents"
        logger.info("Loading all PDFs from: %s", pdf_dir)
        pages = load_all_pdfs(pdf_dir)

    if not pages:
        logger.error("No pages loaded. Aborting.")
        sys.exit(1)

    # ── Chunk ──────────────────────────────────────────────────────────────
    chunks = chunk_documents(pages)
    logger.info("Total chunks to store: %d", len(chunks))

    # ── Store embeddings ───────────────────────────────────────────────────
    store = VectorStore()

    if args.reset:
        logger.warning("--reset flag detected: clearing existing collection.")
        store.clear()

    store.add_documents(chunks)
    logger.info("✅ Ingestion complete! Collection now contains %d documents.", store.count)


if __name__ == "__main__":
    main()
