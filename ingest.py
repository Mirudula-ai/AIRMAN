#!/usr/bin/env python3
"""
AIRMAN RAG - Document Ingestion CLI

Command-line tool for ingesting aviation PDF documents into the vector store.

Usage:
    python ingest.py                          # Ingest all PDFs in data/
    python ingest.py --files a.pdf b.pdf      # Ingest specific files
    python ingest.py --force                  # Force re-ingestion
    python ingest.py --list                   # List ingested documents
    python ingest.py --clear                  # Clear the vector store
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.core.logging_config import setup_logging
from app.services.pipeline import RAGPipeline


def main():
    """Main entry point for ingestion CLI."""
    parser = argparse.ArgumentParser(
        description="Ingest aviation PDF documents into AIRMAN RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ingest.py                    # Ingest all PDFs in data/
  python ingest.py --force            # Re-ingest all PDFs
  python ingest.py --files doc1.pdf doc2.pdf   # Ingest specific files
  python ingest.py --list             # List current index stats
  python ingest.py --clear            # Remove all indexed documents
        """,
    )

    parser.add_argument(
        "--files",
        nargs="+",
        help="Specific PDF files to ingest",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingestion even if index exists",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List ingested documents and statistics",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear all indexed documents",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    args = parser.parse_args()
    setup_logging(log_level=args.log_level)

    pipeline = RAGPipeline()

    if args.clear:
        print("Clearing vector store...")
        pipeline.vector_store.clear()
        pipeline.vector_store.save()
        print("Vector store cleared.")
        return

    if args.list:
        stats = pipeline.vector_store.get_stats()
        print("\n=== Vector Store Statistics ===")
        print(f"  Total Vectors: {stats['total_vectors']}")
        print(f"  Embedding Dim: {stats['embedding_dim']}")
        print(f"  Is Loaded: {stats['is_loaded']}")
        print(f"  Index Path: {stats['index_path']}")
        print(f"  Index Exists: {stats['index_exists']}")

        # List documents
        if pipeline.vector_store.metadata:
            docs = set()
            for meta in pipeline.vector_store.metadata.values():
                docs.add(meta["document_name"])
            print(f"\n  Indexed Documents ({len(docs)}):")
            for doc in sorted(docs):
                print(f"    - {doc}")
        return

    # Ingest documents
    print("Starting document ingestion...")
    result = pipeline.ingest(
        file_paths=args.files,
        force_reingest=args.force,
    )

    print(f"\n=== Ingestion Result ===")
    print(f"  Status: {result.status}")
    print(f"  Message: {result.message}")
    print(f"  Documents: {result.documents_processed}")
    print(f"  Chunks: {result.total_chunks}")
    print(f"  Time: {result.processing_time_seconds:.2f}s")

    if result.document_names:
        print(f"\n  Processed:")
        for name in result.document_names:
            print(f"    - {name}")


if __name__ == "__main__":
    main()
