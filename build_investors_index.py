from __future__ import annotations

import argparse
import os

from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore

def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index for investor documents")
    parser.add_argument("--investors_dir", type=str, default="investors", help="Directory with investor documents")
    parser.add_argument("--persist_dir", type=str, default="faiss_investors", help="Output directory for investor FAISS index")
    parser.add_argument("--embedding_model", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--chunk_size", type=int, default=800)
    parser.add_argument("--chunk_overlap", type=int, default=150)
    args = parser.parse_args()

    docs = load_all_documents(args.investors_dir)
    if not docs:
        raise RuntimeError("No investor documents found")

    vs = FaissVectorStore(
        persist_dir=args.persist_dir,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    vs.build_from_documents(docs)

    print(f"[OK] Built INVESTOR index with {len(vs.metadata)} chunks.")
    print(f"[OK] Saved to: {os.path.abspath(args.persist_dir)}")
    print(f"     - {vs.faiss_path}")
    print(f"     - {vs.metadata_path}")

if __name__ == "__main__":
    main()
