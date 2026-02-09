from __future__ import annotations

import os
import faiss
import numpy as np
import pickle
import re
from typing import List, Any, Optional, Dict

from sentence_transformers import SentenceTransformer

import config
from src.embedding import ChunkingPipeline


class FaissVectorStore:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        normalize_embeddings: bool = True,
    ) -> None:
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self.embedding_model = embedding_model
        self.model = SentenceTransformer(self.embedding_model)

        # store these OR just reuse self.chunker later
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunker = ChunkingPipeline(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        self.normalize_embeddings = normalize_embeddings
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict[str, Any]] = []

        config.logger.info("Loaded embedding model: %s", embedding_model)

    @property
    def faiss_path(self) -> str:
        return os.path.join(self.persist_dir, "faiss.index")

    @property
    def metadata_path(self) -> str:
        return os.path.join(self.persist_dir, "metadata.pkl")

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        embs = self.model.encode(texts, convert_to_numpy=True).astype("float32")
        if self.normalize_embeddings:
            faiss.normalize_L2(embs)
        return embs

    # src/vectorstore.py (replace ONLY build_from_documents with this version)

    def _is_junk_chunk(self, text: str) -> bool:
        t = (text or "").strip()
        if not t:
            return True

        # Rule A: Too short
        if len(t) < 250:
            return True

        lower = t.lower()
        first_lines = "\n".join(t.splitlines()[:12]).lower()

        toc_markers = [
            "table of contents",
            "index",
            "part i. financial information",
            "part ii. other information",
            "item 1. financial statements",
            "item 1a. risk factors",
            "item 7. management’s discussion",
            "item 7. management's discussion",
            "page",
        ]
        if any(m in first_lines for m in toc_markers) and len(t) < 1500:
            return True

        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        if len(lines) >= 8:
            short_lines = sum(1 for ln in lines[:20] if len(ln) <= 35)
            if short_lines >= 10 and ("item" in first_lines or "page" in first_lines):
                return True

        signature_markers = [
            "certify, pursuant to",
            "pursuant to 18 u.s.c.",
            "principal executive officer",
            "principal financial officer",
            "section 302",
            "section 906",
            "signatures",
        ]
        if any(m in lower for m in signature_markers):
            return True

        if "exhibit" in first_lines and len(t) < 1500:
            return True

        if re.search(r"\bform\s+10-(k|q)\b", first_lines) and "index" in first_lines and len(t) < 1200:
            return True

        return False

    def build_from_documents(self, documents: List[Any]) -> None:
        config.logger.info("Building vector store from %d raw documents...", len(documents))

        # 1) chunk
        chunks = self.chunker.chunk_documents(documents)


        # 2) filter junk BEFORE embedding
        filtered_chunks = []
        for c in chunks:
            if self._is_junk_chunk(getattr(c, "page_content", "")):
                continue
            filtered_chunks.append(c)

        config.logger.info("Kept %d/%d chunks after junk filtering.", len(filtered_chunks), len(chunks))

        if not filtered_chunks:
            raise RuntimeError("All chunks were filtered as junk. Check your documents/chunking rules.")

        # 3) embed
        texts = [c.page_content for c in filtered_chunks]
        embeddings = self._embed_texts(texts)

        # 4) metadata
        metadatas: List[Dict[str, Any]] = []
        offset = len(self.metadata)

        for i, c in enumerate(filtered_chunks):
            md = dict(getattr(c, "metadata", {}) or {})
            md.setdefault("source", "unknown_source")

            # normalize page key
            if "page" not in md and "page_number" in md:
                md["page"] = md["page_number"]

            md["text"] = c.page_content
            md["chunk_id"] = offset + i
            metadatas.append(md)

        # 5) create / add to FAISS
        dim = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim) if self.normalize_embeddings else faiss.IndexFlatL2(dim)

        self.index.add(embeddings)
        self.metadata.extend(metadatas)

        # 6) save
        self.save()
        config.logger.info("Vector store built and saved to %s (total chunks: %d)", self.persist_dir, len(self.metadata))

    def save(self) -> None:
        if self.index is None:
            raise ValueError("No FAISS index to save. Build the index first.")

        faiss.write_index(self.index, self.faiss_path)

        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)

        config.logger.info("Saved Faiss index and metadata to %s", self.persist_dir)

    def load(self) -> None:
        if not (os.path.exists(self.faiss_path) and os.path.exists(self.metadata_path)):
            raise FileNotFoundError(
                f"Missing index files. Expected:\n- {self.faiss_path}\n- {self.metadata_path}\n"
            )

        self.index = faiss.read_index(self.faiss_path)
        with open(self.metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

        config.logger.info("Loaded Faiss index and metadata from %s", self.persist_dir)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.index is None:
            raise ValueError("FAISS index not loaded. Call load() first.")

        D, I = self.index.search(query_embedding, top_k)
        results: List[Dict[str, Any]] = []

        for idx, dist in zip(I[0], D[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx] if idx < len(self.metadata) else None
            results.append({"index": int(idx), "distance": float(dist), "metadata": meta})

        return results

    def query(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        config.logger.info("Querying vector store for: %s", query_text[:80] + ("..." if len(query_text) > 80 else ""))

        raw_k = max(top_k * 10, 40)  # pull more so you can drop junk safely
        query_emb = self._embed_texts([query_text])
        raw_results = self.search(query_emb, top_k=raw_k)

        filtered = []
        for r in raw_results:
            md = r.get("metadata") or {}
            txt = (md.get("text") or "").strip()
            if not txt:
                continue
            if self._is_junk_chunk(txt):
                continue
            filtered.append(r)

        return filtered[:top_k]