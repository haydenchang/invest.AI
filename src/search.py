from __future__ import annotations

from typing import Dict, Any, List

from langchain_groq import ChatGroq

import config
from src.vectorstore import FaissVectorStore

def _format_context_with_citations(results: List[Dict[str, Any]]) -> str:
    blocks = []
    for i, result in enumerate(results, start = 1):
        md = result.get("metadata") or {}
        text = (md.get("text") or "").strip()
        if not text:
            continue

        source = md.get("source", "unknown_source")
        page = md.get("page", md.get("page_number", None))
        chunk_id = md.get("chunk_id", None)

        cite = f"[{i}] source = {source}"
        if page is not None:
            cite += f", page = {page}"
        if chunk_id is not None:
            cite += f", chunk_id = {chunk_id}"

        blocks.append(f"{cite}\n{text}")
    return "\n\n---\n\n".join(blocks)

class RAGSearch:
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "llama-3.1-8b-instant") -> None:
        self.vectorstore = FaissVectorStore(persist_dir=persist_dir, embedding_model=embedding_model)
        self.vectorstore.load()
        if not config.GROQ_API_KEY:
            raise EnvironmentError("GROQ_API_KEY not set")
        self.llm = ChatGroq(groq_api_key=config.GROQ_API_KEY, model_name=llm_model)
        config.logger.info("Groq LLM initialized: %s", llm_model)

    def ask(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        results = self.vectorstore.query(query, top_k=top_k)
        context = _format_context_with_citations(results)
        if not context.strip():
            return {
                "answer": "I couldn't find relevant context in the indexed documents.",
                "sources": []
            }
        prompt = f"""
You are a retrieval-augmented QA assistant.

Rules:
- Answer the user's question using ONLY the provided context.
- If the context is insufficient, say you don't have enough information.
- Include citations in the answer like [1], [2] corresponding to the context blocks.
- Be concise and directly answer.

User question:
{query}

Context:
{context}
""".strip()

        response = self.llm.invoke(prompt)
        sources = []
        for i, result in enumerate(results, start = 1):
            md = result.get("metadata") or {}
            if not md:
                continue
            sources.append(
                {
                    "ref": i,
                    "source": md.get("source"),
                    "page": md.get("page", md.get("page_number")),
                    "chunk_id": md.get("chunk_id"),
                    "distance": result.get("distance"),
                    "snippet": (md.get("text") or "")[:300]
                }
            )

        return {"answer": response.content, "sources": sources}