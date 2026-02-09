# src/data_loader.py
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
)
from langchain_community.document_loaders.excel import UnstructuredExcelLoader


def _ensure_source_metadata(docs: List[Document], source_path: Path) -> List[Document]:
    """Ensure each Document has a stable 'source' metadata field."""
    for d in docs:
        d.metadata = dict(d.metadata or {})
        d.metadata.setdefault("source", str(source_path))
    return docs


def _load_json_as_document(json_path: Path) -> List[Document]:
    """
    Robust JSON ingestion:
    - reads JSON as text
    - parses it (best effort)
    - stores pretty JSON as the document text
    - keeps source metadata
    """
    try:
        raw = json_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = json_path.read_text(encoding="utf-8", errors="ignore")

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return [Document(page_content=raw, metadata={"source": str(json_path)})]

    text = json.dumps(data, ensure_ascii=False, indent=2)
    return [Document(page_content=text, metadata={"source": str(json_path)})]


def load_all_documents(data_dir: str) -> List[Document]:
    data_path = Path(data_dir).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    documents: List[Document] = []

    # PDFs
    for pdf_file in data_path.rglob("*.pdf"):
        loader = PyPDFLoader(str(pdf_file))
        docs = loader.load()
        documents.extend(_ensure_source_metadata(docs, pdf_file))

    # TXT / MD
    for txt_file in list(data_path.rglob("*.txt")) + list(data_path.rglob("*.md")):
        loader = TextLoader(str(txt_file), encoding="utf-8", autodetect_encoding=True)
        docs = loader.load()
        documents.extend(_ensure_source_metadata(docs, txt_file))

    # CSV
    for csv_file in data_path.rglob("*.csv"):
        loader = CSVLoader(str(csv_file))
        docs = loader.load()
        documents.extend(_ensure_source_metadata(docs, csv_file))

    # DOCX
    for docx_file in data_path.rglob("*.docx"):
        loader = Docx2txtLoader(str(docx_file))
        docs = loader.load()
        documents.extend(_ensure_source_metadata(docs, docx_file))

    # JSON
    for json_file in data_path.rglob("*.json"):
        documents.extend(_load_json_as_document(json_file))

    # Excel
    for excel_file in list(data_path.rglob("*.xls")) + list(data_path.rglob("*.xlsx")):
        loader = UnstructuredExcelLoader(str(excel_file))
        docs = loader.load()
        documents.extend(_ensure_source_metadata(docs, excel_file))

    return documents
