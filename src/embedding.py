from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ChunkingPipeline:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size = self.chunk_size,
            chunk_overlap = self.chunk_overlap,
            separators = ["\n\n", "\n", " ", ""]
        )

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        return self.splitter.split_documents(documents)