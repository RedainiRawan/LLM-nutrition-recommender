"""Split Documents into overlapping text chunks with source metadata."""

import logging
from pydantic import BaseModel
from src.rag.pdf_loader import Document

logger = logging.getLogger(__name__)


class Chunk(BaseModel):
    """A text chunk derived from a Document page."""

    text: str
    filename: str
    page_number: int
    chunk_index: int


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 512,
    overlap: int = 50,
) -> list[Chunk]:
    """Split *documents* into fixed-size overlapping Chunks."""
    raise NotImplementedError
