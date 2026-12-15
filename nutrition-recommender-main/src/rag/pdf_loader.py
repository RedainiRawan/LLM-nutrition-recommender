"""Load and parse clinical guideline PDFs from the guidelines directory."""

import logging
from pathlib import Path
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class Document(BaseModel):
    """A single page of text extracted from a PDF."""

    text: str
    filename: str
    page_number: int


def load_pdfs(directory: str) -> list[Document]:
    """Read all PDFs from *directory* and return a list of per-page Documents."""
    raise NotImplementedError
